"""Jev / Wald / Mapika-compatible `POST /v1/systemone` decision API server for nanohunch.

Supports Track 1 (single-pass, `output_tokens: 0`) and Track 2 (confidence-gated conditional thinking).

Usage:
    uv run uvicorn serve:app --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from data import encode, format_prompt, from_jev
from model import DecisionHead, add_lora, answer_logits, load_model, output_head_weight


def infer_item_probs(
    model,
    tok,
    item,
    *,
    chat: bool = True,
    label_prefix: str | None = None,
    temp: float = 1.0,
    temp_by_type: dict[str, float] | None = None,
    bidirectional_full: bool = False,
    head: DecisionHead | None = None,
    think_tau: float | None = None,
    think_max_tokens: int = 192,
    temp_think: float = 1.0,
) -> tuple[np.ndarray, int, str | None]:
    """Run single-pass readout, optionally escalating to bounded `<think>...</think>` when max(p) < think_tau.

    Returns (probs, output_tokens, think_text).
    """
    model.eval()
    if head is not None:
        head.eval()

    ids, labels = encode(tok, item, chat=chat, label_prefix=label_prefix)
    t = (temp_by_type or {}).get(item.kind, temp)
    z = np.array(
        answer_logits(model, ids, labels, bidirectional_full=bidirectional_full, head=head, kind=item.kind),
        dtype=np.float64,
    )
    z = z / t
    p = np.exp(z - z.max())
    p = p / p.sum()

    if think_tau is None or float(p.max()) >= think_tau:
        return p, 0, None

    # Track 2: Conditional Thinking (System 1.5) — bounded <think>...</think> then option-letter readout
    from mlx_lm import generate as mlx_generate

    think_prompt = format_prompt(item, tok=tok, chat=True, thinking=True)
    trace = mlx_generate(model, tok, prompt=think_prompt, max_tokens=think_max_tokens, verbose=False)
    if "</think>" in trace:
        trace_prefix = trace.split("</think>", 1)[0] + "</think>\n\n"
    else:
        trace_prefix = trace.rstrip() + "\n</think>\n\n"

    full_prompt = think_prompt + trace_prefix
    full_ids = tok.encode(full_prompt, add_special_tokens=False)
    out_toks = max(1, len(tok.encode(trace_prefix, add_special_tokens=False)))
    z_think = np.array(
        answer_logits(model, full_ids, labels, bidirectional_full=False, head=head, kind=item.kind),
        dtype=np.float64,
    )
    z_think = z_think / temp_think
    p_think = np.exp(z_think - z_think.max())
    p_think = p_think / p_think.sum()
    return p_think, out_toks, trace_prefix


def handle_systemone_request(
    payload: dict[str, Any],
    model,
    tok,
    cfg: dict[str, Any],
    head: DecisionHead | None = None,
) -> dict[str, Any]:
    """Execute a `/v1/systemone` payload (`state` + `questions` dict) and return Jev-compatible JSON."""
    state = payload["state"]
    questions: dict[str, dict[str, Any]] = payload["questions"]
    think_tau = payload.get("think_tau", cfg.get("think_tau"))
    think_max_tokens = int(payload.get("think_max_tokens", cfg.get("think_max_tokens", 192)))

    answers: dict[str, Any] = {}
    total_in, total_out = 0, 0

    for qname, q in questions.items():
        qtype = q["type"]
        # Normalize System One API schemas: `criteria` can be a string for `noul`
        q_norm = dict(q)
        if qtype == "noul" and isinstance(q.get("criteria"), str):
            q_norm["instructions"] = q.get("instructions") or q["criteria"]
            q_norm["criteria"] = None
        elif "instructions" not in q_norm:
            q_norm["instructions"] = q.get("question") or f"Evaluate {qname}."

        first = {"choice": next(iter(q_norm.get("criteria") or {}), None), "noul": "yes", "score": 0}[qtype]
        item = from_jev(state, q_norm, first)
        ids_check, _ = encode(tok, item, chat=cfg.get("chat", True), label_prefix=cfg.get("label_prefix"))
        total_in += len(ids_check)

        p, n_out, trace = infer_item_probs(
            model,
            tok,
            item,
            chat=cfg.get("chat", True),
            label_prefix=cfg.get("label_prefix"),
            temp=cfg.get("temp", 1.0),
            temp_by_type=cfg.get("temp_by_type"),
            bidirectional_full=cfg.get("bidirectional_full", False),
            head=head,
            think_tau=think_tau,
            think_max_tokens=think_max_tokens,
            temp_think=cfg.get("temp_think", 1.0),
        )
        total_out += n_out
        opt_ids = [o.split(":", 1)[0] for o in item.options]
        probs_map = {k: round(float(v), 6) for k, v in zip(opt_ids, p, strict=True)}
        conf = round(float(p.max()), 6)

        if qtype == "noul":
            ans: dict[str, Any] = {"noul": probs_map["true"], "confidence": conf}
        elif qtype == "choice":
            best = opt_ids[int(np.argmax(p))]
            ans = {"choice": best, "probabilities": probs_map, "confidence": conf}
        else:
            exp_score = float(np.dot(np.arange(len(p)), p))
            ans = {"score": round(exp_score, 4), "probabilities": probs_map, "confidence": conf}
        if trace is not None:
            ans["thinking"] = trace
        answers[qname] = ans

    return {"answers": answers, "usage": {"input_tokens": total_in, "output_tokens": total_out}}


def load_runtime(adapter_path: str | None = None, model_name: str = "Qwen/Qwen3.5-4B"):
    cfg: dict[str, Any] = {"model": model_name, "chat": True, "label_prefix": "", "temp": 1.0}
    if adapter_path and Path(adapter_path).with_suffix(".json").exists():
        cfg = json.load(open(Path(adapter_path).with_suffix(".json")))
    model, tok = load_model(cfg["model"])
    head = None
    if adapter_path:
        add_lora(model, cfg["rank"], cfg["alpha"], cfg["layers"], tuple(cfg["targets"]))
        raw = dict(mx.load(adapter_path))
        lora_w = {k: v for k, v in raw.items() if not k.startswith("head.")}
        model.load_weights(list(lora_w.items()), strict=False)
        head_w = {k[len("head.") :]: v for k, v in raw.items() if k.startswith("head.")}
        if head_w:
            prefix = cfg.get("label_prefix", "")
            all_ids = [tok.encode(f"{prefix}{c}", add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
            base_w = output_head_weight(model)[mx.array(all_ids)]
            head = DecisionHead(base_w, softcap=cfg.get("head_softcap", 30.0), learn_temps="log_temps" in head_w)
            head.load_weights(list(head_w.items()), strict=False)
    model.eval()
    return model, tok, cfg, head


try:
    from fastapi import FastAPI

    app = FastAPI(title="nanohunch /v1/systemone", version="2.0")
    _STATE: dict[str, Any] = {}
    _LOCK = asyncio.Lock()

    def _get_runtime():
        if "model" not in _STATE:
            m, t, c, h = load_runtime(
                adapter_path=os.environ.get("NANOHUNCH_ADAPTER"),
                model_name=os.environ.get("NANOHUNCH_MODEL", "Qwen/Qwen3.5-4B"),
            )
            _STATE.update(model=m, tok=t, cfg=c, head=h)
        return _STATE["model"], _STATE["tok"], _STATE["cfg"], _STATE["head"]

    @app.post("/v1/systemone")
    async def systemone(payload: dict[str, Any]):
        async with _LOCK:
            model, tok, cfg, head = _get_runtime()
            return handle_systemone_request(payload, model, tok, cfg, head=head)
except ImportError:
    app = None
