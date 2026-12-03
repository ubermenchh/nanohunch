"""Modal CUDA training & evaluation harness for nanohunch v2 (Qwen3.5-4B + DecisionBank-260k).

Runs on Modal H100 with PyTorch + transformers + PEFT + flash-linear-attention for fast
hybrid GatedDeltaNet training (100x+ faster than MLX autograd fallback), while staying
100% compatible with local MLX inference via `to_peft.py --from-peft`.

Usage:
    modal run modal_v2.py --action prepare_data
    modal run modal_v2.py --action phase1_gate
    modal run modal_v2.py --action train --run-name p2_10k --n-train 10000
    modal run modal_v2.py --action soup --runs s0,s1,s2 --out-run p3_soup
    modal run modal_v2.py --action eval_od --run-name p4_track1
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import modal

APP_NAME = "nanohunch-v2"
VOL_NAME = "nanohunch-v2-vol"
VOL_PATH = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# CUDA 12.6 image with latest torch (Triton >= 3.3 required by FLA), transformers (Qwen3.5), PEFT, and FLA
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch>=2.7.0",
        "transformers>=5.2.0",
        "peft>=0.14.0",
        "accelerate>=1.3.0",
        "datasets>=3.2.0",
        "safetensors>=0.5.0",
        "huggingface_hub>=0.28.0",
        "numpy>=2.0.0",
        "scipy>=1.14.0",
        "einops>=0.8.0",
        "flash-linear-attention>=0.2.0",
    )
    .env(
        {
            "HF_HOME": f"{VOL_PATH}/hf_cache",
            "TRITON_CACHE_DIR": f"{VOL_PATH}/triton_cache",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "datasets>=3.2.0",
        "huggingface_hub[hf_transfer]>=0.28.0",
        "numpy>=2.0.0",
        "safetensors>=0.5.0",
    )
    .env(
        {
            "HF_HOME": f"{VOL_PATH}/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
    )
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TIER_WEIGHTS = {"easy": 0.1, "standard": 0.2, "judge": 0.3, "hard": 0.4}
TYPES = ("choice", "noul", "score")
QWEN35_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
QWEN3_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

SYSTEM_PROMPT = (
    "You are a calibrated decision engine. Read the state, question, and options, "
    "then respond with only the single option letter."
)


# ---------------------------------------------------------------------------
# Pure-Python data & metric helpers (identical to data.py & dev_eval.py)
# ---------------------------------------------------------------------------


def group_bucket(group_id: str, mod: int = 50) -> int:
    return int(hashlib.md5(group_id.encode("utf-8")).hexdigest()[:8], 16) % mod


def from_decisionbank(row: dict) -> dict | None:
    raw_opts = row["options"]
    if isinstance(raw_opts, str):
        raw_opts = json.loads(raw_opts)
    if not (2 <= len(raw_opts) <= len(LETTERS)):
        return None
    opts = []
    for o in raw_opts:
        oid = str(o.get("id", ""))
        desc = str(o.get("description") or oid)
        opts.append(desc if desc == oid else f"{oid}: {desc}")
    gold = int(row["label"])
    if not (0 <= gold < len(opts)):
        return None
    dist = row.get("target_distribution")
    target_probs = None
    if dist is not None and len(dist) == len(opts):
        s = float(sum(dist))
        if s > 0:
            target_probs = [float(x) / s for x in dist]
    p = target_probs[gold] if target_probs is not None else 1.0
    qtype = row.get("qtype") or "choice"
    if qtype == "yes/no":
        qtype = "noul"
    state_raw = row["state"]
    state_str = state_raw if isinstance(state_raw, str) else json.dumps(state_raw, ensure_ascii=False)
    return {
        "state": state_str,
        "question": row["question"],
        "options": opts,
        "gold": gold,
        "p": p,
        "kind": qtype,
        "target_probs": target_probs,
        "tier": row.get("tier"),
        "family": row.get("family"),
        "group_id": row.get("group_id") or row.get("id"),
        "state_is_json": bool(row.get("state_is_json", False)),
    }


def format_prompt(tok, item: dict, chat: bool = True, thinking: bool = False) -> str:
    options = [f"{LETTERS[j]}. {o}" for j, o in enumerate(item["options"])]
    if not chat:
        return "\n".join([item["state"], "", f"Question: {item['question']}", *options, "Answer:"])
    user_msg = "\n".join([item["state"], "", f"Question: {item['question']}", *options])
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def from_jev(state, q: dict, answer, tier: str | None = None, family: str | None = None) -> dict:
    crit = q.get("criteria") or {}
    qtype = q["type"]
    if qtype == "noul":
        ids = ["true", "false"]
        texts = [crit.get(k) or f"The proposition is {k}." for k in ids]
        answer = "true" if answer in (True, "yes", "true") else "false"
    elif qtype == "choice":
        ids, texts = list(crit), [t or k for k, t in crit.items()]
    else:
        ids, texts = [str(i) for i in range(len(crit))], list(crit)
    state_is_json = not isinstance(state, str)
    state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    options = [f"{k}: {t}" for k, t in zip(ids, texts, strict=True)]
    return {
        "state": state_str,
        "question": q["instructions"],
        "options": options,
        "gold": ids.index(str(answer)),
        "p": q.get("teacher_p", 1.0),
        "kind": qtype,
        "target_probs": None,
        "tier": tier,
        "family": family,
        "state_is_json": state_is_json,
        "option_ids": ids,
    }


def single_token_id(tok, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected 1 token for {text!r}, got {ids}")
    return ids[0]


def get_label_ids(tok, k: int, chat: bool = True, label_prefix: str | None = None) -> list[int]:
    if label_prefix is None:
        label_prefix = "" if chat else " "
    return [single_token_id(tok, f"{label_prefix}{LETTERS[i]}") for i in range(k)]


def encode_item(tok, item: dict, chat: bool = True, label_prefix: str | None = None, max_len: int = 1536):
    prompt = format_prompt(tok, item, chat=chat, thinking=False)
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) > max_len:
        # Keep tail (question + options + assistant prompt) and head context
        head_n = max_len // 3
        tail_n = max_len - head_n
        ids = ids[:head_n] + ids[-tail_n:]
    labels = get_label_ids(tok, len(item["options"]), chat=chat, label_prefix=label_prefix)
    return ids, labels


def shuffle_item(item: dict, rng: random.Random, force_perm: list[int] | None = None) -> dict:
    k = len(item["options"])
    if force_perm is not None:
        perm = force_perm
    elif item["kind"] == "score":
        # Preserve ordinal scale: 50% ascending, 50% reversed
        perm = list(range(k)) if rng.random() < 0.5 else list(range(k - 1, -1, -1))
    else:
        perm = list(range(k))
        rng.shuffle(perm)
    tp = item.get("target_probs")
    new_tp = [tp[i] for i in perm] if tp is not None else None
    return {
        **item,
        "options": [item["options"][i] for i in perm],
        "gold": perm.index(item["gold"]),
        "target_probs": new_tp,
    }


def build_target_dist(item: dict, tau: float = 0.75) -> list[float]:
    k = len(item["options"])
    tp = item.get("target_probs")
    if tp is not None and len(tp) == k:
        s = sum(tp)
        if s > 0:
            return [x / s for x in tp]
    if item["kind"] == "score" and k > 2:
        raw = [math.exp(-abs(i - item["gold"]) / tau) for i in range(k)]
        s = sum(raw)
        return [x / s for x in raw]
    p = float(item.get("p", 1.0))
    other = (1.0 - p) / max(k - 1, 1)
    return [p if i == item["gold"] else other for i in range(k)]


def od_ece(pairs: list[tuple[float, float]], bins: int = 10) -> float | None:
    if not pairs:
        return None
    sums: dict[int, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])
    for p, y in pairs:
        p = min(max(float(p), 0.0), 1.0)
        b = sums[min(int(p * bins), bins - 1)]
        b[0] += 1
        b[1] += p
        b[2] += float(y)
    return sum(n / len(pairs) * abs(o / n - f / n) for n, f, o in sums.values())


def nrps(probs, gold: int) -> float:
    k = len(probs)
    if k <= 1:
        return 0.0
    cum, total = 0.0, 0.0
    for level in range(k - 1):
        cum += float(probs[level])
        total += (cum - (1.0 if gold <= level else 0.0)) ** 2
    return total / (k - 1)


def score_predictions(items: list[dict], probs_list: list, flip_flags: list[bool] | None = None) -> dict:
    import numpy as np

    by_type_tier: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_type_all: dict[str, list[dict]] = defaultdict(list)
    for item, p in zip(items, probs_list, strict=True):
        p = np.asarray(p, dtype=np.float64)
        p = p / max(p.sum(), 1e-12)
        qtype = item["kind"] if item["kind"] in TYPES else "choice"
        tier = item.get("tier") if item.get("tier") in TIER_WEIGHTS else ("hard" if item.get("p", 1.0) < 0.8 else "standard")
        k = len(item["options"])
        pred = int(np.argmax(p))
        hit = pred == item["gold"]
        rec: dict = {"hit": hit, "k": k, "conf": float(p[pred]), "tier": tier}
        if qtype == "choice":
            rec["chance"] = 1.0 / k
        elif qtype == "noul":
            rec["p_yes"] = float(p[0])
            rec["y"] = 1.0 if item["gold"] == 0 else 0.0
            rec["hit"] = (rec["p_yes"] >= 0.5) == (item["gold"] == 0)
        elif qtype == "score":
            exp_lvl = float(np.dot(np.arange(k), p))
            mid_lvl = (k - 1) / 2.0
            rec["nmae"] = abs(exp_lvl - item["gold"]) / max(k - 1, 1)
            rec["mid_nmae"] = abs(mid_lvl - item["gold"]) / max(k - 1, 1)
            rec["nrps"] = nrps(p, item["gold"])
        by_type_tier[(qtype, tier)].append(rec)
        by_type_all[qtype].append(rec)

    intel_by_type: dict[str, float] = {}
    for qtype in TYPES:
        tw_sum, val_sum = 0.0, 0.0
        for tier, w in TIER_WEIGHTS.items():
            recs = by_type_tier.get((qtype, tier))
            if not recs:
                continue
            if qtype == "choice":
                acc = np.mean([r["hit"] for r in recs])
                c = np.mean([r["chance"] for r in recs])
                comp = max(0.0, 100.0 * (acc - c) / max(1.0 - c, 1e-6))
            elif qtype == "noul":
                acc = np.mean([r["hit"] for r in recs])
                comp = max(0.0, 100.0 * (acc - 0.5) / 0.5)
            else:
                nmae = np.mean([r["nmae"] for r in recs])
                mid = np.mean([r["mid_nmae"] for r in recs])
                comp = max(0.0, 100.0 * (1.0 - nmae / max(mid, 1e-6)))
            tw_sum += w
            val_sum += w * comp
        if tw_sum > 0:
            intel_by_type[qtype] = float(min(100.0, max(0.0, val_sum / tw_sum)))

    cal_by_type: dict[str, float] = {}
    if by_type_all["choice"]:
        hard_c = [r for r in by_type_all["choice"] if r["tier"] == "hard"] or by_type_all["choice"]
        e = od_ece([(r["conf"], float(r["hit"])) for r in hard_c]) or 0.0
        cal_by_type["choice"] = max(0.0, 100.0 * (1.0 - e / 0.5))
    if by_type_all["noul"]:
        e = od_ece([(r["p_yes"], r["y"]) for r in by_type_all["noul"]]) or 0.0
        cal_by_type["noul"] = max(0.0, 100.0 * (1.0 - e / 0.5))
    if by_type_all["score"]:
        e = od_ece([(r["conf"], float(r["hit"])) for r in by_type_all["score"]]) or 0.0
        mean_nrps = float(np.mean([r["nrps"] for r in by_type_all["score"]]))
        cal_by_type["score"] = 0.5 * (max(0.0, 100.0 * (1.0 - e / 0.5)) + max(0.0, 100.0 * (1.0 - mean_nrps)))

    intelligence = float(np.mean(list(intel_by_type.values()))) if intel_by_type else 0.0
    calibration = float(np.mean(list(cal_by_type.values()))) if cal_by_type else 0.0
    capability = 0.5 * (intelligence + calibration)
    hard_all = [r for recs in by_type_all.values() for r in recs if r["tier"] == "hard"]
    hard_err = float(1.0 - np.mean([r["hit"] for r in hard_all])) if hard_all else 0.0
    mean_score_nrps = float(np.mean([r["nrps"] for r in by_type_all["score"]])) if by_type_all["score"] else None
    out = {
        "n": len(items),
        "capability": round(capability, 2),
        "intelligence": round(intelligence, 2),
        "calibration": round(calibration, 2),
        "intel_by_type": {k: round(v, 2) for k, v in intel_by_type.items()},
        "cal_by_type": {k: round(v, 2) for k, v in cal_by_type.items()},
        "score_nrps": round(mean_score_nrps, 4) if mean_score_nrps is not None else None,
        "hard_error_rate": round(hard_err, 4),
        "acc_by_type": {
            t: round(float(np.mean([r["hit"] for r in by_type_all[t]])), 4)
            for t in TYPES
            if by_type_all[t]
        },
    }
    if flip_flags is not None:
        out["flip_rate"] = round(float(np.mean(flip_flags)), 4)
    return out


def fit_temperatures_from_logits(items: list[dict], logits_list: list) -> tuple[float, dict[str, float]]:
    """Fit global and per-type temperatures minimizing NLL on logits (never run on OD!)."""
    import numpy as np

    grid = np.geomspace(0.25, 4.0, 120)

    def _fit(subset_idx: list[int]) -> float:
        if not subset_idx:
            return 1.0
        best_t, best_nll = 1.0, float("inf")
        for t in grid:
            nll = 0.0
            for idx in subset_idx:
                z = logits_list[idx] / t
                z = z - z.max()
                lse = math.log(float(np.exp(z).sum()))
                nll += lse - float(z[items[idx]["gold"]])
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return round(best_t, 4)

    all_idx = list(range(len(items)))
    global_t = _fit(all_idx)
    by_type = {}
    for qtype in TYPES:
        idx = [i for i, it in enumerate(items) if it["kind"] == qtype]
        if idx:
            by_type[qtype] = _fit(idx)
    return global_t, by_type


# ---------------------------------------------------------------------------
# PyTorch Model & Bidirectional Full-Attention + DecisionHead Helpers
# ---------------------------------------------------------------------------


def _load_hf_model_and_tok(model_id: str, gradient_checkpointing: bool = False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    def _try_local(fn, *args, **kwargs):
        try:
            return fn(*args, local_files_only=True, **kwargs)
        except Exception:
            return fn(*args, local_files_only=False, **kwargs)

    tok = _try_local(AutoTokenizer.from_pretrained, model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    cfg = _try_local(AutoConfig.from_pretrained, model_id, trust_remote_code=True)
    model = None
    if getattr(cfg, "model_type", "") == "qwen3_5":
        try:
            from transformers import Qwen3_5ForConditionalGeneration

            model = _try_local(
                Qwen3_5ForConditionalGeneration.from_pretrained,
                model_id,
                dtype=torch.bfloat16,
                device_map="cuda",
                trust_remote_code=True,
                use_kernels=False,
            )
            # Free vision tower VRAM since nanohunch is text-only; keep model.language_model prefix intact
            if hasattr(model, "model") and hasattr(model.model, "visual"):
                del model.model.visual
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"Qwen3_5ForConditionalGeneration load note: {exc}; falling back to AutoModelForCausalLM")
    if model is None:
        model = _try_local(
            AutoModelForCausalLM.from_pretrained,
            model_id,
            dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
            use_kernels=False,
        )
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "config"):
            model.config.use_cache = False
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            model.model.language_model.config.use_cache = False
    return model, tok


def _get_text_backbone_and_head(model):
    """Return (text_model, lm_head, layers, hidden_size) across raw or PEFT-wrapped Qwen3 / Qwen3.5."""
    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    lm_head = base.lm_head
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        text_model = base.model.language_model
    elif hasattr(base, "model"):
        text_model = base.model
    else:
        raise RuntimeError(f"Unexpected model structure: {type(base)}")
    layers = text_model.layers
    hidden_size = text_model.config.hidden_size
    return text_model, lm_head, layers, hidden_size


class BidirectionalFullAttentionContext:
    """Temporarily replaces the causal mask on full_attention layers with a pad-only bidirectional mask."""

    def __init__(self, model, lengths, seq_len: int, dtype, device, enabled: bool = True):
        self.enabled = enabled
        self.handles = []
        if not enabled:
            return
        import torch

        _, _, layers, _ = _get_text_backbone_and_head(model)
        bsz = len(lengths)
        pos = torch.arange(seq_len, device=device)
        valid = pos.unsqueeze(0) < lengths.unsqueeze(1)  # (B, T)
        # Allow every non-pad token to attend to every non-pad token; pad queries attend to pos 0 to avoid NaNs
        allow = valid.unsqueeze(1) & valid.unsqueeze(2)  # (B, T, T)
        allow[:, :, 0] = True
        mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=device)
        mask.masked_fill_(~allow.unsqueeze(1), torch.finfo(dtype).min)
        self.mask = mask

        def _hook(module, args, kwargs):
            if "attention_mask" in kwargs:
                kwargs["attention_mask"] = self.mask
                return args, kwargs
            # Fallback if passed positionally (hidden_states, attention_mask, ...)
            if len(args) >= 2:
                new_args = list(args)
                new_args[1] = self.mask
                return tuple(new_args), kwargs
            return args, kwargs

        for layer in layers:
            # For hybrid Qwen3.5, only full-attention layers have self_attn (linear layers have linear_attn)
            if hasattr(layer, "self_attn") and not hasattr(layer, "linear_attn"):
                self.handles.append(layer.register_forward_pre_hook(_hook, with_kwargs=True))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _make_decision_head(hidden_size: int, device, per_type_temp: bool = False):
    import torch
    import torch.nn as nn

    class DecisionHead(nn.Module):
        def __init__(self, dim: int, per_type: bool = False):
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.proj.weight)
            self.per_type_temp = per_type
            if per_type:
                self.log_temps = nn.Parameter(torch.zeros(3))
            else:
                self.log_temps = None

        def forward(self, h):
            # Backbone already applied final RMSNorm: zero-init residual only, no double-norm, no bias.
            return h + self.proj(h)

        def temp_for(self, kind: str):
            if self.log_temps is None:
                return 1.0
            idx = {"choice": 0, "noul": 1, "score": 2}.get(kind, 0)
            return torch.exp(self.log_temps[idx].clamp(-2.0, 2.0))

    return DecisionHead(hidden_size, per_type=per_type_temp).to(device=device, dtype=torch.bfloat16)


def _forward_last_hidden(model, input_ids, lengths, bidirectional_full: bool = False):
    import torch

    text_model, _, _, _ = _get_text_backbone_and_head(model)
    bsz, seq_len = input_ids.shape
    pos = torch.arange(seq_len, device=input_ids.device)
    attn_mask = (pos.unsqueeze(0) < lengths.unsqueeze(1)).long()
    with BidirectionalFullAttentionContext(
        model, lengths, seq_len, dtype=torch.bfloat16, device=input_ids.device, enabled=bidirectional_full
    ):
        out = text_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True)
    hidden = out.last_hidden_state  # (B, T, D), already final-RMSNormed
    idx = (lengths - 1).clamp(min=0)
    return hidden[torch.arange(bsz, device=input_ids.device), idx]  # (B, D)


def _bucket_len(length: int) -> int:
    for b in (128, 256, 384, 512, 768, 1024, 1536):
        if length <= b:
            return b
    return ((length + 63) // 64) * 64


def _batched_eval_logits(
    model,
    tok,
    items: list[dict],
    *,
    chat: bool = True,
    label_prefix: str | None = None,
    bidirectional_full: bool = False,
    head=None,
    batch_size: int = 24,
    max_len: int = 1536,
):
    """Fast length-sorted batched evaluation returning list of numpy logit vectors in original item order."""
    import numpy as np
    import torch

    model.eval()
    if head is not None:
        head.eval()
    _, lm_head, _, _ = _get_text_backbone_and_head(model)
    w_out = lm_head.weight  # (V, D)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    encoded = []
    for orig_i, it in enumerate(items):
        ids, labels = encode_item(tok, it, chat=chat, label_prefix=label_prefix, max_len=max_len)
        encoded.append((orig_i, ids, labels, it["kind"]))

    encoded.sort(key=lambda x: len(x[1]))
    results: list[np.ndarray | None] = [None] * len(items)

    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            lens = [len(c[1]) for c in chunk]
            tmax = _bucket_len(max(lens))
            buf = torch.full((len(chunk), tmax), pad_id, dtype=torch.long, device="cuda")
            for bi, (_, ids, _, _) in enumerate(chunk):
                buf[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lengths = torch.tensor(lens, dtype=torch.long, device="cuda")
            h = _forward_last_hidden(model, buf, lengths, bidirectional_full=bidirectional_full)
            if head is not None:
                h = head(h)
            for bi, (orig_i, _, labels, kind) in enumerate(chunk):
                lab_t = torch.tensor(labels, dtype=torch.long, device="cuda")
                z = (h[bi].float() @ w_out[lab_t].float().T)
                if head is not None and head.log_temps is not None:
                    z = z / head.temp_for(kind).float()
                results[orig_i] = z.cpu().numpy().astype(np.float64)
    return results


def _evaluate_items_full(
    model,
    tok,
    items: list[dict],
    *,
    chat: bool = True,
    label_prefix: str | None = None,
    bidirectional_full: bool = False,
    head=None,
    batch_size: int = 24,
    check_flip: bool = False,
    temp: float | None = None,
    temp_by_type: dict[str, float] | None = None,
):
    import numpy as np

    logits = _batched_eval_logits(
        model,
        tok,
        items,
        chat=chat,
        label_prefix=label_prefix,
        bidirectional_full=bidirectional_full,
        head=head,
        batch_size=batch_size,
    )

    def _to_probs(t_glob: float, t_map: dict[str, float] | None):
        out = []
        for it, z in zip(items, logits, strict=True):
            t = (t_map or {}).get(it["kind"], t_glob)
            zz = z / t
            p = np.exp(zz - zz.max())
            p = p / p.sum()
            out.append(p)
        return out

    raw_metrics = score_predictions(items, _to_probs(1.0, None))
    # Cross-validated (2-fold) temperature fit on dev so dev temp evaluation isn't optimistic
    half = len(items) // 2
    t_a, tm_a = fit_temperatures_from_logits(items[:half], logits[:half])
    t_b, tm_b = fit_temperatures_from_logits(items[half:], logits[half:])
    cv_probs = []
    for i, (it, z) in enumerate(zip(items, logits, strict=True)):
        tm = tm_b if i < half else tm_a
        t = tm.get(it["kind"], t_b if i < half else t_a)
        zz = z / t
        p = np.exp(zz - zz.max())
        cv_probs.append(p / p.sum())
    cv_metrics = score_predictions(items, cv_probs)
    fit_t, fit_tm = fit_temperatures_from_logits(items, logits)

    flip_rate = None
    if check_flip:
        # Reverse order on first 400 choice/noul items to measure position-bias flip rate
        sub_idx = [i for i, it in enumerate(items) if it["kind"] in ("choice", "noul")][:400]
        rev_items = [shuffle_item(items[i], random.Random(0), force_perm=list(range(len(items[i]["options"]) - 1, -1, -1))) for i in sub_idx]
        rev_logits = _batched_eval_logits(
            model,
            tok,
            rev_items,
            chat=chat,
            label_prefix=label_prefix,
            bidirectional_full=bidirectional_full,
            head=head,
            batch_size=batch_size,
        )
        flips = []
        for idx, rz in zip(sub_idx, rev_logits, strict=True):
            k = len(items[idx]["options"])
            orig_pred = int(np.argmax(logits[idx]))
            rev_pred_unmapped = (k - 1) - int(np.argmax(rz))
            flips.append(orig_pred != rev_pred_unmapped)
        flip_rate = round(float(np.mean(flips)), 4)
        raw_metrics["flip_rate"] = flip_rate
        cv_metrics["flip_rate"] = flip_rate

    out = {
        "raw": raw_metrics,
        "temp_cv": cv_metrics,
        "fitted_temp": fit_t,
        "fitted_temp_by_type": fit_tm,
    }
    if temp is not None or temp_by_type is not None:
        out["applied_temp"] = score_predictions(items, _to_probs(temp or 1.0, temp_by_type))
    return out, logits


# ---------------------------------------------------------------------------
# Modal Remote Functions
# ---------------------------------------------------------------------------


@app.function(image=cpu_image, volumes={VOL_PATH: vol}, timeout=1800, cpu=4, memory=16384)
def prepare_data_remote(models: list[str]):
    """Download DecisionBank-260k splits + model weights onto the shared Volume on cheap CPU."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    data_dir = Path(VOL_PATH) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "decisionbank_train.jsonl"
    dev_path = data_dir / "dev_eval_2k.jsonl"

    if not train_path.exists() or not dev_path.exists():
        print("Downloading & splitting jgeuter/DecisionBank (DecisionBank-260k)...")
        t0 = time.time()
        ds = load_dataset("jgeuter/DecisionBank", "DecisionBank-260k", split="train")
        train_rows = []
        val_rows = []
        for row in ds:
            item = from_decisionbank(row)
            if item is None:
                continue
            gid = item["group_id"] or ""
            if group_bucket(gid, 50) == 0:
                val_rows.append(item)
            else:
                train_rows.append(item)
        rng = random.Random(42)
        rng.shuffle(train_rows)
        rng.shuffle(val_rows)

        with open(train_path, "w", encoding="utf-8") as f:
            for it in train_rows:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

        # Stratified 2k dev set matching local dev_eval.py exactly
        buckets: dict[str, list[dict]] = defaultdict(list)
        for it in val_rows:
            buckets[it["kind"]].append(it)
        selected: list[dict] = []
        quotas = {"choice": 900, "noul": 700, "score": 400}
        for k, q in quotas.items():
            selected.extend(buckets[k][:q])
        if len(selected) < 2000:
            rem = [it for k in buckets for it in buckets[k][quotas.get(k, 0) :]]
            selected.extend(rem[: 2000 - len(selected)])
        with open(dev_path, "w", encoding="utf-8") as f:
            for it in selected[:2000]:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(
            f"Prepared train={len(train_rows)} val_pool={len(val_rows)} dev={len(selected)} "
            f"in {time.time() - t0:.1f}s"
        )
    else:
        print("DecisionBank splits already present on volume.")

    for m in models:
        print(f"Caching HF model {m}...")
        snapshot_download(m, ignore_patterns=["*.gguf", "*.onnx", "*.msgpack", "*.h5"])
    vol.commit()
    return {"train_exists": train_path.exists(), "dev_exists": dev_path.exists(), "models": models}


@app.function(image=gpu_image, gpu="H100", volumes={VOL_PATH: vol}, timeout=1200)
def phase1_gate_remote(limit: int = 2000):
    """Phase 1 Go/No-Go: evaluate Qwen3-4B vs Qwen3.5-4B-Base vs Qwen3.5-4B (prefix & bidirectional)."""
    import torch

    dev_path = Path(VOL_PATH) / "data" / "dev_eval_2k.jsonl"
    items = [json.loads(line) for line in open(dev_path, encoding="utf-8") if line.strip()][:limit]
    print(f"Phase 1 gate on {len(items)} dev_eval items (torch={torch.__version__})")

    configs = [
        ("qwen3_4b_raw", "Qwen/Qwen3-4B-Instruct-2507", False, " ", False),
        ("qwen35_4b_base_raw", "Qwen/Qwen3.5-4B-Base", False, " ", False),
        ("qwen35_4b_chat_noprefix", "Qwen/Qwen3.5-4B", True, "", False),
        ("qwen35_4b_chat_space", "Qwen/Qwen3.5-4B", True, " ", False),
        ("qwen35_4b_chat_bidir", "Qwen/Qwen3.5-4B", True, "", True),
    ]

    results = {}
    loaded_id = None
    model = tok = None
    for name, model_id, chat, prefix, bidir in configs:
        t0 = time.time()
        if model_id != loaded_id:
            if model is not None:
                del model
                torch.cuda.empty_cache()
            model, tok = _load_hf_model_and_tok(model_id)
            loaded_id = model_id
            # Log layer architecture once
            _, _, layers, hdim = _get_text_backbone_and_head(model)
            ltypes = defaultdict(int)
            for lyr in layers:
                ltypes["linear_attn" if hasattr(lyr, "linear_attn") else "full_attention"] += 1
            print(f"Loaded {model_id}: {len(layers)} layers, D={hdim}, types={dict(ltypes)}")

        metrics, _ = _evaluate_items_full(
            model,
            tok,
            items,
            chat=chat,
            label_prefix=prefix,
            bidirectional_full=bidir,
            batch_size=24,
            check_flip=True,
        )
        metrics["elapsed_s"] = round(time.time() - t0, 1)
        results[name] = metrics
        print(
            f"[{name}] raw Cap={metrics['raw']['capability']} "
            f"(Int={metrics['raw']['intelligence']} Cal={metrics['raw']['calibration']}) "
            f"| temp_cv Cap={metrics['temp_cv']['capability']} "
            f"(Int={metrics['temp_cv']['intelligence']} Cal={metrics['temp_cv']['calibration']}) "
            f"| flip={metrics['raw']['flip_rate']} | t={metrics['elapsed_s']}s"
        )

    out_path = Path(VOL_PATH) / "runs" / "phase1_gate.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()
    return results


@app.function(image=gpu_image, gpu="B200", volumes={VOL_PATH: vol}, timeout=5400)
def train_run_remote(cfg: dict):
    """Train a LoRA (+ optional DecisionHead) model on DecisionBank-260k on B200 (192GB VRAM, no grad ckpt)."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file, save_file

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t_start = time.time()
    run_name = cfg["run_name"]
    model_id = cfg.get("model", "Qwen/Qwen3.5-4B")
    n_train = cfg.get("n_train", 10000)
    skip_train = cfg.get("skip_train", 0)
    data_seed = cfg.get("data_seed", cfg.get("seed", 0))
    rank = cfg.get("rank", 32)
    alpha = cfg.get("alpha", 64)
    lr = cfg.get("lr", 1e-4)
    epochs = cfg.get("epochs", 1)
    micro_batch = cfg.get("micro_batch", 16)
    accum_eff = cfg.get("accum", 64)
    max_len = cfg.get("max_len", 1024)
    seed = cfg.get("seed", 0)
    chat = cfg.get("chat", True)
    label_prefix = cfg.get("label_prefix", "" if chat else " ")
    bidir = cfg.get("bidirectional", False)
    rps_weight = cfg.get("rps_weight", 0.25)
    use_head = cfg.get("use_head", False)
    head_temps = cfg.get("head_temps", False)
    consistency_w = cfg.get("consistency_weight", 0.0)
    extra_data = cfg.get("extra_data", None)
    extra_ratio = cfg.get("extra_ratio", 0.15)
    think_data = cfg.get("think_data", None)
    think_ratio = cfg.get("think_ratio", 0.25)
    init_from = cfg.get("init_from", None)
    grad_ckpt = cfg.get("grad_ckpt", False)

    random.seed(seed)
    torch.manual_seed(seed)

    print(f"=== Training {run_name} | model={model_id} n={n_train} r={rank} lr={lr} bidir={bidir} rps={rps_weight} head={use_head} cons={consistency_w} ===")

    model, tok = _load_hf_model_and_tok(model_id, gradient_checkpointing=grad_ckpt)
    _, lm_head, layers, hidden_size = _get_text_backbone_and_head(model)
    is_qwen35 = any(hasattr(lyr, "linear_attn") for lyr in layers)
    targets = QWEN35_TARGETS if is_qwen35 else QWEN3_TARGETS

    head = _make_decision_head(hidden_size, device="cuda", per_type_temp=head_temps) if use_head else None

    if init_from:
        init_dir = Path(VOL_PATH) / "runs" / init_from
        print(f"Initializing LoRA from {init_dir}")
        model = PeftModel.from_pretrained(model, str(init_dir), is_trainable=True)
        head_p = init_dir / "head.safetensors"
        if head is not None and head_p.exists():
            head.load_state_dict(load_file(str(head_p)), strict=False)
    else:
        lcfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=targets,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    if grad_ckpt:
        model.enable_input_require_grads()

    # Load training data
    train_path = Path(VOL_PATH) / "data" / "decisionbank_train.jsonl"
    all_train = []
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_train.append(json.loads(line))
    rng_data = random.Random(data_seed)
    rng_data.shuffle(all_train)
    train_items = all_train[skip_train : skip_train + n_train] if n_train else all_train[skip_train:]
    rng = random.Random(seed)

    if extra_data:
        epath = Path(VOL_PATH) / "data" / extra_data
        extra_items = [json.loads(line) for line in open(epath, encoding="utf-8") if line.strip()]
        n_extra = int(len(train_items) * extra_ratio / max(1.0 - extra_ratio, 1e-6))
        rng.shuffle(extra_items)
        if n_extra > len(extra_items):
            reps = (n_extra // len(extra_items)) + 1
            extra_items = (extra_items * reps)[:n_extra]
        else:
            extra_items = extra_items[:n_extra]
        print(f"Mixing {len(extra_items)} extra items from {extra_data} with {len(train_items)} base items")
        train_items = train_items + extra_items
        rng.shuffle(train_items)

    think_items = []
    if think_data:
        tpath = Path(VOL_PATH) / "data" / think_data
        think_items = [json.loads(line) for line in open(tpath, encoding="utf-8") if line.strip()]
        print(f"Loaded {len(think_items)} concise thinking SFT examples from {think_data}")

    # Pre-encode all training examples (shuffling options cleanly each epoch)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    if head is not None:
        params += list(head.parameters())

    accum_steps = max(1, accum_eff // micro_batch)
    total_examples = len(train_items) * epochs
    total_opt_steps = max(1, total_examples // accum_eff)
    warmup_steps = max(1, int(total_opt_steps * 0.05))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    _, lm_head, _, _ = _get_text_backbone_and_head(model)
    w_out = lm_head.weight

    model.train()
    if head is not None:
        head.train()

    opt.zero_grad(set_to_none=True)
    opt_step = 0
    running_loss = 0.0
    running_n = 0
    think_idx = 0

    for ep in range(epochs):
        ep_rng = random.Random(seed * 100 + ep)
        order = list(range(len(train_items)))
        ep_rng.shuffle(order)

        # Process in megabatches of 512 so we can length-bucket within each megabatch (zero padding waste!)
        mega = 512
        for m_start in range(0, len(order), mega):
            m_idx = order[m_start : m_start + mega]
            encoded_batch = []
            for idx in m_idx:
                it = shuffle_item(train_items[idx], ep_rng)
                ids, labels = encode_item(tok, it, chat=chat, label_prefix=label_prefix, max_len=max_len)
                tgt = build_target_dist(it)
                pair_ids = pair_labels = pair_perm = None
                if consistency_w > 0 and it["kind"] in ("choice", "noul") and len(it["options"]) >= 2:
                    k = len(it["options"])
                    perm = list(range(k - 1, -1, -1))
                    it2 = shuffle_item(it, ep_rng, force_perm=perm)
                    pair_ids, pair_labels = encode_item(tok, it2, chat=chat, label_prefix=label_prefix, max_len=max_len)
                    pair_perm = perm
                encoded_batch.append((ids, labels, tgt, it["kind"], pair_ids, pair_labels, pair_perm))

            # Sort within megabatch by sequence length and pack by dynamic token budget (B200 192GB)
            encoded_batch.sort(key=lambda x: len(x[0]))
            token_budget = 8192 if consistency_w > 0 else 14336
            max_bs = 16 if consistency_w > 0 else 48
            mb_list = []
            cur = []
            for ex in encoded_batch:
                cand_len = _bucket_len(len(ex[0]))
                if cur and (len(cur) >= max_bs or (len(cur) + 1) * cand_len > token_budget):
                    mb_list.append(cur)
                    cur = []
                cur.append(ex)
            if cur:
                mb_list.append(cur)
            ep_rng.shuffle(mb_list)

            for mb in mb_list:
                # 1) Standard single-pass decision batch
                lens = [len(x[0]) for x in mb]
                tmax = _bucket_len(max(lens))
                buf = torch.full((len(mb), tmax), pad_id, dtype=torch.long, device="cuda")
                for bi, ex in enumerate(mb):
                    buf[bi, : len(ex[0])] = torch.tensor(ex[0], dtype=torch.long)
                lengths = torch.tensor(lens, dtype=torch.long, device="cuda")

                h = _forward_last_hidden(model, buf, lengths, bidirectional_full=bidir)
                if head is not None:
                    h = head(h)

                # Optional paired-order batch for consistency KL
                h_pair = None
                if consistency_w > 0:
                    p_indices = [bi for bi, ex in enumerate(mb) if ex[4] is not None]
                    if p_indices:
                        p_lens = [len(mb[bi][4]) for bi in p_indices]
                        p_tmax = _bucket_len(max(p_lens))
                        p_buf = torch.full((len(p_indices), p_tmax), pad_id, dtype=torch.long, device="cuda")
                        for j, bi in enumerate(p_indices):
                            p_buf[j, : len(mb[bi][4])] = torch.tensor(mb[bi][4], dtype=torch.long)
                        p_lengths = torch.tensor(p_lens, dtype=torch.long, device="cuda")
                        hp = _forward_last_hidden(model, p_buf, p_lengths, bidirectional_full=bidir)
                        if head is not None:
                            hp = head(hp)
                        h_pair = {bi: hp[j] for j, bi in enumerate(p_indices)}

                batch_loss = torch.tensor(0.0, device="cuda", dtype=torch.float32)
                for bi, (_, labels, tgt, kind, _, pair_labels, pair_perm) in enumerate(mb):
                    lab_t = torch.tensor(labels, dtype=torch.long, device="cuda")
                    z = h[bi].float() @ w_out[lab_t].float().T
                    if head is not None and head.log_temps is not None:
                        z = z / head.temp_for(kind).float()
                    log_p = F.log_softmax(z, dim=-1)
                    q = torch.tensor(tgt, dtype=torch.float32, device="cuda")
                    ce = -(q * log_p).sum()
                    loss_i = ce
                    if rps_weight > 0 and kind == "score" and len(labels) > 2:
                        probs = torch.softmax(z, dim=-1)
                        cdf_p = torch.cumsum(probs, dim=-1)[:-1]
                        cdf_q = torch.cumsum(q, dim=-1)[:-1]
                        rps = ((cdf_p - cdf_q) ** 2).mean()
                        loss_i = loss_i + rps_weight * rps
                    if h_pair is not None and bi in h_pair:
                        plab_t = torch.tensor(pair_labels, dtype=torch.long, device="cuda")
                        z2 = h_pair[bi].float() @ w_out[plab_t].float().T
                        if head is not None and head.log_temps is not None:
                            z2 = z2 / head.temp_for(kind).float()
                        # Un-permute z2 back into original option order (perm is reversed)
                        inv_perm = torch.tensor([pair_perm.index(i) for i in range(len(pair_perm))], device="cuda")
                        z2_aligned = z2[inv_perm]
                        p1 = torch.softmax(z, dim=-1)
                        p2 = torch.softmax(z2_aligned, dim=-1)
                        lp1 = F.log_softmax(z, dim=-1)
                        lp2 = F.log_softmax(z2_aligned, dim=-1)
                        sym_kl = 0.5 * ((p1 * (lp1 - lp2)).sum() + (p2 * (lp2 - lp1)).sum())
                        loss_i = loss_i + consistency_w * sym_kl
                    batch_loss = batch_loss + loss_i

                # Exact gradient averaging over accum_eff examples regardless of dynamic micro-batch size
                scaled_loss = batch_loss / accum_eff
                scaled_loss.backward()
                running_loss += float(batch_loss.item())
                running_n += len(mb)

                # 2) Optional interleaved concise-thinking SFT micro-batch (Phase 5)
                if think_items and ep_rng.random() < think_ratio:
                    t_mb = []
                    for _ in range(min(4, len(think_items))):
                        t_mb.append(think_items[think_idx % len(think_items)])
                        think_idx += 1
                    t_seqs = []
                    t_labels_list = []
                    for tex in t_mb:
                        prompt_str = format_prompt(tok, tex["item"], chat=True, thinking=True)
                        resp_str = f"{tex['thought']}\n</think>\n\n{tex['letter']}<|im_end|>"
                        p_ids = tok.encode(prompt_str, add_special_tokens=False)
                        r_ids = tok.encode(resp_str, add_special_tokens=False)
                        if len(p_ids) + len(r_ids) > max_len + 256:
                            p_ids = p_ids[-(max_len + 256 - len(r_ids)) :]
                        full_ids = p_ids + r_ids
                        lbls = [-100] * len(p_ids) + r_ids
                        t_seqs.append(full_ids)
                        t_labels_list.append(lbls)
                    ttmax = _bucket_len(max(len(s) for s in t_seqs))
                    tbuf = torch.full((len(t_seqs), ttmax), pad_id, dtype=torch.long, device="cuda")
                    tlbl = torch.full((len(t_seqs), ttmax), -100, dtype=torch.long, device="cuda")
                    tmask = torch.zeros((len(t_seqs), ttmax), dtype=torch.long, device="cuda")
                    for bi, (s, lb) in enumerate(zip(t_seqs, t_labels_list, strict=True)):
                        tbuf[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                        tlbl[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long)
                        tmask[bi, : len(s)] = 1
                    # Thinking generation must be causal (standard language modeling)
                    text_model, _, _, _ = _get_text_backbone_and_head(model)
                    tout = text_model(input_ids=tbuf, attention_mask=tmask, use_cache=False, return_dict=True)
                    t_logits = lm_head(tout.last_hidden_state)[:, :-1, :].float()
                    t_targets = tlbl[:, 1:]
                    t_loss = F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), t_targets.reshape(-1), ignore_index=-100)
                    (1.2 * t_loss / accum_steps).backward()

                if running_n >= accum_eff:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    if opt_step % 25 == 0 or opt_step == 1:
                        elapsed = time.time() - t_start
                        print(
                            f"[{run_name}] ep={ep+1} step={opt_step}/{total_opt_steps} "
                            f"loss={running_loss / running_n:.4f} lr={sched.get_last_lr()[0]:.2e} "
                            f"t={elapsed:.0f}s"
                        )
                    running_loss = 0.0
                    running_n = 0

    if running_n > 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    train_s = time.time() - t_start
    print(f"[{run_name}] Finished training in {train_s:.1f}s. Evaluating on dev_eval_2k...")

    # Save PEFT adapter + optional head and commit immediately so work is never lost
    out_dir = Path(VOL_PATH) / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    if head is not None:
        save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(out_dir / "head.safetensors"))
    vol.commit()

    # Evaluate on dev_eval_2k.jsonl
    dev_path = Path(VOL_PATH) / "data" / "dev_eval_2k.jsonl"
    dev_items = [json.loads(line) for line in open(dev_path, encoding="utf-8") if line.strip()]
    dev_metrics, _ = _evaluate_items_full(
        model,
        tok,
        dev_items,
        chat=chat,
        label_prefix=label_prefix,
        bidirectional_full=bidir,
        head=head,
        batch_size=24,
        check_flip=True,
    )
    dev_metrics["train_s"] = round(train_s, 1)

    use_raw_temp = dev_metrics["raw"]["capability"] >= dev_metrics["temp_cv"]["capability"]
    nh_cfg = {
        "model": model_id,
        "rank": rank,
        "alpha": alpha,
        "layers": len(layers),
        "targets": targets,
        "chat": chat,
        "label_prefix": label_prefix,
        "bidirectional_full": bidir,
        "use_head": use_head,
        "head_temps": head_temps,
        "temp": 1.0 if use_raw_temp else dev_metrics["fitted_temp"],
        "temp_by_type": None if use_raw_temp else dev_metrics["fitted_temp_by_type"],
        "train_cfg": cfg,
    }
    with open(out_dir / "nanohunch_config.json", "w") as f:
        json.dump(nh_cfg, f, indent=2)
    with open(out_dir / "dev_metrics.json", "w") as f:
        json.dump(dev_metrics, f, indent=2)
    vol.commit()

    print(
        f"[{run_name}] DEV raw Cap={dev_metrics['raw']['capability']} "
        f"(Int={dev_metrics['raw']['intelligence']} Cal={dev_metrics['raw']['calibration']}) "
        f"| temp_cv Cap={dev_metrics['temp_cv']['capability']} "
        f"(Int={dev_metrics['temp_cv']['intelligence']} Cal={dev_metrics['temp_cv']['calibration']}) "
        f"| score_nrps={dev_metrics['temp_cv']['score_nrps']} "
        f"| hard_err={dev_metrics['temp_cv']['hard_error_rate']} "
        f"| flip={dev_metrics['raw']['flip_rate']}"
    )
    return {"run_name": run_name, "dev_metrics": dev_metrics, "config": nh_cfg}


@app.function(image=gpu_image, gpu="H100", volumes={VOL_PATH: vol}, timeout=1200)
def soup_runs_remote(run_names: list[str], out_run: str):
    """Weight-space average multiple PEFT runs (and optional head.safetensors) and evaluate on dev_eval_2k."""
    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    dirs = [Path(VOL_PATH) / "runs" / r for r in run_names]
    out_dir = Path(VOL_PATH) / "runs" / out_run
    out_dir.mkdir(parents=True, exist_ok=True)

    # Average adapter_model.safetensors
    state_dicts = [load_file(str(d / "adapter_model.safetensors")) for d in dirs]
    keys = list(state_dicts[0].keys())
    souped = {}
    for k in keys:
        acc = sum(sd[k].float() for sd in state_dicts) / len(state_dicts)
        souped[k] = acc.to(state_dicts[0][k].dtype).contiguous()
    save_file(souped, str(out_dir / "adapter_model.safetensors"))

    # Copy adapter_config.json
    (out_dir / "adapter_config.json").write_text((dirs[0] / "adapter_config.json").read_text())

    # Average head.safetensors if present
    has_head = all((d / "head.safetensors").exists() for d in dirs)
    if has_head:
        hsds = [load_file(str(d / "head.safetensors")) for d in dirs]
        hsouped = {
            k: (sum(sd[k].float() for sd in hsds) / len(hsds)).to(hsds[0][k].dtype).contiguous()
            for k in hsds[0]
        }
        save_file(hsouped, str(out_dir / "head.safetensors"))

    cfg = json.load(open(dirs[0] / "nanohunch_config.json"))
    cfg["souped_from"] = run_names

    # Evaluate soup on dev_eval_2k
    model, tok = _load_hf_model_and_tok(cfg["model"])
    model = PeftModel.from_pretrained(model, str(out_dir))
    _, _, _, hdim = _get_text_backbone_and_head(model)
    head = None
    if has_head:
        head = _make_decision_head(hdim, device="cuda", per_type_temp=cfg.get("head_temps", False))
        head.load_state_dict(load_file(str(out_dir / "head.safetensors")))

    dev_items = [json.loads(line) for line in open(Path(VOL_PATH) / "data" / "dev_eval_2k.jsonl", encoding="utf-8") if line.strip()]
    dev_metrics, _ = _evaluate_items_full(
        model,
        tok,
        dev_items,
        chat=cfg.get("chat", True),
        label_prefix=cfg.get("label_prefix", ""),
        bidirectional_full=cfg.get("bidirectional_full", False),
        head=head,
        batch_size=24,
        check_flip=True,
    )
    use_raw_temp = dev_metrics["raw"]["capability"] >= dev_metrics["temp_cv"]["capability"]
    cfg["temp"] = 1.0 if use_raw_temp else dev_metrics["fitted_temp"]
    cfg["temp_by_type"] = None if use_raw_temp else dev_metrics["fitted_temp_by_type"]
    with open(out_dir / "nanohunch_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    with open(out_dir / "dev_metrics.json", "w") as f:
        json.dump(dev_metrics, f, indent=2)
    vol.commit()

    print(
        f"[SOUP {out_run} from {run_names}] DEV raw Cap={dev_metrics['raw']['capability']} "
        f"| temp_cv Cap={dev_metrics['temp_cv']['capability']} "
        f"(Int={dev_metrics['temp_cv']['intelligence']} Cal={dev_metrics['temp_cv']['calibration']}) "
        f"| flip={dev_metrics['raw']['flip_rate']}"
    )
    return {"out_run": out_run, "dev_metrics": dev_metrics}


@app.function(image=gpu_image, gpu="H100", volumes={VOL_PATH: vol}, timeout=1200)
def eval_run_remote(run_name: str):
    """Evaluate an already-saved run on dev_eval_2k.jsonl."""
    from peft import PeftModel
    from safetensors.torch import load_file

    run_dir = Path(VOL_PATH) / "runs" / run_name
    if not (run_dir / "adapter_model.safetensors").exists():
        return {"error": f"No adapter_model.safetensors in {run_dir}"}
    cfg_p = run_dir / "nanohunch_config.json"
    if cfg_p.exists():
        cfg = json.load(open(cfg_p))
    else:
        pcfg = json.load(open(run_dir / "adapter_config.json"))
        cfg = {
            "model": pcfg["base_model_name_or_path"],
            "chat": True,
            "label_prefix": "",
            "bidirectional_full": "bidir" in run_name,
            "head_temps": False,
        }
    model, tok = _load_hf_model_and_tok(cfg["model"])
    model = PeftModel.from_pretrained(model, str(run_dir))
    _, _, _, hdim = _get_text_backbone_and_head(model)
    head = None
    if (run_dir / "head.safetensors").exists():
        head = _make_decision_head(hdim, device="cuda", per_type_temp=cfg.get("head_temps", False))
        head.load_state_dict(load_file(str(run_dir / "head.safetensors")))
    dev_items = [json.loads(line) for line in open(Path(VOL_PATH) / "data" / "dev_eval_2k.jsonl", encoding="utf-8") if line.strip()]
    dev_metrics, _ = _evaluate_items_full(
        model,
        tok,
        dev_items,
        chat=cfg.get("chat", True),
        label_prefix=cfg.get("label_prefix", ""),
        bidirectional_full=cfg.get("bidirectional_full", False),
        head=head,
        batch_size=24,
        check_flip=True,
    )
    cfg["temp"] = dev_metrics["fitted_temp"]
    cfg["temp_by_type"] = dev_metrics["fitted_temp_by_type"]
    with open(run_dir / "nanohunch_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    with open(run_dir / "dev_metrics.json", "w") as f:
        json.dump(dev_metrics, f, indent=2)
    vol.commit()
    print(
        f"[{run_name}] DEV raw Cap={dev_metrics['raw']['capability']} "
        f"(Int={dev_metrics['raw']['intelligence']} Cal={dev_metrics['raw']['calibration']}) "
        f"| temp_cv Cap={dev_metrics['temp_cv']['capability']} "
        f"| score_nrps={dev_metrics['raw']['score_nrps']} "
        f"| hard_err={dev_metrics['raw']['hard_error_rate']} "
        f"| flip={dev_metrics['raw']['flip_rate']}"
    )
    return dev_metrics


@app.function(image=gpu_image, gpu="H100", volumes={VOL_PATH: vol}, timeout=1200)
def audit_dev_remote(run_name: str):
    """Audit error slices on dev_eval_2k.jsonl (never OD) to guide Phase 4 robustness data."""
    import numpy as np
    from peft import PeftModel
    from safetensors.torch import load_file

    run_dir = Path(VOL_PATH) / "runs" / run_name
    cfg = json.load(open(run_dir / "nanohunch_config.json"))
    model, tok = _load_hf_model_and_tok(cfg["model"])
    model = PeftModel.from_pretrained(model, str(run_dir))
    _, _, _, hdim = _get_text_backbone_and_head(model)
    head = None
    if (run_dir / "head.safetensors").exists():
        head = _make_decision_head(hdim, device="cuda", per_type_temp=cfg.get("head_temps", False))
        head.load_state_dict(load_file(str(run_dir / "head.safetensors")))

    dev_items = [json.loads(line) for line in open(Path(VOL_PATH) / "data" / "dev_eval_2k.jsonl", encoding="utf-8") if line.strip()]
    logits = _batched_eval_logits(
        model,
        tok,
        dev_items,
        chat=cfg.get("chat", True),
        label_prefix=cfg.get("label_prefix", ""),
        bidirectional_full=cfg.get("bidirectional_full", False),
        head=head,
        batch_size=24,
    )

    by_family = defaultdict(list)
    by_tier = defaultdict(list)
    by_json = defaultdict(list)
    by_k = defaultdict(list)
    for it, z in zip(dev_items, logits, strict=True):
        hit = int(np.argmax(z)) == it["gold"]
        by_family[it.get("family") or "unknown"].append(hit)
        by_tier[it.get("tier") or "none"].append(hit)
        by_json[str(it.get("state_is_json", False))].append(hit)
        by_k[str(min(len(it["options"]), 10))].append(hit)

    summary = {
        "by_family": {k: (len(v), round(float(np.mean(v)), 3)) for k, v in sorted(by_family.items(), key=lambda kv: np.mean(kv[1]))},
        "by_tier": {k: (len(v), round(float(np.mean(v)), 3)) for k, v in by_tier.items()},
        "by_state_is_json": {k: (len(v), round(float(np.mean(v)), 3)) for k, v in by_json.items()},
        "by_k": {k: (len(v), round(float(np.mean(v)), 3)) for k, v in sorted(by_k.items(), key=lambda kv: int(kv[0]))},
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.function(image=gpu_image, gpu="B200", volumes={VOL_PATH: vol}, timeout=3600)
def distill_think_remote(run_name: str, n_scan: int = 6000, max_traces: int = 1200, seed: int = 42):
    """Find hard/uncertain DecisionBank train items using Track 1 model, then distill concise verified CoT traces."""
    import numpy as np
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file

    t0 = time.time()
    run_dir = Path(VOL_PATH) / "runs" / run_name
    cfg = json.load(open(run_dir / "nanohunch_config.json"))

    train_items = []
    with open(Path(VOL_PATH) / "data" / "decisionbank_train.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                train_items.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(train_items)
    scan_items = train_items[:n_scan]

    # Step 1: Identify items where Track 1 is wrong or uncertain (max_p < 0.78)
    base_model, tok = _load_hf_model_and_tok(cfg["model"])
    peft_model = PeftModel.from_pretrained(base_model, str(run_dir))
    _, _, _, hdim = _get_text_backbone_and_head(peft_model)
    head = None
    if (run_dir / "head.safetensors").exists():
        head = _make_decision_head(hdim, device="cuda", per_type_temp=cfg.get("head_temps", False))
        head.load_state_dict(load_file(str(run_dir / "head.safetensors")))

    logits = _batched_eval_logits(
        peft_model,
        tok,
        scan_items,
        chat=cfg.get("chat", True),
        label_prefix=cfg.get("label_prefix", ""),
        bidirectional_full=cfg.get("bidirectional_full", False),
        head=head,
        batch_size=32,
    )
    hard_items = []
    t_map = cfg.get("temp_by_type") or {}
    t_glob = cfg.get("temp", 1.0)
    for it, z in zip(scan_items, logits, strict=True):
        t = t_map.get(it["kind"], t_glob)
        zz = z / t
        p = np.exp(zz - zz.max())
        p = p / p.sum()
        if int(np.argmax(p)) != it["gold"] or float(p.max()) < 0.78:
            hard_items.append(it)
    print(f"Found {len(hard_items)}/{len(scan_items)} hard/uncertain items in {time.time() - t0:.1f}s", flush=True)
    hard_items = hard_items[: int(max_traces * 1.5)]

    # Step 2: Use base Qwen3.5-4B (adapter disabled) in concise CoT mode -> high yield in <220 tokens
    tok.padding_side = "left"
    kept = []
    bs = 64
    cot_sys = (
        "Write 2-4 brief, direct sentences of step-by-step analysis checking the facts, "
        "then end on the last line with ONLY: Answer: X (where X is a single capital option letter)."
    )
    with peft_model.disable_adapter():
        peft_model.eval()
        for start in range(0, len(hard_items), bs):
            if len(kept) >= max_traces:
                break
            chunk = hard_items[start : start + bs]
            prompts = []
            for it in chunk:
                options = [f"{LETTERS[j]}. {o}" for j, o in enumerate(it["options"])]
                user_msg = "\n".join([it["state"], "", f"Question: {it['question']}", *options])
                msgs = [{"role": "system", "content": cot_sys}, {"role": "user", "content": user_msg}]
                prompts.append(
                    tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                )
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = peft_model.generate(
                    **enc,
                    max_new_tokens=220,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            for bi, it in enumerate(chunk):
                out_text = tok.decode(gen[bi, in_len:], skip_special_tokens=True).strip()
                m = re.search(r"Answer:\s*([A-Z])\b", out_text)
                if not m:
                    continue
                gold_letter = LETTERS[it["gold"]]
                if m.group(1) != gold_letter:
                    continue
                thought = out_text[: m.start()].strip()
                if 20 <= len(thought) <= 1000:
                    kept.append({"item": it, "thought": thought, "letter": gold_letter})
            print(
                f"Distilled {len(kept)}/{max_traces} verified traces from {min(start + len(chunk), len(hard_items))}/{len(hard_items)} "
                f"hard items ({time.time() - t0:.0f}s)",
                flush=True,
            )

    out_path = Path(VOL_PATH) / "data" / "think_sft.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    vol.commit()
    print(f"Saved {len(kept)} verified concise thinking traces to {out_path} in {time.time() - t0:.1f}s", flush=True)
    return {"n_traces": len(kept), "elapsed_s": round(time.time() - t0, 1)}


def _run_conditional_thinking_eval(
    model,
    tok,
    items: list[dict],
    cfg: dict,
    head,
    taus: list[float],
    max_think_tokens: int = 256,
    temp_think_override: float | None = None,
):
    """Run Track 1 single-pass once, then generate concise <think> traces for uncertain items and sweep tau."""
    import numpy as np
    import torch

    t0 = time.time()
    chat = cfg.get("chat", True)
    label_prefix = cfg.get("label_prefix", "")
    bidir = cfg.get("bidirectional_full", False)
    t_glob = cfg.get("temp", 1.0)
    t_map = cfg.get("temp_by_type") or {}

    # 1) Single-pass logits for all items
    sp_logits = _batched_eval_logits(
        model,
        tok,
        items,
        chat=chat,
        label_prefix=label_prefix,
        bidirectional_full=bidir,
        head=head,
        batch_size=24,
    )
    sp_probs = []
    max_confs = []
    for it, z in zip(items, sp_logits, strict=True):
        t = t_map.get(it["kind"], t_glob)
        zz = z / t
        p = np.exp(zz - zz.max())
        p = p / p.sum()
        sp_probs.append(p)
        max_confs.append(float(p.max()))

    # 2) Run thinking ONLY on items below max(taus)
    max_tau = max(taus)
    need_idx = [i for i, c in enumerate(max_confs) if c < max_tau]
    print(f"Conditional thinking needed for {len(need_idx)}/{len(items)} items at max_tau={max_tau}")

    think_logits_by_idx: dict[int, np.ndarray] = {}
    n_closed = 0
    sample_thoughts = []
    if need_idx:
        tok.padding_side = "left"
        model.eval()
        _, lm_head, _, _ = _get_text_backbone_and_head(model)
        w_out = lm_head.weight
        bs = 64
        for start in range(0, len(need_idx), bs):
            chunk_idx = need_idx[start : start + bs]
            prompts = [format_prompt(tok, items[i], chat=True, thinking=True) for i in chunk_idx]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_think_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            # Build exact post-</think> prompts and extract answer letter logits in one clean pass
            post_seqs = []
            for bi, orig_i in enumerate(chunk_idx):
                out_text = tok.decode(gen[bi, in_len:], skip_special_tokens=False)
                if "</think>" in out_text:
                    n_closed += 1
                    thought = out_text.split("</think>", 1)[0].replace("<think>", "").strip()
                else:
                    thought = out_text.replace("<think>", "").strip()
                if len(sample_thoughts) < 3:
                    sample_thoughts.append({"idx": orig_i, "closed": "</think>" in out_text, "len": len(thought), "head": thought[:160]})
                full_prompt = prompts[bi] + thought + "\n</think>\n\n"
                ids = tok.encode(full_prompt, add_special_tokens=False)
                if len(ids) > 1536:
                    ids = ids[-1536:]
                post_seqs.append((orig_i, ids))

            # Forward post-</think> batch (causal, since thinking is causal)
            lens = [len(s[1]) for s in post_seqs]
            tmax = _bucket_len(max(lens))
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            buf = torch.full((len(post_seqs), tmax), pad_id, dtype=torch.long, device="cuda")
            for bi, (_, ids) in enumerate(post_seqs):
                buf[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lengths = torch.tensor(lens, dtype=torch.long, device="cuda")
            with torch.no_grad():
                h = _forward_last_hidden(model, buf, lengths, bidirectional_full=False)
                if head is not None:
                    h = head(h)
                for bi, (orig_i, _) in enumerate(post_seqs):
                    labels = get_label_ids(tok, len(items[orig_i]["options"]), chat=True, label_prefix=label_prefix)
                    lab_t = torch.tensor(labels, dtype=torch.long, device="cuda")
                    z = h[bi].float() @ w_out[lab_t].float().T
                    think_logits_by_idx[orig_i] = z.cpu().numpy().astype(np.float64)
        tok.padding_side = "right"

    if need_idx:
        print(f"Closed </think>: {n_closed}/{len(need_idx)} | samples={sample_thoughts}", flush=True)

    # Compare temp_think=1.0 vs fitted temp_think across taus
    if temp_think_override is not None:
        temp_think = temp_think_override
    elif think_logits_by_idx:
        t_items = [items[i] for i in need_idx]
        t_logits = [think_logits_by_idx[i] for i in need_idx]
        temp_think, _ = fit_temperatures_from_logits(t_items, t_logits)
    else:
        temp_think = 1.0

    # Sweep tau at both fitted temp_think and T=1.0 (choose whichever wins cleanly)
    sweep = {}
    for tau in taus:
        for t_tag, t_val in [("fitted", temp_think), ("raw1", 1.0)]:
            combined_probs = []
            n_thought = 0
            for i, _it in enumerate(items):
                if max_confs[i] < tau and i in think_logits_by_idx:
                    n_thought += 1
                    z = think_logits_by_idx[i] / t_val
                    p = np.exp(z - z.max())
                    p = p / p.sum()
                    combined_probs.append(p)
                else:
                    combined_probs.append(sp_probs[i])
            m = score_predictions(items, combined_probs)
            m["think_pct"] = round(100.0 * n_thought / len(items), 1)
            m["temp_think"] = t_val
            sweep[f"{tau}_{t_tag}"] = m
            print(
                f"[tau={tau} {t_tag}={t_val}] think={m['think_pct']}% | Cap={m['capability']} "
                f"(Int={m['intelligence']} Cal={m['calibration']}) | score_nrps={m['score_nrps']}"
            )

    return {
        "single_pass": score_predictions(items, sp_probs),
        "temp_think": temp_think,
        "sweep": sweep,
        "elapsed_s": round(time.time() - t0, 1),
    }


@app.function(image=gpu_image, gpu="H100", volumes={VOL_PATH: vol}, timeout=2400)
def eval_dev_think_remote(run_name: str, taus: list[float] | None = None, limit: int = 2000):
    """Sweep think_tau and fit temp_think strictly on dev_eval_2k.jsonl."""
    from peft import PeftModel
    from safetensors.torch import load_file

    taus = taus or [0.60, 0.70, 0.80]
    run_dir = Path(VOL_PATH) / "runs" / run_name
    cfg = json.load(open(run_dir / "nanohunch_config.json"))
    model, tok = _load_hf_model_and_tok(cfg["model"])
    model = PeftModel.from_pretrained(model, str(run_dir))
    _, _, _, hdim = _get_text_backbone_and_head(model)
    head = None
    if (run_dir / "head.safetensors").exists():
        head = _make_decision_head(hdim, device="cuda", per_type_temp=cfg.get("head_temps", False))
        head.load_state_dict(load_file(str(run_dir / "head.safetensors")))

    dev_items = [json.loads(line) for line in open(Path(VOL_PATH) / "data" / "dev_eval_2k.jsonl", encoding="utf-8") if line.strip()]
    if limit < len(dev_items):
        rng = random.Random(0)
        rng.shuffle(dev_items)
        dev_items = dev_items[:limit]
    res = _run_conditional_thinking_eval(model, tok, dev_items, cfg, head, taus=taus, max_think_tokens=220)
    with open(run_dir / "dev_think_sweep.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    return res


@app.function(image=gpu_image, gpu="H100", volumes={VOL_PATH: vol}, timeout=2400)
def eval_od_remote(run_name: str, think_tau: float | None = None, temp_think: float | None = None, force_raw_temp: bool = False):
    """Official OpenDecisions evaluation via opendecisions.jsonl + official score.py (NEVER tune on this!)."""
    import subprocess
    import sys

    import numpy as np
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from safetensors.torch import load_file

    run_dir = Path(VOL_PATH) / "runs" / run_name
    cfg = json.load(open(run_dir / "nanohunch_config.json"))
    model, tok = _load_hf_model_and_tok(cfg["model"])
    model = PeftModel.from_pretrained(model, str(run_dir))
    _, _, _, hdim = _get_text_backbone_and_head(model)
    head = None
    if (run_dir / "head.safetensors").exists():
        head = _make_decision_head(hdim, device="cuda", per_type_temp=cfg.get("head_temps", False))
        head.load_state_dict(load_file(str(run_dir / "head.safetensors")))

    od_path = hf_hub_download("jgeuter/OpenDecisions", "opendecisions.jsonl", repo_type="dataset", revision="main")
    score_script = hf_hub_download("jgeuter/OpenDecisions", "score.py", repo_type="dataset", revision="main")
    od_rows = [json.loads(line) for line in open(od_path, encoding="utf-8") if line.strip()]
    items = [from_jev(r["state"], r["question"], r["expected"], tier=r.get("tier"), family=r.get("family")) for r in od_rows]

    chat = cfg.get("chat", True)
    label_prefix = cfg.get("label_prefix", "")
    bidir = cfg.get("bidirectional_full", False)
    t_glob = 1.0 if force_raw_temp else cfg.get("temp", 1.0)
    t_map = {} if force_raw_temp else (cfg.get("temp_by_type") or {})

    if think_tau is not None:
        # Compute Track 2 probabilities (single-pass + conditional thinking when max_p < think_tau)
        sp_logits = _batched_eval_logits(
            model, tok, items, chat=chat, label_prefix=label_prefix, bidirectional_full=bidir, head=head, batch_size=24
        )
        sp_probs = []
        for it, z in zip(items, sp_logits, strict=True):
            t = t_map.get(it["kind"], t_glob)
            zz = z / t
            p = np.exp(zz - zz.max())
            sp_probs.append(p / p.sum())
        need_idx = [i for i, p in enumerate(sp_probs) if float(p.max()) < think_tau]
        print(f"OpenDecisions Track 2: thinking on {len(need_idx)}/{len(items)} ({100*len(need_idx)/len(items):.1f}%)")
        t_think = temp_think if temp_think is not None else cfg.get("temp_think", 1.0)
        import torch

        probs = list(sp_probs)
        if need_idx:
            tok.padding_side = "left"
            model.eval()
            _, lm_head, _, _ = _get_text_backbone_and_head(model)
            w_out = lm_head.weight
            bs = 64
            for start in range(0, len(need_idx), bs):
                chunk_idx = need_idx[start : start + bs]
                prompts = [format_prompt(tok, items[i], chat=True, thinking=True) for i in chunk_idx]
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
                in_len = enc["input_ids"].shape[1]
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
                post_seqs = []
                for bi, orig_i in enumerate(chunk_idx):
                    out_text = tok.decode(gen[bi, in_len:], skip_special_tokens=False)
                    thought = (
                        out_text.split("</think>", 1)[0].replace("<think>", "").strip()
                        if "</think>" in out_text
                        else out_text.replace("<think>", "").strip()
                    )
                    full_prompt = prompts[bi] + thought + "\n</think>\n\n"
                    ids = tok.encode(full_prompt, add_special_tokens=False)
                    if len(ids) > 1536:
                        ids = ids[-1536:]
                    post_seqs.append((orig_i, ids))
                lens = [len(s[1]) for s in post_seqs]
                tmax = _bucket_len(max(lens))
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                buf = torch.full((len(post_seqs), tmax), pad_id, dtype=torch.long, device="cuda")
                for bi, (_, ids) in enumerate(post_seqs):
                    buf[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                lengths = torch.tensor(lens, dtype=torch.long, device="cuda")
                with torch.no_grad():
                    h = _forward_last_hidden(model, buf, lengths, bidirectional_full=False)
                    if head is not None:
                        h = head(h)
                    for bi, (orig_i, _) in enumerate(post_seqs):
                        labels = get_label_ids(tok, len(items[orig_i]["options"]), chat=True, label_prefix=label_prefix)
                        lab_t = torch.tensor(labels, dtype=torch.long, device="cuda")
                        z = (h[bi].float() @ w_out[lab_t].float().T).cpu().numpy().astype(np.float64) / t_think
                        p = np.exp(z - z.max())
                        probs[orig_i] = p / p.sum()
            tok.padding_side = "right"
        tag = f"od_track2_tau{think_tau}"
        think_pct = round(100.0 * len(need_idx) / len(items), 1)
    else:
        logits = _batched_eval_logits(
            model, tok, items, chat=chat, label_prefix=label_prefix, bidirectional_full=bidir, head=head, batch_size=24
        )
        probs = []
        for it, z in zip(items, logits, strict=True):
            t = t_map.get(it["kind"], t_glob)
            zz = z / t
            p = np.exp(zz - zz.max())
            probs.append(p / p.sum())
        tag = "od_track1"
        think_pct = 0.0

    preds_path = run_dir / f"{tag}_preds.jsonl"
    with open(preds_path, "w", encoding="utf-8") as f:
        for row, it, p in zip(od_rows, items, probs, strict=True):
            by_id = {k: float(x) for k, x in zip(it["option_ids"], p, strict=True)}
            p_dict = {"yes": by_id["true"], "no": by_id["false"]} if row["question"]["type"] == "noul" else by_id
            f.write(json.dumps({"id": row["id"], "probs": p_dict}) + "\n")

    proc = subprocess.run([sys.executable, score_script, str(preds_path), "--data", od_path], capture_output=True, text=True)
    official_out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    local_metrics = score_predictions(items, probs)
    local_metrics["think_pct"] = think_pct
    local_metrics["official_score_output"] = official_out
    with open(run_dir / f"{tag}.json", "w") as f:
        json.dump(local_metrics, f, indent=2)
    vol.commit()
    print(f"=== OFFICIAL OPENDECISIONS [{run_name} / {tag}] (think={think_pct}%) ===")
    print(official_out)
    return local_metrics


@app.function(image=cpu_image, volumes={VOL_PATH: vol}, timeout=300)
def write_vol_file(rel_path: str, content: bytes):
    dest = Path(VOL_PATH) / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    vol.commit()
    return {"path": str(dest), "bytes": len(content)}


@app.function(image=cpu_image, volumes={VOL_PATH: vol}, timeout=120)
def list_runs_remote() -> dict:
    runs_dir = Path(VOL_PATH) / "runs"
    if not runs_dir.exists():
        return {}
    out = {}
    for p in sorted(runs_dir.iterdir()):
        if p.is_dir():
            mpath = p / "dev_metrics.json"
            if mpath.exists():
                m = json.load(open(mpath))
                out[p.name] = {
                    "raw": m.get("raw"),
                    "temp_cv": m.get("temp_cv"),
                    "train_s": m.get("train_s"),
                }
            else:
                out[p.name] = {"files": [f.name for f in p.iterdir()]}
    return out


@app.function(image=cpu_image, volumes={VOL_PATH: vol}, timeout=300)
def read_run_files(run_name: str) -> dict[str, bytes]:
    run_dir = Path(VOL_PATH) / "runs" / run_name
    out = {}
    for p in run_dir.iterdir():
        if p.is_file():
            out[p.name] = p.read_bytes()
    return out


@app.local_entrypoint()
def main(
    action: str = "phase1_gate",
    run_name: str = "p2_10k",
    model: str = "Qwen/Qwen3.5-4B",
    n_train: int = 10000,
    skip_train: int = 0,
    data_seed: int = -1,
    rank: int = 32,
    alpha: int = 64,
    lr: float = 1e-4,
    epochs: int = 1,
    micro_batch: int = 16,
    accum: int = 64,
    max_len: int = 1024,
    seed: int = 0,
    chat: bool = True,
    label_prefix: str = "",
    bidirectional: bool = False,
    rps_weight: float = 0.25,
    use_head: bool = False,
    head_temps: bool = False,
    consistency_weight: float = 0.0,
    extra_data: str = "",
    extra_ratio: float = 0.15,
    think_data: str = "",
    think_ratio: float = 0.25,
    init_from: str = "",
    runs: str = "",
    out_run: str = "",
    local_file: str = "",
    vol_path: str = "",
    limit: int = 2000,
    n_scan: int = 12000,
    max_traces: int = 4000,
    think_tau: float = -1.0,
    temp_think: float = -1.0,
    force_raw_temp: bool = False,
):
    if action == "prepare_data":
        models = ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-4B"]
        res = prepare_data_remote.remote(models)
        print(json.dumps(res, indent=2))
    elif action == "phase1_gate":
        res = phase1_gate_remote.remote(limit=limit)
        print(json.dumps(res, indent=2))
    elif action == "phase2_ablate":
        base = {
            "model": model,
            "n_train": n_train,
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "epochs": epochs,
            "micro_batch": 16,
            "accum": 64,
            "max_len": max_len,
            "seed": seed,
            "chat": True,
            "label_prefix": "",
        }
        cfgs = [
            {**base, "run_name": "p2_10k_causal_rps025", "bidirectional": False, "rps_weight": 0.25},
            {**base, "run_name": "p2_10k_bidir_rps025", "bidirectional": True, "rps_weight": 0.25},
            {**base, "run_name": "p2_10k_bidir_rps000", "bidirectional": True, "rps_weight": 0.0},
        ]
        results = list(train_run_remote.map(cfgs))
        for r in results:
            m = r["dev_metrics"]
            print(
                f"{r['run_name']:24s} | raw Cap={m['raw']['capability']} "
                f"| temp_cv Cap={m['temp_cv']['capability']} (Int={m['temp_cv']['intelligence']} Cal={m['temp_cv']['calibration']}) "
                f"| nRPS={m['temp_cv']['score_nrps']} | flip={m['raw']['flip_rate']}"
            )
    elif action == "phase3_ablate":
        base = {
            "model": model,
            "n_train": n_train,
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "epochs": epochs,
            "micro_batch": 16,
            "accum": 64,
            "max_len": max_len,
            "seed": seed,
            "chat": True,
            "label_prefix": "",
            "bidirectional": bidirectional,
            "rps_weight": rps_weight,
        }
        cfgs = [
            {**base, "run_name": f"p3_{n_train // 1000}k_lora_only", "use_head": False, "consistency_weight": 0.0},
            {**base, "run_name": f"p3_{n_train // 1000}k_lora_head", "use_head": True, "head_temps": False, "consistency_weight": 0.0},
            {**base, "run_name": f"p3_{n_train // 1000}k_lora_cons", "use_head": False, "consistency_weight": 0.1},
        ]
        results = list(train_run_remote.map(cfgs))
        for r in results:
            m = r["dev_metrics"]
            print(
                f"{r['run_name']:24s} | raw Cap={m['raw']['capability']} "
                f"| temp_cv Cap={m['temp_cv']['capability']} (Int={m['temp_cv']['intelligence']} Cal={m['temp_cv']['calibration']}) "
                f"| nRPS={m['temp_cv']['score_nrps']} | flip={m['raw']['flip_rate']}"
            )
    elif action == "train_seeds":
        seed_list = [int(s) for s in runs.split(",") if s.strip()] if runs else [0, 1, 2]
        cfgs = [
            {
                "run_name": f"{run_name}_s{s}",
                "model": model,
                "n_train": n_train,
                "rank": rank,
                "alpha": alpha,
                "lr": lr,
                "epochs": epochs,
                "micro_batch": micro_batch,
                "accum": accum,
                "max_len": max_len,
                "seed": s,
                "chat": chat,
                "label_prefix": label_prefix,
                "bidirectional": bidirectional,
                "rps_weight": rps_weight,
                "use_head": use_head,
                "head_temps": head_temps,
                "consistency_weight": consistency_weight,
                "extra_data": extra_data or None,
                "extra_ratio": extra_ratio,
                "think_data": think_data or None,
                "think_ratio": think_ratio,
                "init_from": init_from or None,
            }
            for s in seed_list
        ]
        results = list(train_run_remote.map(cfgs))
        for r in results:
            m = r["dev_metrics"]
            print(
                f"{r['run_name']:24s} | raw Cap={m['raw']['capability']} "
                f"| temp_cv Cap={m['temp_cv']['capability']} (Int={m['temp_cv']['intelligence']} Cal={m['temp_cv']['calibration']}) "
                f"| nRPS={m['temp_cv']['score_nrps']} | flip={m['raw']['flip_rate']}"
            )
    elif action == "phase4_train":
        # Two disjoint 30k DecisionBank + 6k robustness branches from p3_20k_lora_only (20k seen -> 80k total coverage)
        base = {
            "model": model,
            "init_from": "p3_20k_lora_only",
            "n_train": 30000,
            "data_seed": 0,
            "rank": 32,
            "alpha": 64,
            "lr": 6e-5,
            "epochs": 1,
            "micro_batch": 16,
            "accum": 64,
            "max_len": 1024,
            "chat": True,
            "label_prefix": "",
            "bidirectional": True,
            "rps_weight": 0.25,
            "extra_data": "robustness.jsonl",
            "extra_ratio": 0.16,
        }
        cfgs = [
            {**base, "run_name": "p4_branch_s1", "seed": 1, "skip_train": 20000},
            {**base, "run_name": "p4_branch_s2", "seed": 2, "skip_train": 50000},
        ]
        results = list(train_run_remote.map(cfgs))
        for r in results:
            m = r["dev_metrics"]
            print(
                f"{r['run_name']:20s} | raw Cap={m['raw']['capability']} "
                f"| temp_cv Cap={m['temp_cv']['capability']} (Int={m['temp_cv']['intelligence']} Cal={m['temp_cv']['calibration']}) "
                f"| nRPS={m['temp_cv']['score_nrps']} | flip={m['raw']['flip_rate']}"
            )
    elif action == "train":
        cfg = {
            "run_name": run_name,
            "model": model,
            "n_train": n_train,
            "skip_train": skip_train,
            "data_seed": seed if data_seed < 0 else data_seed,
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "epochs": epochs,
            "micro_batch": micro_batch,
            "accum": accum,
            "max_len": max_len,
            "seed": seed,
            "chat": chat,
            "label_prefix": label_prefix,
            "bidirectional": bidirectional,
            "rps_weight": rps_weight,
            "use_head": use_head,
            "head_temps": head_temps,
            "consistency_weight": consistency_weight,
            "extra_data": extra_data or None,
            "extra_ratio": extra_ratio,
            "think_data": think_data or None,
            "think_ratio": think_ratio,
            "init_from": init_from or None,
        }
        res = train_run_remote.remote(cfg)
        print(json.dumps(res, indent=2))
    elif action == "soup":
        run_list = [r.strip() for r in runs.split(",") if r.strip()]
        res = soup_runs_remote.remote(run_list, out_run)
        print(json.dumps(res, indent=2))
    elif action == "eval_run":
        res = eval_run_remote.remote(run_name)
        print(json.dumps(res, indent=2))
    elif action == "audit_dev":
        res = audit_dev_remote.remote(run_name)
        print(json.dumps(res, indent=2))
    elif action == "upload_file":
        data = Path(local_file).read_bytes()
        res = write_vol_file.remote(vol_path, data)
        print(json.dumps(res, indent=2))
    elif action == "list_runs":
        res = list_runs_remote.remote()
        for k, v in res.items():
            if "raw" in v:
                r = v["raw"]
                print(
                    f"{k:28s} | raw Cap={r['capability']:5.2f} (Int={r['intelligence']:5.2f} Cal={r['calibration']:5.2f}) "
                    f"| nRPS={r['score_nrps']} | hard={r['hard_error_rate']} | flip={r.get('flip_rate')} | t={v.get('train_s')}s"
                )
            else:
                print(f"{k:28s} | {v}")
    elif action == "download_run":
        files = read_run_files.remote(run_name)
        dest = Path("runs") / run_name
        dest.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (dest / name).write_bytes(content)
            print(f"Downloaded {dest / name} ({len(content)} bytes)")
    elif action == "distill_think":
        res = distill_think_remote.remote(run_name, n_scan=n_scan, max_traces=max_traces, seed=seed)
        print(json.dumps(res, indent=2))
    elif action == "eval_dev_think":
        res = eval_dev_think_remote.remote(run_name, limit=limit)
        print(json.dumps(res, indent=2))
    elif action == "eval_od":
        tau = None if think_tau < 0 else think_tau
        tt = None if temp_think < 0 else temp_think
        res = eval_od_remote.remote(run_name, think_tau=tau, temp_think=tt, force_raw_temp=force_raw_temp)
        print(json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown action: {action}")
