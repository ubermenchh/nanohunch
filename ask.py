# Ask a nanohunch adapter (local or Hugging Face) a typed question: a state and a question in, calibrated probs out.
#   uv run python ask.py [--adapter adapter.npz] [--think-tau 0.7]
import json
import sys
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download

from data import from_jev
from model import DecisionHead, add_lora, load_model, output_head_weight
from serve import infer_item_probs

REPO = "ubermenchh/nanohunch-decider-4b"


def _load_default(adapter_path: str | None = None):
    if adapter_path and Path(adapter_path).exists():
        cfg = json.load(open(Path(adapter_path).with_suffix(".json")))
        w_path = adapter_path
    else:
        cfg = json.load(open(hf_hub_download(REPO, "config.json")))
        w_path = hf_hub_download(REPO, "adapter.npz")
    model, tok = load_model(cfg["model"])
    add_lora(model, cfg["rank"], cfg["alpha"], cfg["layers"], tuple(cfg["targets"]))
    raw = dict(mx.load(w_path))
    model.load_weights([(k, v) for k, v in raw.items() if not k.startswith("head.")], strict=False)
    head = None
    head_w = {k[len("head.") :]: v for k, v in raw.items() if k.startswith("head.")}
    if head_w:
        pref = ("" if cfg.get("chat", False) else " ") if cfg.get("label_prefix") is None else cfg["label_prefix"]
        all_ids = [tok.encode(f"{pref}{c}", add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        head = DecisionHead(output_head_weight(model)[mx.array(all_ids)], softcap=cfg.get("head_softcap", 30.0))
        head.load_weights(list(head_w.items()), strict=False)
    model.eval()
    return model, tok, cfg, head


_CACHE: dict = {}


def ask(state, q: dict, adapter: str | None = None, think_tau: float | None = None) -> dict:
    key = adapter or REPO
    if key not in _CACHE:
        _CACHE[key] = _load_default(adapter)
    model, tok, cfg, head = _CACHE[key]
    first = {"choice": next(iter(q.get("criteria") or {}), None), "noul": "yes", "score": 0}[q["type"]]
    item = from_jev(state, q, first)
    p, _, _ = infer_item_probs(
        model,
        tok,
        item,
        chat=cfg.get("chat", False),
        label_prefix=cfg.get("label_prefix"),
        temp=cfg.get("temp", 1.0),
        temp_by_type=cfg.get("temp_by_type"),
        bidirectional_full=cfg.get("bidirectional_full", False),
        head=head,
        think_tau=think_tau if think_tau is not None else cfg.get("think_tau"),
    )
    return {o.split(":")[0]: round(float(x), 3) for o, x in zip(item.options, p, strict=True)}


if __name__ == "__main__":
    adp = sys.argv[sys.argv.index("--adapter") + 1] if "--adapter" in sys.argv else None
    tau = float(sys.argv[sys.argv.index("--think-tau") + 1]) if "--think-tau" in sys.argv else None
    print(
        ask(
            "Here are three expense lines from my trip. Turn them into a JSON list with fields date, amount, category.",
            {
                "type": "choice",
                "instructions": "Which model should handle this request?",
                "criteria": {
                    "chitchat": "casual conversation",
                    "extraction_json": "pull structured fields out of text",
                    "data_analysis": "compute statistics over data",
                },
            },
            adapter=adp,
            think_tau=tau,
        )
    )
    print(
        ask(
            "Customer: my parcel arrived broken and I want my money back today.",
            {"type": "noul", "instructions": "Should this ticket be escalated to a human agent?"},
            adapter=adp,
            think_tau=tau,
        )
    )
    print(
        ask(
            "Review: the battery lasts a day, but the screen scratches easily and support never answered.",
            {
                "type": "score",
                "instructions": "How satisfied is the reviewer?",
                "criteria": ["very unhappy", "unhappy", "neutral", "happy", "very happy"],
            },
            adapter=adp,
            think_tau=tau,
        )
    )
