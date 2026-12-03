# Score a model on OpenDecisions (huggingface.co/datasets/jgeuter/OpenDecisions), a held-out set of 2,352
# decision questions. Never train or fit a temperature on it.
#   uv run python od.py --model Qwen/Qwen3.5-4B --chat
#   uv run python od.py --adapter adapter_v2.npz
#   uv run python od.py --adapter adapter_v2.npz --think-tau 0.7 --think-max-tokens 192
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download

from data import from_jev
from model import DecisionHead, add_lora, load_model, output_head_weight
from serve import infer_item_probs


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


ADAPTER = arg("--adapter", None)
CFG = dict(
    rank=8,
    alpha=160,
    layers=8,
    targets=["self_attn.q_proj", "self_attn.v_proj"],
    temp=1.0,
    chat=False,
    label_prefix=None,
    bidirectional_full=False,
)
if ADAPTER and Path(ADAPTER).with_suffix(".json").exists():
    CFG = json.load(open(Path(ADAPTER).with_suffix(".json")))

TEMP = float(arg("--temp", 0)) or None
LIMIT = int(arg("--limit", 0)) or None
MODEL = arg("--model", CFG.get("model", "Qwen/Qwen3-4B-Base"))
CHAT = True if "--chat" in sys.argv else CFG.get("chat", False)
LABEL_PREFIX = arg("--label-prefix", CFG.get("label_prefix"))
BIDIR = True if "--bidirectional" in sys.argv else CFG.get("bidirectional_full", False)
THINK_TAU = float(arg("--think-tau", 0)) or CFG.get("think_tau")
THINK_MAX = int(arg("--think-max-tokens", CFG.get("think_max_tokens", 192)))
TEMP_THINK = float(arg("--temp-think", CFG.get("temp_think", 1.0)))

SUFFIX = f"_think{THINK_TAU}" if THINK_TAU else ""
OUT = Path("runs") / f"od_{Path(ADAPTER).stem if ADAPTER else MODEL.split('/')[-1]}{SUFFIX}.jsonl"


def get(name):
    return hf_hub_download("jgeuter/OpenDecisions", name, repo_type="dataset", revision="main")


def to_probs(row, ids, p):
    by_id = {k: float(x) for k, x in zip(ids, p, strict=True)}
    return {"yes": by_id["true"], "no": by_id["false"]} if row["question"]["type"] == "noul" else by_id


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(get("opendecisions.jsonl"), encoding="utf-8")][:LIMIT]
    model, tok = load_model(MODEL)
    head = None
    if ADAPTER:
        add_lora(model, CFG["rank"], CFG["alpha"], CFG["layers"], tuple(CFG["targets"]))
        raw = dict(mx.load(ADAPTER))
        lora_w = {k: v for k, v in raw.items() if not k.startswith("head.")}
        model.load_weights(list(lora_w.items()), strict=False)
        head_w = {k[len("head.") :]: v for k, v in raw.items() if k.startswith("head.")}
        if head_w:
            pref = ("" if CHAT else " ") if LABEL_PREFIX is None else LABEL_PREFIX
            all_ids = [tok.encode(f"{pref}{c}", add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
            head = DecisionHead(
                output_head_weight(model)[mx.array(all_ids)],
                softcap=CFG.get("head_softcap", 30.0),
                learn_temps="log_temps" in head_w,
            )
            head.load_weights(list(head_w.items()), strict=False)
    model.eval()
    if head is not None:
        head.eval()

    OUT.parent.mkdir(exist_ok=True)
    hits = {"choice": [], "noul": [], "score": []}
    n_thought = 0
    with open(OUT, "w") as f:
        for i, row in enumerate(rows):
            item = from_jev(row["state"], row["question"], row["expected"])
            ids = [o.split(":")[0] for o in item.options]
            p, n_out, _ = infer_item_probs(
                model,
                tok,
                item,
                chat=CHAT,
                label_prefix=LABEL_PREFIX,
                temp=TEMP or CFG.get("temp", 1.0),
                temp_by_type=None if TEMP else CFG.get("temp_by_type"),
                bidirectional_full=BIDIR,
                head=head,
                think_tau=THINK_TAU,
                think_max_tokens=THINK_MAX,
                temp_think=TEMP_THINK,
            )
            if n_out > 0:
                n_thought += 1
            f.write(json.dumps({"id": row["id"], "probs": to_probs(row, ids, p)}) + "\n")
            if i % 200 == 0:
                print(f"{i}/{len(rows)}", flush=True)
            hits[row["question"]["type"]].append(int(np.argmax(p)) == item.gold)

    print(f"wrote {OUT} (thinking triggered: {n_thought}/{len(rows)} = {100 * n_thought / max(len(rows), 1):.1f}%)")
    for t, h in ((t, h) for t, h in hits.items() if h):
        print(f"  {t:7s} accuracy {100 * np.mean(h):5.1f}%  ({len(h)} questions)")
