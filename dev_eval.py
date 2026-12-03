"""Leak-free stratified local dev benchmark mirroring OpenDecisions/score.py metrics.

Never touches jgeuter/OpenDecisions. Draws held-out groups from jgeuter/DecisionBank
(group_bucket(group_id, 50) == 0) plus held-out Mapika/decider and rules items so every
architecture, loss, data-mix, and thinking-threshold decision is validated locally.

Usage:
    uv run python dev_eval.py --build                           # build/cache data_cache/dev_eval_2k.jsonl
    uv run python dev_eval.py --model Qwen/Qwen3.5-4B --chat    # evaluate zero-shot or adapter
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from data import Item, encode, load_decider, load_decisionbank, shuffled
from eval import default_perms, pool
from model import DecisionHead, add_lora, answer_logits, load_model

TIER_WEIGHTS = {"easy": 0.1, "standard": 0.2, "judge": 0.3, "hard": 0.4}
TYPES = ("choice", "noul", "score")
DEV_CACHE = Path("data_cache/dev_eval_2k.jsonl")


def od_ece(pairs: list[tuple[float, float]], bins: int = 10) -> float | None:
    """Exact OpenDecisions/score.py 10-bin equal-width ECE."""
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


def nrps(probs: list[float] | np.ndarray, gold: int) -> float:
    """Normalized ranked probability score (0 = perfect)."""
    k = len(probs)
    if k <= 1:
        return 0.0
    cum, total = 0.0, 0.0
    for level in range(k - 1):
        cum += float(probs[level])
        total += (cum - (1.0 if gold <= level else 0.0)) ** 2
    return total / (k - 1)


def score_predictions(items: list[Item], probs_list: list[np.ndarray], flip_flags: list[bool] | None = None) -> dict:
    """Compute exact OpenDecisions-equivalent Intelligence, Calibration, Capability, and slice metrics."""
    by_type_tier: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_type_all: dict[str, list[dict]] = defaultdict(list)
    by_family: dict[str, list[bool]] = defaultdict(list)

    for item, p in zip(items, probs_list, strict=True):
        p = np.asarray(p, dtype=np.float64)
        p = p / max(p.sum(), 1e-12)
        qtype = item.kind if item.kind in TYPES else "choice"
        tier = item.tier if item.tier in TIER_WEIGHTS else ("hard" if item.p < 0.8 else "standard")
        k = len(item.options)
        pred = int(np.argmax(p))
        hit = pred == item.gold
        rec: dict = {"hit": hit, "k": k, "conf": float(p[pred]), "tier": tier}
        if qtype == "choice":
            rec["chance"] = 1.0 / k
        elif qtype == "noul":
            rec["p_yes"] = float(p[0])
            rec["y"] = 1.0 if item.gold == 0 else 0.0
            rec["hit"] = (rec["p_yes"] >= 0.5) == (item.gold == 0)
        elif qtype == "score":
            exp_lvl = float(np.dot(np.arange(k), p))
            mid_lvl = (k - 1) / 2.0
            rec["nmae"] = abs(exp_lvl - item.gold) / max(k - 1, 1)
            rec["mid_nmae"] = abs(mid_lvl - item.gold) / max(k - 1, 1)
            rec["nrps"] = nrps(p, item.gold)
        by_type_tier[(qtype, tier)].append(rec)
        by_type_all[qtype].append(rec)
        if item.family:
            by_family[item.family].append(bool(rec["hit"]))

    # Intelligence per type (tier-weighted, chance-corrected, clipped at 0)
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

    # Calibration per type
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
    distractor_rate = float(1.0 - np.mean([r["hit"] for r in hard_all])) if hard_all else 0.0
    mean_score_nrps = float(np.mean([r["nrps"] for r in by_type_all["score"]])) if by_type_all["score"] else None

    out = {
        "n": len(items),
        "capability": round(capability, 2),
        "intelligence": round(intelligence, 2),
        "calibration": round(calibration, 2),
        "intel_by_type": {k: round(v, 2) for k, v in intel_by_type.items()},
        "cal_by_type": {k: round(v, 2) for k, v in cal_by_type.items()},
        "score_nrps": round(mean_score_nrps, 4) if mean_score_nrps is not None else None,
        "hard_error_rate": round(distractor_rate, 4),
        "acc_by_type": {
            t: round(float(np.mean([r["hit"] for r in by_type_all[t]])), 4)
            for t in TYPES
            if by_type_all[t]
        },
    }
    if flip_flags is not None:
        out["flip_rate"] = round(float(np.mean(flip_flags)), 4)
    return out


def build_dev_set(out_path: Path = DEV_CACHE, target_n: int = 2000, seed: int = 42) -> list[Item]:
    """Construct a fixed, stratified, leak-free local validation set from held-out DecisionBank + decider tail."""
    db_val = load_decisionbank(
        config="DecisionBank-260k",
        n=None,
        seed=seed,
        holdout_mod=50,
        keep_holdout=True,
    )
    # Stratify across choice / noul / score so all 3 types are well represented
    buckets: dict[str, list[Item]] = defaultdict(list)
    for it in db_val:
        buckets[it.kind].append(it)

    selected: list[Item] = []
    quotas = {"choice": int(target_n * 0.45), "noul": int(target_n * 0.35), "score": int(target_n * 0.20)}
    for k, q in quotas.items():
        selected.extend(buckets[k][:q])
    # Top up with any remaining held-out items (or decider tail if needed)
    if len(selected) < target_n:
        rem = [it for k in buckets for it in buckets[k][quotas.get(k, 0) :]]
        selected.extend(rem[: target_n - len(selected)])
    if len(selected) < target_n:
        tail = load_decider("custom_questions.jsonl", target_n - len(selected), seed=seed, skip=4500)
        selected.extend(tail)

    selected = selected[:target_n]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it in selected:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    by_kind = defaultdict(int)
    by_tier = defaultdict(int)
    for it in selected:
        by_kind[it.kind] += 1
        by_tier[it.tier or "none"] += 1
    print(f"Wrote {len(selected)} dev items to {out_path} | kinds={dict(by_kind)} tiers={dict(by_tier)}")
    return selected


def load_dev_set(path: Path = DEV_CACHE, limit: int | None = None) -> list[Item]:
    if not path.exists():
        build_dev_set(path)
    items: list[Item] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            d["options"] = tuple(d["options"])
            if d.get("target_probs") is not None:
                d["target_probs"] = tuple(d["target_probs"])
            items.append(Item(**d))
            if limit is not None and len(items) >= limit:
                break
    return items


def evaluate_model_on_dev(
    model,
    tok,
    items: list[Item],
    *,
    chat: bool = False,
    label_prefix: str | None = None,
    temp: float = 1.0,
    temp_by_type: dict[str, float] | None = None,
    bidirectional_full: bool = False,
    head: DecisionHead | None = None,
    check_flip: bool = False,
    max_len: int = 2048,
) -> dict:
    model.eval()
    if head is not None:
        head.eval()
    probs_list: list[np.ndarray] = []
    flips: list[bool] | None = [] if check_flip else None

    for i, item in enumerate(items):
        ids, labels = encode(tok, item, chat=chat, label_prefix=label_prefix)
        if len(ids) > max_len:
            ids = ids[-max_len:]
        t = (temp_by_type or {}).get(item.kind, temp)
        z = np.array(
            answer_logits(model, ids, labels, bidirectional_full=bidirectional_full, head=head, kind=item.kind),
            dtype=np.float64,
        )
        z = z / t
        p = np.exp(z - z.max())
        p = p / p.sum()
        probs_list.append(p)

        if check_flip and item.kind in ("choice", "noul") and len(item.options) >= 2:
            perms = default_perms(len(item.options))[:2]
            zs = [z]
            for perm in perms[1:]:
                s_item = shuffled(item, perm)
                s_ids, s_labels = encode(tok, s_item, chat=chat, label_prefix=label_prefix)
                if len(s_ids) > max_len:
                    s_ids = s_ids[-max_len:]
                sz = np.array(
                    answer_logits(model, s_ids, s_labels, bidirectional_full=bidirectional_full, head=head, kind=item.kind),
                    dtype=np.float64,
                )
                zs.append(sz)
            preds = {int(pool([pm], [zi], t).argmax()) for pm, zi in zip(perms, zs, strict=True)}
            flips.append(len(preds) > 1)
        elif check_flip:
            flips.append(False)

        if (i + 1) % 250 == 0:
            print(f"dev_eval: {i + 1}/{len(items)}", flush=True)

    return score_predictions(items, probs_list, flip_flags=flips)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--label-prefix", default=None)
    p.add_argument("--bidirectional", action="store_true")
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--check-flip", action="store_true")
    a = p.parse_args()

    if a.build:
        build_dev_set()
        return

    cfg = {}
    if a.adapter and Path(a.adapter).with_suffix(".json").exists():
        cfg = json.load(open(Path(a.adapter).with_suffix(".json")))

    model_name = cfg.get("model", a.model)
    chat = cfg.get("chat", a.chat)
    label_prefix = cfg.get("label_prefix", a.label_prefix)
    bidir = cfg.get("bidirectional_full", a.bidirectional)
    temp = cfg.get("temp", a.temp)
    temp_by_type = cfg.get("temp_by_type")

    model, tok = load_model(model_name)
    if a.adapter:
        add_lora(model, cfg["rank"], cfg["alpha"], cfg["layers"], tuple(cfg["targets"]))
        model.load_weights(list(mx.load(a.adapter).items()), strict=False)

    items = load_dev_set(limit=a.limit)
    res = evaluate_model_on_dev(
        model,
        tok,
        items,
        chat=chat,
        label_prefix=label_prefix,
        temp=temp,
        temp_by_type=temp_by_type,
        bidirectional_full=bidir,
        check_flip=a.check_flip,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
