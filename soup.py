"""Weight-space model souping: average multiple LoRA (+ optional DecisionHead) adapters at zero inference cost.

Usage:
    uv run python soup.py out_soup.npz adapter_s0.npz adapter_s1.npz adapter_s2.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx


def soup_adapters(paths: list[Path], out_path: Path, weights: list[float] | None = None) -> dict:
    assert paths, "provide at least one adapter path"
    if weights is None:
        weights = [1.0 / len(paths)] * len(paths)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    loaded = [dict(mx.load(str(p))) for p in paths]
    keys = list(loaded[0].keys())
    for d, p in zip(loaded[1:], paths[1:], strict=True):
        if set(d.keys()) != set(keys):
            raise ValueError(f"Key mismatch in {p}: {len(d)} vs {len(keys)}")

    avg = {}
    for k in keys:
        acc = None
        for d, w in zip(loaded, weights, strict=True):
            term = d[k].astype(mx.float32) * w
            acc = term if acc is None else (acc + term)
        avg[k] = acc.astype(loaded[0][k].dtype)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.savez(str(out_path), **avg)

    # Merge JSON metadata if available (averaging temperatures)
    cfgs = [json.load(open(p.with_suffix(".json"))) for p in paths if p.with_suffix(".json").exists()]
    meta: dict = {}
    if cfgs:
        meta = dict(cfgs[0])
        meta["souped_from"] = [str(p) for p in paths]
        meta["soup_weights"] = weights
        if all("temp" in c for c in cfgs):
            meta["temp"] = float(sum(c["temp"] * w for c, w in zip(cfgs, weights, strict=True)))
        if all("temp_by_type" in c for c in cfgs):
            meta["temp_by_type"] = {
                k: float(sum(c["temp_by_type"][k] * w for c, w in zip(cfgs, weights, strict=True)))
                for k in cfgs[0]["temp_by_type"]
            }
        with open(out_path.with_suffix(".json"), "w") as f:
            json.dump(meta, f, indent=2)
    return meta


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: uv run python soup.py out.npz adapter1.npz adapter2.npz ...")
    out = Path(sys.argv[1])
    inputs = [Path(x) for x in sys.argv[2:]]
    soup_adapters(inputs, out)
    print(f"Souped {len(inputs)} adapters -> {out}")


if __name__ == "__main__":
    main()
