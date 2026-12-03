"""Bidirectional converter between nanohunch MLX (.npz) adapters and HuggingFace PEFT directories.

Handles both Qwen3 (`model.layers.*`) and Qwen3.5 (`language_model.model.layers.*` <-> `model.language_model.layers.*`)
as well as optional DecisionHead weights (`head.safetensors`).

Usage:
    uv run python to_peft.py adapter_X.npz out_peft_dir
    uv run python to_peft.py --from-peft in_peft_dir out_adapter.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx


def _mlx_key_to_peft(key: str) -> str:
    # Qwen3.5 MLX stores language_model.model.layers.*; HF Qwen3_5ForConditionalGeneration uses model.language_model.layers.*
    name, part = key.rsplit(".", 1)
    if name.startswith("language_model.model."):
        name = "model.language_model." + name[len("language_model.model.") :]
    return f"base_model.model.{name}.lora_{part[-1].upper()}.weight"


def _peft_key_to_mlx(key: str) -> str:
    # Reverse of _mlx_key_to_peft
    k = key
    if k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]
    if k.endswith(".lora_A.weight"):
        base, suffix = k[: -len(".lora_A.weight")], "lora_a"
    elif k.endswith(".lora_B.weight"):
        base, suffix = k[: -len(".lora_B.weight")], "lora_b"
    else:
        return key
    if base.startswith("model.language_model."):
        base = "language_model.model." + base[len("model.language_model.") :]
    return f"{base}.{suffix}"


def export_to_peft(adapter: Path, out: Path) -> int:
    cfg = json.load(open(adapter.with_suffix(".json")))
    out.mkdir(parents=True, exist_ok=True)
    weights = {}
    head_weights = {}
    for key, w in mx.load(str(adapter)).items():
        if key.startswith("h.") or key.startswith("head."):
            head_weights[key.split(".", 1)[1]] = mx.contiguous(w)
            continue
        clean_key = key[2:] if key.startswith("m.") else key
        weights[_mlx_key_to_peft(clean_key)] = mx.contiguous(w.T)

    mx.save_safetensors(str(out / "adapter_model.safetensors"), weights, metadata={"format": "pt"})
    if head_weights:
        mx.save_safetensors(str(out / "head.safetensors"), head_weights, metadata={"format": "pt"})
    with open(out / "adapter_config.json", "w") as f:
        json.dump(
            dict(
                peft_type="LORA",
                task_type="CAUSAL_LM",
                base_model_name_or_path=cfg["model"],
                r=cfg["rank"],
                lora_alpha=cfg["alpha"],
                lora_dropout=0.0,
                bias="none",
                target_modules=sorted({t.split(".")[-1] for t in cfg["targets"]}),
                inference_mode=True,
            ),
            f,
            indent=2,
        )
    with open(out / "nanohunch_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    return len(weights)


_SHORT_TO_FULL_TARGET = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "in_proj_qkv": "linear_attn.in_proj_qkv",
    "in_proj_z": "linear_attn.in_proj_z",
    "out_proj": "linear_attn.out_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}


def import_from_peft(peft_dir: Path, out_adapter: Path) -> int:
    """Convert an HF PEFT directory (from PyTorch/CUDA training) into an MLX `.npz` + `.json` adapter."""
    safetensors_path = peft_dir / "adapter_model.safetensors"
    raw = mx.load(str(safetensors_path))
    mlx_weights = {}
    for k, w in raw.items():
        if ".lora_A." in k or ".lora_B." in k:
            mlx_weights[_peft_key_to_mlx(k)] = mx.contiguous(w.T)

    head_path = peft_dir / "head.safetensors"
    if head_path.exists():
        for k, w in mx.load(str(head_path)).items():
            mlx_weights[f"head.{k}"] = mx.contiguous(w)

    out_adapter.parent.mkdir(parents=True, exist_ok=True)
    mx.savez(str(out_adapter), **mlx_weights)

    nh_cfg_path = peft_dir / "nanohunch_config.json"
    if nh_cfg_path.exists():
        cfg = json.load(open(nh_cfg_path))
    else:
        pcfg = json.load(open(peft_dir / "adapter_config.json"))
        cfg = dict(
            model=pcfg["base_model_name_or_path"],
            rank=pcfg["r"],
            alpha=pcfg["lora_alpha"],
            layers=32,
            targets=pcfg.get("target_modules", []),
            temp=1.0,
            chat=True,
            label_prefix="",
        )
    cfg["targets"] = [_SHORT_TO_FULL_TARGET.get(t, t) for t in cfg.get("targets", [])]
    with open(out_adapter.with_suffix(".json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return len(mlx_weights)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from-peft", action="store_true")
    p.add_argument("src")
    p.add_argument("dst")
    a = p.parse_args()
    if a.from_peft:
        n = import_from_peft(Path(a.src), Path(a.dst))
        print(f"imported {n} MLX tensors to {a.dst}")
    else:
        n = export_to_peft(Path(a.src), Path(a.dst))
        print(f"wrote {n} PEFT tensors to {a.dst}")


if __name__ == "__main__":
    main()
