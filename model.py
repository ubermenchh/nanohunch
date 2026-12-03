import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

# Default LoRA targets covering both full-attention and Qwen3.5 GatedDeltaNet linear-attention layers
QWEN3_TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
QWEN35_TARGETS = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _unwrap_lm(model):
    """Unwrap Qwen3.5's outer `Model.language_model` wrapper (no-op for plain Qwen3)."""
    return getattr(model, "language_model", model)


def output_head_weight(model) -> mx.array:
    """Return the true vocab output weight matrix for both tied/untied Qwen3 and Qwen3.5 models."""
    lm = _unwrap_lm(model)
    if hasattr(lm, "lm_head") and lm.lm_head is not None:
        return lm.lm_head.weight
    return lm.model.embed_tokens.weight


def label_logits(hidden_last: mx.array, head_weight: mx.array, label_ids: mx.array) -> mx.array:
    return hidden_last.astype(mx.float32) @ head_weight[label_ids].astype(mx.float32).T


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.linear = linear
        out_dims, in_dims = linear.weight.shape
        bound = 1 / in_dims**0.5
        self.lora_a = mx.random.uniform(-bound, bound, (in_dims, rank))
        self.lora_b = mx.zeros((rank, out_dims))
        self.scale = alpha / rank

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(x) + (self.scale * (x @ self.lora_a) @ self.lora_b).astype(x.dtype)


class DecisionHead(nn.Module):
    """Zero-initialized residual decision head built on top of backbone letter rows (no double-norm, no letter bias).

    Note: `Qwen3_5TextModel.__call__` / `Qwen3Model.__call__` already apply final RMSNorm to `h`.
    With `A = 0` at initialization (and `softcap=None` or large `c`), outputs match the backbone exactly.
    """

    def __init__(
        self,
        base_weight: mx.array,
        softcap: float | None = 30.0,
        learn_temps: bool = True,
    ):
        super().__init__()
        # base_weight: (max_options, hidden_size) extracted from output_head_weight(model)[all_label_ids]
        self._base_weight = base_weight.astype(mx.float32)
        self.softcap = softcap
        self.residual = mx.zeros_like(self._base_weight)
        self.learn_temps = learn_temps
        if learn_temps:
            # Per-type log-temperatures: [choice, noul, score] initialized to log(1.0) = 0.0
            self.log_temps = mx.zeros((3,), dtype=mx.float32)

    @property
    def type_temps(self) -> dict[str, float]:
        if not self.learn_temps:
            return {"choice": 1.0, "noul": 1.0, "score": 1.0}
        ts = mx.exp(self.log_temps).tolist()
        return {"choice": float(ts[0]), "noul": float(ts[1]), "score": float(ts[2])}

    def __call__(self, h: mx.array, n_options: int, kind: str = "choice") -> mx.array:
        # h: (..., hidden_size) already RMS-normalized by backbone
        hf = h.astype(mx.float32)
        w0 = mx.stop_gradient(self._base_weight[:n_options])
        base_z = hf @ w0.T
        if self.softcap is not None:
            base_z = self.softcap * mx.tanh(base_z / self.softcap)
        z = base_z + hf @ self.residual[:n_options].T
        if self.learn_temps:
            idx = {"choice": 0, "noul": 1, "score": 2}.get(kind, 0)
            z = z / mx.exp(self.log_temps[idx])
        return z


def load_model(path: str):
    return load(path)  # (model, tokenizer)


def add_lora(
    model,
    rank: int,
    alpha: float,
    num_layers: int,
    targets: tuple[str, ...] = ("self_attn.q_proj", "self_attn.v_proj"),
):
    """Freeze base weights and inject LoRALinear on matching paths across the last `num_layers` layers.

    Silently skips paths absent on a given layer so hybrid Qwen3.5 models can pass both
    `linear_attn.*` and `self_attn.*` targets in one tuple.
    """
    model.freeze()
    for layer in model.layers[-num_layers:]:
        for path in targets:
            if "." in path:
                block, name = path.split(".", 1)
                parents = (getattr(layer, block, None),)
            else:
                parents = tuple(getattr(layer, b, None) for b in ("self_attn", "linear_attn", "mlp"))
                name = path
            for parent in parents:
                if parent is None or not hasattr(parent, name):
                    continue
                orig = getattr(parent, name)
                if isinstance(orig, LoRALinear):
                    continue
                setattr(parent, name, LoRALinear(orig, rank, alpha))


def _forward_hidden(
    model,
    ids: mx.array,
    pad_mask: mx.array | None = None,
    bidirectional_full: bool = False,
    checkpoint: bool = False,
) -> mx.array:
    """Run backbone forward returning final RMS-normed hidden states (B, S, D).

    Supports:
    - standard causal forward (fast path via `model.model(ids)`)
    - optional bidirectional full-attention (`bidirectional_full=True`, matching Jeff-1.1)
      with explicit padding mask (`pad_mask`: bool `(B, S)` where True = valid token)
    - optional gradient checkpointing (`mx.checkpoint`) per layer for low-memory training
    """
    if not bidirectional_full and not checkpoint and pad_mask is None:
        return model.model(ids)

    inner = _unwrap_lm(model).model
    h = inner.embed_tokens(ids)
    B, S = ids.shape

    # Build attention mask for full-attention layers and optional SSM mask for linear layers
    if bidirectional_full:
        if pad_mask is not None:
            # (B, 1, 1, S): allow attending to all non-pad keys (additive mask in h.dtype)
            valid = pad_mask[:, None, None, :]
            fa_mask = mx.where(valid, mx.zeros((), dtype=h.dtype), mx.array(-1e9, dtype=h.dtype))
        else:
            fa_mask = None
    else:
        if S > 1:
            idx = mx.arange(S)
            causal = idx[:, None] >= idx[None, :]  # (S, S)
            if pad_mask is not None:
                valid = pad_mask[:, None, None, :] & causal[None, None, :, :]
                fa_mask = mx.where(valid, mx.zeros((), dtype=h.dtype), mx.array(-1e9, dtype=h.dtype))
            else:
                fa_mask = "causal"
        else:
            fa_mask = None

    ssm_mask = pad_mask if pad_mask is not None else None
    layers = getattr(inner, "pipeline_layers", inner.layers)

    def _run_layer(layer, x, mask):
        return layer(x, mask=mask, cache=None)

    for layer in layers:
        is_linear = bool(getattr(layer, "is_linear", False))
        mask = ssm_mask if is_linear else fa_mask
        if checkpoint:
            h = mx.checkpoint(lambda x, m=mask, ly=layer: _run_layer(ly, x, m))(h)
        else:
            h = _run_layer(layer, h, mask)

    return inner.norm(h)


def batch_answer_hidden(
    model,
    padded_ids: mx.array,
    last_idx: mx.array,
    pad_mask: mx.array | None = None,
    bidirectional_full: bool = False,
    checkpoint: bool = False,
) -> mx.array:
    """Batched readout returning hidden states (B, D) at each sequence's final valid token."""
    h = _forward_hidden(
        model,
        padded_ids,
        pad_mask=pad_mask,
        bidirectional_full=bidirectional_full,
        checkpoint=checkpoint,
    )
    b_idx = mx.arange(padded_ids.shape[0])
    return h[b_idx, last_idx]


def answer_logits(
    model,
    ids: list[int],
    label_ids: list[int],
    bidirectional_full: bool = False,
    head: DecisionHead | None = None,
    kind: str = "choice",
) -> mx.array:
    h = _forward_hidden(model, mx.array(ids)[None], bidirectional_full=bidirectional_full)[0, -1]
    if head is not None:
        return head(h, len(label_ids), kind=kind)
    return label_logits(h[None], output_head_weight(model), mx.array(label_ids))[0]
