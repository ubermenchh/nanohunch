import math
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from data import Item, encode, shuffled
from model import DecisionHead, answer_logits, batch_answer_hidden, label_logits, output_head_weight


def build_target_distribution(
    n: int,
    gold: int,
    p: float = 1.0,
    kind: str = "choice",
    target_probs: tuple[float, ...] | None = None,
    sigma: float = 1.0,
) -> mx.array:
    """Build target probability vector over `n` options.

    - If `target_probs` is provided, uses it directly (normalized).
    - If `kind == "score"`, decays `(1 - p)` by ordinal distance `exp(-|i - gold| / sigma)`.
    - Otherwise puts `p` on `gold` and spreads `(1 - p) / (n - 1)` uniformly across other options.
    """
    if target_probs is not None:
        arr = mx.array(target_probs, dtype=mx.float32)
        return arr / mx.maximum(arr.sum(), 1e-12)
    if n <= 1:
        return mx.ones((1,), dtype=mx.float32)
    if kind == "score" and p < 1.0:
        weights = [0.0 if i == gold else math.exp(-abs(i - gold) / sigma) for i in range(n)]
        w_sum = sum(weights)
        probs = [p if i == gold else (1.0 - p) * (weights[i] / w_sum) for i in range(n)]
        return mx.array(probs, dtype=mx.float32)
    target = mx.full((n,), (1.0 - p) / (n - 1), dtype=mx.float32)
    return mx.where(mx.arange(n) == gold, p, target)


def rps_loss(probs: mx.array, target: mx.array) -> mx.array:
    """Normalized Ranked Probability Score loss for ordinal `score` items."""
    k = probs.shape[-1]
    if k <= 1:
        return mx.array(0.0, dtype=mx.float32)
    cdf_p = mx.cumsum(probs, axis=-1)[..., :-1]
    cdf_t = mx.cumsum(target, axis=-1)[..., :-1]
    return mx.mean((cdf_p - cdf_t) ** 2)


def _item_loss_from_logits(
    logits: mx.array,
    gold: int,
    p: float = 1.0,
    kind: str = "choice",
    target_probs: tuple[float, ...] | None = None,
    rps_weight: float = 0.0,
) -> mx.array:
    n = logits.shape[-1]
    target = build_target_distribution(n, gold, p=p, kind=kind, target_probs=target_probs)
    ce = -(target * nn.log_softmax(logits)).sum()
    if kind == "score" and rps_weight > 0.0:
        ce = ce + rps_weight * rps_loss(mx.softmax(logits), target)
    return ce


def loss_fn(
    model,
    ids: list[int],
    label_ids: list[int],
    gold: int,
    p: float = 1.0,
    kind: str = "choice",
    target_probs: tuple[float, ...] | None = None,
    rps_weight: float = 0.0,
    bidirectional_full: bool = False,
    head: DecisionHead | None = None,
) -> mx.array:
    logits = answer_logits(model, ids, label_ids, bidirectional_full=bidirectional_full, head=head, kind=kind)
    return _item_loss_from_logits(logits, gold, p=p, kind=kind, target_probs=target_probs, rps_weight=rps_weight)


def _sample_perm(item: Item, rng: random.Random, shuffle: bool) -> tuple[int, ...]:
    n = len(item.options)
    if not shuffle:
        return tuple(range(n))
    if item.kind == "score":
        # Preserve ordinal order: 50/50 ascending vs descending (never arbitrary random permutation)
        return tuple(range(n)) if rng.random() < 0.5 else tuple(reversed(range(n)))
    return tuple(rng.sample(range(n), n))


def _pad_batch(id_seqs: list[list[int]], pad_id: int = 0) -> tuple[mx.array, mx.array, mx.array]:
    max_len = max(len(s) for s in id_seqs)
    padded = [s + [pad_id] * (max_len - len(s)) for s in id_seqs]
    last_idx = [len(s) - 1 for s in id_seqs]
    mask = [[i < len(s) for i in range(max_len)] for s in id_seqs]
    return (
        mx.array(padded, dtype=mx.int32),
        mx.array(last_idx, dtype=mx.int32),
        mx.array(mask, dtype=mx.bool_),
    )


def _symmetric_kl(logits_a: mx.array, logits_b: mx.array) -> mx.array:
    log_pa = nn.log_softmax(logits_a)
    log_pb = nn.log_softmax(logits_b)
    pa = mx.exp(log_pa)
    pb = mx.exp(log_pb)
    return 0.5 * ((pa * (log_pa - log_pb)).sum() + (pb * (log_pb - log_pa)).sum())


def train(
    model,
    tok,
    items: list[Item],
    lr: float,
    accum: int = 8,
    seed: int = 0,
    shuffle: bool = True,
    on_step=None,
    *,
    micro_batch: int = 1,
    chat: bool = False,
    label_prefix: str | None = None,
    rps_weight: float = 0.0,
    consistency_weight: float = 0.0,
    bidirectional_full: bool = False,
    max_len: int | None = None,
    grad_clip: float | None = 1.0,
    checkpoint: bool = False,
    head: DecisionHead | None = None,
) -> list[float]:
    """Train LoRA (and optional DecisionHead) with length-bucketed micro-batching and gradient accumulation."""
    model.train()
    if head is not None:
        head.train()
    opt = optim.AdamW(learning_rate=lr)
    rng = random.Random(seed)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    # Prepare encoded examples (preserving order when micro_batch == 1 for deterministic test behavior)
    prepared: list[tuple[list[int], list[int], Item, list[int] | None, list[int] | None]] = []
    for item in items:
        perm = _sample_perm(item, rng, shuffle=shuffle)
        shown = shuffled(item, perm)
        ids, label_ids = encode(tok, shown, chat=chat, label_prefix=label_prefix)
        if max_len is not None and len(ids) > max_len:
            ids = ids[-max_len:]
        rev_ids, rev_labels = None, None
        if consistency_weight > 0.0 and shown.kind in ("choice", "noul") and len(shown.options) >= 2:
            rev = shuffled(shown, tuple(reversed(range(len(shown.options)))))
            rev_ids, rev_labels = encode(tok, rev, chat=chat, label_prefix=label_prefix)
            if max_len is not None and len(rev_ids) > max_len:
                rev_ids = rev_ids[-max_len:]
        prepared.append((ids, label_ids, shown, rev_ids, rev_labels))

    # Length-bucket into micro-batches when micro_batch > 1 to minimize right-padding waste
    if micro_batch > 1:
        # Sort within windows of size (accum * 4) so length bucketing preserves global randomness
        window = max(micro_batch * 8, accum * 4)
        batches = []
        for start in range(0, len(prepared), window):
            chunk = sorted(prepared[start : start + window], key=lambda x: len(x[0]))
            for i in range(0, len(chunk), micro_batch):
                batches.append(chunk[i : i + micro_batch])
        rng.shuffle(batches)
    else:
        batches = [[ex] for ex in prepared]

    def _batch_loss(mod, hd, batch_exs):
        id_seqs = [ex[0] for ex in batch_exs]
        need_mask = bidirectional_full and len(id_seqs) > 1
        padded, last_idx, mask = _pad_batch(id_seqs, pad_id=pad_id)
        hidden = batch_answer_hidden(
            mod,
            padded,
            last_idx,
            pad_mask=mask if need_mask else None,
            bidirectional_full=bidirectional_full,
            checkpoint=checkpoint,
        )
        head_w = None if hd is not None else output_head_weight(mod)
        total = mx.array(0.0, dtype=mx.float32)
        orig_logits_list = []
        for i, (_, label_ids, shown, _, _) in enumerate(batch_exs):
            if hd is not None:
                z = hd(hidden[i], len(label_ids), kind=shown.kind)
            else:
                z = label_logits(hidden[i : i + 1], head_w, mx.array(label_ids))[0]
            orig_logits_list.append(z)
            total = total + _item_loss_from_logits(
                z,
                shown.gold,
                p=shown.p,
                kind=shown.kind,
                target_probs=shown.target_probs,
                rps_weight=rps_weight,
            )

        if consistency_weight > 0.0:
            rev_pairs = [(i, ex[3], ex[4], ex[2]) for i, ex in enumerate(batch_exs) if ex[3] is not None]
            if rev_pairs:
                r_padded, r_last, r_mask = _pad_batch([rp[1] for rp in rev_pairs], pad_id=pad_id)
                r_hidden = batch_answer_hidden(
                    mod,
                    r_padded,
                    r_last,
                    pad_mask=r_mask if (bidirectional_full and len(rev_pairs) > 1) else None,
                    bidirectional_full=bidirectional_full,
                    checkpoint=checkpoint,
                )
                for ri, (orig_i, _, r_labels, shown) in enumerate(rev_pairs):
                    if hd is not None:
                        rz = hd(r_hidden[ri], len(r_labels), kind=shown.kind)
                    else:
                        rz = label_logits(r_hidden[ri : ri + 1], head_w, mx.array(r_labels))[0]
                    # Un-reverse rz back into original option order before KL
                    rz_unperm = rz[::-1]
                    total = total + consistency_weight * _symmetric_kl(orig_logits_list[orig_i], rz_unperm)

        # Return sum of item losses (caller divides by accumulated item count)
        return total

    # Bundle model + optional head into a tiny wrapper container if head is trainable
    if head is not None:

        class _Joint(nn.Module):
            def __init__(self, m, h):
                super().__init__()
                self.m = m
                self.h = h

        target_mod = _Joint(model, head)
        grad_fn = nn.value_and_grad(target_mod, lambda jm, b: _batch_loss(jm.m, jm.h, b))
    else:
        target_mod = model
        grad_fn = nn.value_and_grad(model, lambda m, b: _batch_loss(m, None, b))

    grads_sum = None
    loss_sum = 0.0
    n_seen = 0
    log: list[float] = []

    for batch_exs in batches:
        loss, grads = grad_fn(target_mod, batch_exs)
        grads_sum = grads if grads_sum is None else tree_map(mx.add, grads_sum, grads)
        mx.eval(loss, grads_sum)
        loss_sum += float(loss.item())
        n_seen += len(batch_exs)
        if n_seen >= accum:
            scale = 1.0 / n_seen
            avg_grads = tree_map(lambda g, s=scale: g * s, grads_sum)
            if grad_clip is not None and grad_clip > 0:
                avg_grads, _ = optim.clip_grad_norm(avg_grads, max_norm=grad_clip)
            opt.update(target_mod, avg_grads)
            mx.eval(target_mod.parameters(), opt.state)
            avg_loss = loss_sum / n_seen
            log.append(avg_loss)
            if on_step:
                on_step(len(log), avg_loss)
            grads_sum, loss_sum, n_seen = None, 0.0, 0

    return log
