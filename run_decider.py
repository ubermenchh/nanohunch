# Train nanohunch v2 (Qwen3.5-4B or Qwen3-4B) on DecisionBank-260k + optional robustness mix,
# with length-bucketed micro-batching, ordinal score RPS loss, optional DecisionHead, and dev_eval.py validation.
#   uv run python run_decider.py --model Qwen/Qwen3.5-4B --chat --decisionbank --n 10000 --micro-batch 4 --no-wandb
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import wandb
from mlx.utils import tree_flatten

from data import LETTERS, Item, encode, load_decider, load_decisionbank, load_items
from dev_eval import evaluate_model_on_dev, load_dev_set
from eval import collect, fit_temperature
from model import QWEN3_TARGETS, QWEN35_TARGETS, DecisionHead, add_lora, answer_logits, load_model, output_head_weight
from train import train


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


SMALL = "--small" in sys.argv
HARD = "--hard" in sys.argv
RULES = "--rules" in sys.argv
SOFT = "--soft" in sys.argv
CHAT = "--chat" in sys.argv
DECISIONBANK = "--decisionbank" in sys.argv
PERMISSIVE = "--permissive-only" in sys.argv
BIDIR = "--bidirectional" in sys.argv
USE_HEAD = "--decision-head" in sys.argv
CHECKPOINT = "--checkpoint" in sys.argv
ROBUST_PATH = arg("--robustness", "")

SEED = arg("--seed", 0)
N = arg("--n", 10000 if DECISIONBANK else (1850 if HARD else 4000))
LR = arg("--lr", 1e-4)
MODEL = arg("--model", "Qwen/Qwen3.5-4B" if DECISIONBANK or CHAT else "Qwen/Qwen3-4B-Instruct-2507")
RANK = arg("--rank", 32 if DECISIONBANK else 16)
ALPHA = arg("--alpha", RANK * 2)
ACCUM = arg("--accum", 64 if DECISIONBANK else 32)
MICRO_BATCH = arg("--micro-batch", 4)
MAX_LEN = arg("--max-len", 1024)
RPS_WEIGHT = arg("--rps-weight", 0.25 if DECISIONBANK else 0.0)
CONSIST_WEIGHT = arg("--consistency-weight", 0.0)
REPLAY = 0 if DECISIONBANK else 270
N_CAL = 300
LABEL_PREFIX = "" if CHAT else " "

IS_Q35 = "3.5" in MODEL or "3_5" in MODEL
TARGETS = list(QWEN35_TARGETS if IS_Q35 else QWEN3_TARGETS)

if SMALL:
    N, REPLAY, N_CAL, ACCUM, MICRO_BATCH = 64, 4, 20, 8, 2

TAG = (
    f"{'db' if DECISIONBANK else 'decider'}"
    f"{'_q35' if IS_Q35 else ''}"
    f"{'_chat' if CHAT else ''}"
    f"{'_bidir' if BIDIR else ''}"
    f"{'_head' if USE_HEAD else ''}"
    f"{'_hard' if HARD else ''}"
    f"{'_rules' if RULES else ''}"
    f"{'_soft' if SOFT else ''}"
    f"_n{N}_s{SEED}"
)
FILE = "custom_questions.jsonl"

steps = max(1, (N + 3 * REPLAY) // ACCUM)
warmup = max(1, steps // 10)
schedule = optim.join_schedules(
    [optim.linear_schedule(0.0, LR, warmup), optim.cosine_decay(LR, max(1, steps - warmup))], [warmup]
)
wandb.init(
    project="nanohunch",
    mode="disabled" if SMALL or "--no-wandb" in sys.argv else "online",
    name=TAG,
    config=dict(
        model=MODEL,
        decisionbank=DECISIONBANK,
        chat=CHAT,
        label_prefix=LABEL_PREFIX,
        bidirectional_full=BIDIR,
        decision_head=USE_HEAD,
        n=N,
        lr=LR,
        seed=SEED,
        rank=RANK,
        alpha=ALPHA,
        accum=ACCUM,
        micro_batch=MICRO_BATCH,
        rps_weight=RPS_WEIGHT,
        consistency_weight=CONSIST_WEIGHT,
    ),
)

model, tok = load_model(MODEL)

if DECISIONBANK:
    items = load_decisionbank(
        config="DecisionBank-260k",
        n=N,
        seed=SEED,
        permissive_only=PERMISSIVE,
        holdout_mod=50,
        keep_holdout=False,
    )
    cal = load_decisionbank(
        config="DecisionBank-260k",
        n=N_CAL,
        seed=SEED + 99,
        permissive_only=PERMISSIVE,
        holdout_mod=50,
        keep_holdout=True,
    )
else:
    hard = True if HARD else None
    n_teacher = N // 2 if RULES else N
    cal = load_decider(FILE, N_CAL, skip=n_teacher, hard=hard)
    items = (
        load_decider(FILE, n_teacher, hard=hard)
        + (load_decider("rules.jsonl", N - n_teacher) if RULES else [])
        + [it for d in ("boolq", "arc", "csqa") for it in load_items(d, "train", REPLAY)]
    )
    if not SOFT:
        items = [replace(it, p=1.0) for it in items]

if ROBUST_PATH and Path(ROBUST_PATH).exists():
    rob: list[Item] = []
    for line in open(ROBUST_PATH, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        d["options"] = tuple(d["options"])
        if d.get("target_probs") is not None:
            d["target_probs"] = tuple(d["target_probs"])
        rob.append(Item(**d))
    items.extend(rob)

random.Random(SEED).shuffle(items)
mx.random.seed(SEED)
add_lora(model, rank=RANK, alpha=ALPHA, num_layers=len(model.layers), targets=tuple(TARGETS))

head = None
if USE_HEAD:
    all_ids = [tok.encode(f"{LABEL_PREFIX}{c}", add_special_tokens=False)[0] for c in LETTERS]
    base_w = output_head_weight(model)[mx.array(all_ids)]
    head = DecisionHead(base_w, softcap=30.0, learn_temps=True)

recent: list[float] = []


def on_step(step, loss):
    recent.append(loss)
    wandb.log({"train/loss": loss, "train/loss_avg10": sum(recent[-10:]) / len(recent[-10:]), "lr": float(schedule(step))}, step=step)


t0 = time.time()
log = train(
    model,
    tok,
    items,
    lr=schedule,
    accum=ACCUM,
    seed=SEED,
    on_step=on_step,
    micro_batch=MICRO_BATCH,
    chat=CHAT,
    label_prefix=LABEL_PREFIX,
    rps_weight=RPS_WEIGHT,
    consistency_weight=CONSIST_WEIGHT,
    bidirectional_full=BIDIR,
    max_len=MAX_LEN,
    checkpoint=CHECKPOINT,
    head=head,
)
print(f"trained on {len(items)} questions, {len(log)} steps, {time.time() - t0:.0f}s, loss {log[0]:.3f} -> {log[-1]:.3f}")

save_dict = dict(tree_flatten(model.trainable_parameters()))
if head is not None:
    for k, v in tree_flatten(head.trainable_parameters()):
        save_dict[f"head.{k}"] = v
mx.savez(f"adapter_{TAG}.npz", **save_dict)

model.eval()
if head is not None:
    head.eval()
one_order = lambda n: [tuple(range(n))]  # noqa: E731
T = fit_temperature(
    collect(
        lambda it: answer_logits(
            model,
            *encode(tok, it, chat=CHAT, label_prefix=LABEL_PREFIX),
            bidirectional_full=BIDIR,
            head=head,
            kind=it.kind,
        ),
        cal,
        one_order,
    )
)
print(f"temperature {T:.3f}")
meta = dict(
    model=MODEL,
    rank=RANK,
    alpha=ALPHA,
    layers=len(model.layers),
    targets=TARGETS,
    temp=T,
    chat=CHAT,
    label_prefix=LABEL_PREFIX,
    letters=LETTERS,
    bidirectional_full=BIDIR,
    decision_head=USE_HEAD,
)
if head is not None:
    meta["head_softcap"] = head.softcap
    meta["temp_by_type"] = head.type_temps
with open(f"adapter_{TAG}.json", "w") as f:
    json.dump(meta, f, indent=2)

if "--eval-dev" in sys.argv:
    dev_items = load_dev_set(limit=200 if SMALL else None)
    dev_res = evaluate_model_on_dev(
        model,
        tok,
        dev_items,
        chat=CHAT,
        label_prefix=LABEL_PREFIX,
        temp=T,
        bidirectional_full=BIDIR,
        head=head,
    )
    print("dev_eval:", json.dumps(dev_res, indent=2))
wandb.finish()
