import hashlib
import json
import random
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

from datasets import load_dataset

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

SYSTEM_PROMPT = (
    "You are a calibrated decision engine. Read the state, question, and options, "
    "then respond with only the single option letter."
)

_PERMISSIVE_TOKENS = ("apache", "mit", "bsd", "cc-by", "cc0", "public domain", "unlicense", "isc")
_NON_PERMISSIVE_TOKENS = ("nc", "non-commercial", "research", "unknown", "other", "proprietary", "gpl")


@dataclass(frozen=True)
class Item:
    state: str  # text (or serialized JSON) to read
    question: str
    options: tuple[str, ...]
    gold: int  # index of the correct option in `options`
    p: float = 1.0  # how sure the teacher was of the gold option
    kind: str = "choice"  # "choice" | "noul" | "score"
    target_probs: tuple[float, ...] | None = None  # optional full target probability distribution
    tier: str | None = None  # "easy" | "standard" | "judge" | "hard"
    family: str | None = None
    group_id: str | None = None
    state_is_json: bool = False


def shuffled(item: Item, perm: tuple[int, ...]) -> Item:
    tp = tuple(item.target_probs[i] for i in perm) if item.target_probs is not None else None
    return replace(
        item,
        options=tuple(item.options[i] for i in perm),
        gold=perm.index(item.gold),
        target_probs=tp,
    )


def prompt(item: Item) -> str:
    options = [f"{LETTERS[j]}. {o}" for j, o in enumerate(item.options)]
    return "\n".join([item.state, "", f"Question: {item.question}", *options, "Answer:"])


def format_prompt(item: Item, tok=None, chat: bool = False, thinking: bool = False) -> str:
    """Render an Item as raw completion text (`chat=False`) or chat-templated prompt (`chat=True`)."""
    if not chat:
        return prompt(item)
    assert tok is not None, "tokenizer is required when chat=True"
    options = [f"{LETTERS[j]}. {o}" for j, o in enumerate(item.options)]
    user_msg = "\n".join([item.state, "", f"Question: {item.question}", *options])
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=thinking, tokenize=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def _encode_text(tok, text: str, add_special_tokens: bool) -> list[int]:
    try:
        return tok.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        return tok.encode(text)


def encode(
    tok,
    item: Item,
    chat: bool = False,
    label_prefix: str | None = None,
    thinking: bool = False,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt and option-letter label IDs.

    When `chat=False`, defaults `label_prefix=" "` (following `"Answer:"`).
    When `chat=True`, defaults `label_prefix=""` (following `Qwen3.5` chat template's `\\n\\n`).
    """
    if len(item.options) > len(LETTERS):
        raise ValueError(f"Too many options ({len(item.options)} > {len(LETTERS)})")
    prefix = ("" if chat else " ") if label_prefix is None else label_prefix
    text = format_prompt(item, tok=tok, chat=chat, thinking=thinking)
    ids = _encode_text(tok, text, add_special_tokens=not chat)
    label_ids = [_encode_text(tok, f"{prefix}{LETTERS[j]}", add_special_tokens=False) for j in range(len(item.options))]
    assert all(len(t) == 1 for t in label_ids), label_ids
    return ids, [t[0] for t in label_ids]


def from_boolq(row: dict) -> Item:
    return Item(
        row["passage"],
        row["question"].capitalize() + "?",
        ("Yes", "No"),
        0 if row["answer"] else 1,
        kind="noul",
        tier="easy",
        family="boolq",
    )


def from_arc(row: dict) -> Item:
    c = row["choices"]
    return Item(
        row["question"],
        "Which option is correct?",
        tuple(c["text"]),
        c["label"].index(row["answerKey"]),
        kind="choice",
        tier="standard",
        family="arc",
    )


def from_jev(state, q: dict, answer, tier: str | None = None, family: str | None = None) -> Item:
    # One Jev-style question.
    # choice: criteria = {id: text}. noul: yes/no.
    # score: criteria = levels, lowest first.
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
    options = tuple(f"{k}: {t}" for k, t in zip(ids, texts, strict=True))
    return Item(
        state_str,
        q["instructions"],
        options,
        ids.index(str(answer)),
        q.get("teacher_p", 1.0),
        kind=qtype,
        tier=tier,
        family=family,
        state_is_json=state_is_json,
    )


def is_permissive_license(lic: str | None) -> bool:
    if not lic:
        return False
    low = lic.lower()
    if any(bad in low for bad in _NON_PERMISSIVE_TOKENS):
        return False
    return any(good in low for good in _PERMISSIVE_TOKENS)


def from_decisionbank(row: dict) -> Item:
    """Convert one `jgeuter/DecisionBank` row into an `Item` preserving `target_distribution`."""
    raw_opts = row["options"]
    if isinstance(raw_opts, str):
        raw_opts = json.loads(raw_opts)
    opts = []
    for o in raw_opts:
        oid = str(o.get("id", ""))
        desc = str(o.get("description") or oid)
        opts.append(desc if desc == oid else f"{oid}: {desc}")
    dist = row.get("target_distribution")
    target_probs: tuple[float, ...] | None = None
    if dist is not None and len(dist) == len(opts):
        s = float(sum(dist))
        if s > 0:
            target_probs = tuple(float(x) / s for x in dist)
    gold = int(row["label"])
    p = target_probs[gold] if target_probs is not None else 1.0
    qtype = row.get("qtype") or "choice"
    if qtype == "yes/no":
        qtype = "noul"
    state_raw = row["state"]
    state_str = state_raw if isinstance(state_raw, str) else json.dumps(state_raw, ensure_ascii=False)
    return Item(
        state=state_str,
        question=row["question"],
        options=tuple(opts),
        gold=gold,
        p=p,
        kind=qtype,
        target_probs=target_probs,
        tier=row.get("tier"),
        family=row.get("family"),
        group_id=row.get("group_id") or row.get("id"),
        state_is_json=bool(row.get("state_is_json", False)),
    )


def group_bucket(group_id: str, mod: int = 50) -> int:
    return int(hashlib.md5(group_id.encode("utf-8")).hexdigest()[:8], 16) % mod


def load_decisionbank(
    config: str = "DecisionBank-260k",
    n: int | None = None,
    seed: int = 0,
    skip: int = 0,
    permissive_only: bool = False,
    holdout_mod: int | None = 50,
    keep_holdout: bool = False,
    max_options: int = len(LETTERS),
) -> list[Item]:
    """Stream/load `jgeuter/DecisionBank` rows with optional license filter and zero-leak group holdout."""
    ds = load_dataset("jgeuter/DecisionBank", config, split="train", streaming=True)
    items: list[Item] = []
    need = None if n is None else skip + n
    # Stream with deterministic reservoir/oversample or direct take, then shuffle by seed
    for row in ds:
        if permissive_only and not is_permissive_license(row.get("source_license")):
            continue
        gid = row.get("group_id") or row.get("id") or ""
        if holdout_mod is not None:
            is_val = group_bucket(gid, holdout_mod) == 0
            if is_val != keep_holdout:
                continue
        raw_opts = row["options"]
        if isinstance(raw_opts, str):
            raw_opts = json.loads(raw_opts)
        if not (2 <= len(raw_opts) <= max_options):
            continue
        item = from_decisionbank(row)
        if not (0 <= item.gold < len(item.options)):
            continue
        items.append(item)
        if need is not None and len(items) >= need:
            break
    random.Random(seed).shuffle(items)
    return items[skip:] if n is None else items[skip : skip + n]


# Teacher-written decision questions from github.com/Mapika/decider (Apache-2.0).
DECIDER = "https://raw.githubusercontent.com/Mapika/decider/91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc/teacher_data/"


def load_decider(name: str, n: int, seed: int = 0, skip: int = 0, hard: bool | None = None) -> list[Item]:
    path = Path("data_cache") / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DECIDER + name, path)
    items = [
        from_jev(row["state"], q, q["answer"], tier="hard" if q.get("teacher_p", 1.0) < 0.8 else "standard", family=name)
        for line in open(path)
        for row in [json.loads(line)]
        for q in row["questions"]
        if q.get("teacher_ok", True) and q.get("teacher_p", 1.0) >= 0.5
        if q.get("teacher_p", 1.0) >= 0.5 and (hard is None or (q["teacher_p"] < 0.8) == hard)
    ]
    random.Random(seed).shuffle(items)
    return items[skip : skip + n]


SOURCES = {
    "boolq": ("google/boolq", None, from_boolq),
    "arc": ("allenai/ai2_arc", "ARC-Challenge", from_arc),
    "csqa": ("tau/commonsense_qa", None, from_arc),
}


def load_items(name: str, split: str, n: int, seed: int = 0, skip: int = 0) -> list[Item]:
    path, config, convert = SOURCES[name]
    rows = load_dataset(path, config, split=split).shuffle(seed=seed).select(range(skip, skip + n))
    return [convert(r) for r in rows]
