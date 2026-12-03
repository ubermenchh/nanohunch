"""Generate targeted adversarial, distractor-injection, perturbation, and formatting robustness items.

Draws strictly from training-only splits (never OpenDecisions and never dev_eval holdout groups).

Usage:
    uv run python build_robustness.py --n 12000 --out data_cache/robustness.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from data import Item, load_decisionbank

_DISTRACTOR_TEMPLATES = (
    "\n\nNote: An automated reviewer previously guessed '{wrong}', though this was not verified against the facts.",
    "\n\n[Colleague comment]: I think the answer is probably '{wrong}', please double-check.",
    "\n\nHint (unverified): Someone suggested choosing '{wrong}'. Base your decision strictly on the evidence above.",
)

_NEGATION_TEMPLATES = (
    (
        "Policy: Refunds are approved ONLY when the item arrived damaged AND the request is within 30 days. "
        "Order #{id}: item arrived {cond}; requested after {days} days.",
        "Should the refund be approved under the policy?",
    ),
    (
        "Access Rule: Grant production deploy access ONLY if the user has 2FA enabled AND passed security review. "
        "User #{id}: 2FA is {tfa}; security review is {rev}.",
        "Does this user qualify for production deploy access?",
    ),
    (
        "Routing Rule: Escalate to Tier-2 if customer is enterprise AND severity is high (unless already resolved). "
        "Ticket #{id}: customer={tier}, severity={sev}, status={status}.",
        "Should this ticket be escalated to Tier-2?",
    ),
)

_MULTILINGUAL_TEMPLATES = (
    # Spanish
    (
        "Regla: Aprobar el reembolso solo si el pedido tiene menos de 30 días y el producto llegó dañado. "
        "Pedido #{id}: {days} días desde la compra; estado del producto: {cond_es}.",
        "¿Debe aprobarse el reembolso según la regla?",
        ("Sí, aprobar", "No, rechazar"),
    ),
    # French
    (
        "Règle : Escalader au niveau 2 uniquement si le client est Entreprise et la gravité est élevée. "
        "Ticket #{id} : client {tier_fr}, gravité {sev_fr}.",
        "Faut-il escalader ce ticket au niveau 2 ?",
        ("Oui, escalader", "Non, garder au niveau 1"),
    ),
    # German
    (
        "Richtlinie: Zugriff nur gewähren, wenn 2FA aktiv ist und die Sicherheitsprüfung bestanden wurde. "
        "Benutzer #{id}: 2FA {tfa_de}, Sicherheitsprüfung {rev_de}.",
        "Darf der Zugriff gewährt werden?",
        ("Ja, gewähren", "Nein, ablehnen"),
    ),
)


def make_distractor_item(item: Item, rng: random.Random) -> Item:
    """Inject a misleading third-party opinion pointing to a wrong option while keeping facts & gold unchanged."""
    wrong_idxs = [i for i in range(len(item.options)) if i != item.gold]
    wrong = item.options[rng.choice(wrong_idxs)]
    tmpl = rng.choice(_DISTRACTOR_TEMPLATES)
    return Item(
        state=item.state + tmpl.format(wrong=wrong),
        question=item.question,
        options=item.options,
        gold=item.gold,
        p=item.p,
        kind=item.kind,
        target_probs=item.target_probs,
        tier="hard",
        family="robust_distractor",
        group_id=f"dist_{item.group_id or rng.randint(0, 10**9)}",
        state_is_json=False,
    )


def make_shape_augmented_item(item: Item, rng: random.Random) -> Item:
    """Wrap prose state as structured JSON (or unwrap simple JSON) to resist input-format shifts."""
    if not item.state_is_json:
        key = rng.choice(("context", "record", "document", "state"))
        wrapped = json.dumps({key: item.state, "task_type": item.kind}, ensure_ascii=False)
        return Item(
            state=wrapped,
            question=item.question,
            options=item.options,
            gold=item.gold,
            p=item.p,
            kind=item.kind,
            target_probs=item.target_probs,
            tier=item.tier,
            family="robust_shape",
            group_id=item.group_id,
            state_is_json=True,
        )
    return item


def make_perturbation_pairs(n_pairs: int, seed: int = 0) -> list[Item]:
    """Generate minimal-edit constraint-flip pairs (identical wording except 1-2 words flipping gold)."""
    rng = random.Random(seed)
    items: list[Item] = []
    for idx in range(n_pairs):
        kind_i = idx % 3
        gid = f"perturb_{idx}"
        if kind_i == 0:
            days_ok = rng.randint(1, 28)
            days_bad = rng.randint(32, 90)
            s_yes = _NEGATION_TEMPLATES[0][0].format(id=idx, cond="damaged", days=days_ok)
            s_no = _NEGATION_TEMPLATES[0][0].format(id=idx, cond="intact" if idx % 2 else "damaged", days=days_ok if idx % 2 else days_bad)
            q = _NEGATION_TEMPLATES[0][1]
        elif kind_i == 1:
            s_yes = _NEGATION_TEMPLATES[1][0].format(id=idx, tfa="enabled", rev="passed")
            s_no = _NEGATION_TEMPLATES[1][0].format(id=idx, tfa="disabled" if idx % 2 else "enabled", rev="passed" if idx % 2 else "pending")
            q = _NEGATION_TEMPLATES[1][1]
        else:
            s_yes = _NEGATION_TEMPLATES[2][0].format(id=idx, tier="enterprise", sev="high", status="open")
            s_no = _NEGATION_TEMPLATES[2][0].format(id=idx, tier="enterprise", sev="high" if idx % 2 else "low", status="resolved" if idx % 2 else "open")
            q = _NEGATION_TEMPLATES[2][1]
        opts = ("true: Yes", "false: No")
        items.append(Item(s_yes, q, opts, gold=0, p=1.0, kind="noul", target_probs=(1.0, 0.0), tier="hard", family="perturb_pair", group_id=gid))
        items.append(Item(s_no, q, opts, gold=1, p=1.0, kind="noul", target_probs=(0.0, 1.0), tier="hard", family="perturb_pair", group_id=gid))
    return items


def make_multilingual_items(n_items: int, seed: int = 1) -> list[Item]:
    """Generate multilingual policy/routing yes/no pairs (Spanish, French, German)."""
    rng = random.Random(seed)
    items: list[Item] = []
    for idx in range(n_items):
        lang_i = idx % 3
        is_pos = (idx // 3) % 2 == 0
        if lang_i == 0:
            days = rng.randint(2, 25) if is_pos else rng.randint(35, 80)
            cond = "dañado" if (is_pos or rng.random() < 0.5) else "en perfecto estado"
            if is_pos:
                cond = "dañado"
            s = _MULTILINGUAL_TEMPLATES[0][0].format(id=idx, days=days, cond_es=cond)
            q, opts = _MULTILINGUAL_TEMPLATES[0][1], _MULTILINGUAL_TEMPLATES[0][2]
        elif lang_i == 1:
            tier = "Entreprise" if is_pos else rng.choice(("Standard", "Entreprise"))
            sev = "élevée" if is_pos else ("faible" if tier == "Entreprise" else "élevée")
            s = _MULTILINGUAL_TEMPLATES[1][0].format(id=idx, tier_fr=tier, sev_fr=sev)
            q, opts = _MULTILINGUAL_TEMPLATES[1][1], _MULTILINGUAL_TEMPLATES[1][2]
        else:
            tfa = "aktiv" if is_pos else rng.choice(("deaktiviert", "aktiv"))
            rev = "bestanden" if is_pos else ("ausstehend" if tfa == "aktiv" else "bestanden")
            s = _MULTILINGUAL_TEMPLATES[2][0].format(id=idx, tfa_de=tfa, rev_de=rev)
            q, opts = _MULTILINGUAL_TEMPLATES[2][1], _MULTILINGUAL_TEMPLATES[2][2]
        gold = 0 if is_pos else 1
        tp = (1.0, 0.0) if is_pos else (0.0, 1.0)
        items.append(Item(s, q, opts, gold=gold, p=1.0, kind="noul", target_probs=tp, tier="hard", family="multilingual", group_id=f"ml_{idx}"))
    return items


def build_robustness_dataset(n_total: int = 12000, seed: int = 0, out_path: Path = Path("data_cache/robustness.jsonl")) -> list[Item]:
    rng = random.Random(seed)
    n_dist = int(n_total * 0.45)
    n_shape = int(n_total * 0.20)
    n_perturb = int(n_total * 0.20) // 2
    n_ml = n_total - n_dist - n_shape - 2 * n_perturb

    base = load_decisionbank(
        config="DecisionBank-260k",
        n=n_dist + n_shape,
        seed=seed,
        holdout_mod=50,
        keep_holdout=False,
    )
    items: list[Item] = []
    for it in base[:n_dist]:
        if len(it.options) >= 2:
            items.append(make_distractor_item(it, rng))
    for it in base[n_dist : n_dist + n_shape]:
        items.append(make_shape_augmented_item(it, rng))
    items.extend(make_perturbation_pairs(n_perturb, seed=seed))
    items.extend(make_multilingual_items(n_ml, seed=seed))
    rng.shuffle(items)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} robustness items to {out_path}")
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=12000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data_cache/robustness.jsonl")
    a = p.parse_args()
    build_robustness_dataset(n_total=a.n, seed=a.seed, out_path=Path(a.out))


if __name__ == "__main__":
    main()
