"""Model selection table (session 5, HM_05 step 3): filter on must-haves, then S_i = sum_j w_j * s_ij.

The weights are fixed in eval/selection.json before any score is computed. The facts that come from the
provider's site (daily limit, privacy terms) are in that file with the date they were checked. The measured
facts (requests per run r, lower Wilson bound) come from an evaluation summary, so the table updates itself
when the full evaluation is run.

    python -m eval.selection --from eval/results/summary_full.json
    python -m eval.selection --from eval/results/model_check_2026-12-10_1048.json   # provisional, 5 questions
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
FACTS_FILE = EVAL_DIR / "selection.json"
WEIGHTS = {"cost": 0.3, "integration": 0.3, "tool_calling": 0.4}  # autonomy: weight 0, not relevant to an API

INTEGRATION_SCORES = {"config_only": 5, "extra_changes": 3, "not_openai_compatible": 1}


def cost_score(runs_per_member: int) -> int:
    """Runs a day for each group member: 50+ -> 5, 25-49 -> 4, 10-24 -> 3, 3-9 -> 2, under 3 -> 1."""
    for floor_, score in ((50, 5), (25, 4), (10, 3), (3, 2)):
        if runs_per_member >= floor_:
            return score
    return 1


def tool_calling_score(wilson_lo: float) -> int:
    """Lower Wilson bound: 0.90+ -> 5, 0.75-0.89 -> 4, 0.60-0.74 -> 3, 0.40-0.59 -> 2, under 0.40 -> 1."""
    for floor_, score in ((0.90, 5), (0.75, 4), (0.60, 3), (0.40, 2)):
        if round(wilson_lo, 2) >= floor_:
            return score
    return 1


def integration_score(kind: str) -> int:
    return INTEGRATION_SCORES[kind]


def runs_per_member(n_day: int, r: float, members: int, keys: int = 1) -> int:
    """floor(N_day / r) runs a day per key, shared by the members (session 5 assumes one key per group).

    The limit counts per account, so with a key for each member nobody shares: keys = members.
    """
    return math.floor(math.floor(n_day / r) * keys / members)


def measured_from_summary(summary: dict) -> dict:
    """{model: {r, wilson_lo, k, n}} from eval/evaluate.py's summary or eval/model_check.py's results file."""
    if "models" in summary:
        items = summary["models"].items()
    else:
        items = ((x["model"], x) for x in summary["results"])
    return {m: {"r": s["avg_requests"], "wilson_lo": s["wilson95"][0], "k": s["correct"], "n": s["n"]}
            for m, s in items}


def selection_table(candidates: list[dict], measured: dict, members: int,
                    weights: dict[str, float] | None = None, keys: int = 1) -> list[dict]:
    """One row per candidate, best score first; candidates that fail the filter (or were not measured) last."""
    weights = WEIGHTS if weights is None else weights
    if not math.isclose(sum(weights.values()), 1.0):
        raise ValueError(f"weights must sum to 1, got {sum(weights.values())}")
    rows = []
    for c in candidates:
        row = {"model": c["model"], "provider": c["provider"], "passed": bool(c["privacy"]["pass"]),
               "privacy_evidence": c["privacy"]["evidence"], "n_day": c["n_day"],
               "integration": integration_score(c["integration"]), "cost": None, "tool_calling": None,
               "runs_per_member": None, "measured": measured.get(c["model"]), "score": None}
        m = row["measured"]
        if m:
            row["runs_per_member"] = runs_per_member(c["n_day"], m["r"], members, keys)
            row["cost"] = cost_score(row["runs_per_member"])
            row["tool_calling"] = tool_calling_score(m["wilson_lo"])
            if row["passed"]:
                row["score"] = round(sum(weights[k] * row[k] for k in weights), 2)
        rows.append(row)
    return sorted(rows, key=lambda r: (r["score"] is None, -(r["score"] or 0)))


def to_markdown(rows: list[dict], checked_at: str, source: str) -> str:
    out = [f"טבלת בחירה. עובדות מהספק נבדקו ב-{checked_at}. המדידות מ-`{source}`.", "",
           "| מודל | פרטיות (סינון) | עלות (0.3) | אינטגרציה (0.3) | tool calling (0.4) | ציון משוקלל |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        m = r["measured"]
        privacy = "עובר" if r["passed"] else "נפסל"
        cost = f"{r['cost']} ({r['runs_per_member']} ריצות ביום לחברה)" if m else "לא נמדד"
        tc = f"{r['tool_calling']} ({m['k']}/{m['n']}, גבול תחתון {m['wilson_lo']:.2f})" if m else "לא נמדד"
        score = f"**{r['score']:.2f}**" if r["score"] is not None else "—"
        out.append(f"| {r['model']} | {privacy} | {cost} | {r['integration']} | {tc} | {score} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="source", required=True, help="evaluation summary or model check JSON")
    args = ap.parse_args()
    facts = json.loads(FACTS_FILE.read_text(encoding="utf-8"))
    source = Path(args.source)
    measured = measured_from_summary(json.loads(source.read_text(encoding="utf-8")))
    rows = selection_table(facts["candidates"], measured, facts["members"], facts["weights"], facts.get("keys", 1))
    md = to_markdown(rows, facts["checked_at"], source.stem)
    print(md)
    out = EVAL_DIR / "results" / f"selection_{source.stem}.md"
    out.write_text(md + "\n", encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
