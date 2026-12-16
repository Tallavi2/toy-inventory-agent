"""Chart data for the landing page (docs/index.html): success rate per model with its Wilson 95% interval.

The page shows only numbers that the evaluation reported, so this script copies them from the summary
and never recomputes them.

    python -m eval.landing --from eval/results/summary_full.json --chosen openai/gpt-oss-120b
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

OUT_FILE = Path(__file__).resolve().parent.parent / "docs" / "results.json"


def landing_results(summary: dict, chosen: str | None, checked_at: str) -> dict:
    """{"models": [{model, k, n, p_hat, lo, hi, by_kind}], "chosen", "checked_at", "comparison"}."""
    if "models" not in summary:
        raise ValueError("not an evaluation summary: no 'models' key")
    if chosen is not None and chosen not in summary["models"]:
        raise ValueError(f"chosen model {chosen!r} is not in the summary")
    models = []
    for name, s in summary["models"].items():
        lo, hi = s["wilson95"]
        models.append({"model": name, "k": s["correct"], "n": s["n"], "p_hat": s["p_hat"], "lo": lo, "hi": hi,
                       "by_kind": {kind: {"k": k["correct"], "n": k["n"]} for kind, k in s["by_kind"].items()}})
    return {"models": models, "chosen": chosen, "checked_at": checked_at,
            "comparison": summary.get("comparison", "")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="source", required=True, help="eval/results/summary_<tag>.json")
    ap.add_argument("--chosen", default=None, help="the model chosen in the selection table")
    args = ap.parse_args()
    summary = json.loads(Path(args.source).read_text(encoding="utf-8"))
    data = landing_results(summary, args.chosen, datetime.now(UTC).astimezone().date().isoformat())
    OUT_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
