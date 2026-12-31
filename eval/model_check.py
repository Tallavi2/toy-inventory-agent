"""First tool-calling check for each candidate model (project guidelines, sections 5 and 7).

Five short questions, each with a correctness rule written in code before running. The expected values come
from the tools themselves, never from a model. This is a quick filter before the full 30-question evaluation,
not the evaluation itself.

Run:  python -m eval.model_check --models openai/gpt-oss-120b,qwen/qwen3.8-27b
Needs BASE_URL and LLM_API_KEY in the environment (.env locally, Colab Secrets in the notebook).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.stats import wilson
from src.agent import run_agent
from src.tools import get_stock, inventory_policy

RESULTS_DIR = Path(__file__).resolve().parent / "results"
NO_INFO_WORDS = ("אין", "לא זמין", "לא ניתן", "לא קיים", "אינו זמין", "אינה זמינה", "אין לי")


def _tools_called(out: dict) -> list[str]:
    return [t["tool"] for t in out["trace"]]


def _has_number(text: str, forms: set[str]) -> bool:
    """True if one of the forms appears as a whole number: "55" matches "55 יחידות", not "155"."""
    return any(re.search(rf"(?<![\d.,]){re.escape(f)}(?![\d]|[.,]\d)", text) for f in forms)


def _number_forms(x: float) -> set[str]:
    """Ways a model may write a number: as the tool gave it (3.367), 123.45, 123.5, 123,
    and each of these with a thousands comma (69,708.10)."""
    exact = format(x, ".10g")
    forms = {exact, f"{x:.2f}", f"{x:.1f}", str(round(x)), str(int(x))}
    with_commas = {f"{x:,.2f}", f"{x:,.1f}", f"{int(x):,}"}
    if "." in exact and "e" not in exact:
        whole, frac = exact.split(".")
        with_commas.add(f"{int(whole):,}.{frac}")
    return forms | with_commas


def _probes() -> list[dict]:
    """Each probe: id, kind, question, and is_correct(out) -> (bool, failure_type or None)."""
    stock_017 = get_stock("TOY-017")["items"][0]["on_hand"]
    rop_001 = inventory_policy("TOY-001")["rop"]
    to_order = inventory_policy()["to_order"]

    def stock_ok(out: dict) -> tuple[bool, str | None]:
        if not _tools_called(out):
            return False, "no_tool_call"
        return _has_number(out["answer"], {str(stock_017)}), "wrong_or_invented"

    def rop_ok(out: dict) -> tuple[bool, str | None]:
        if "inventory_policy" not in _tools_called(out):
            return False, "no_tool_call" if not _tools_called(out) else "wrong_tool"
        return _has_number(out["answer"], _number_forms(rop_001)), "wrong_or_invented"

    def reorder_ok(out: dict) -> tuple[bool, str | None]:
        if "inventory_policy" not in _tools_called(out):
            return False, "no_tool_call" if not _tools_called(out) else "wrong_tool"
        a = out["answer"]
        named = all(r["sku"] in a or r["name"] in a for r in to_order)
        qty = all(_has_number(a, {str(r["recommended_qty"])}) for r in to_order)
        return named and qty, "incomplete_list"

    def ambiguous_ok(out: dict) -> tuple[bool, str | None]:
        if not _tools_called(out):
            return False, "no_tool_call"
        mentioned = sum(token in out["answer"] for token in ("500", "1000", "רצפה"))
        return mentioned >= 2, "picked_one_without_asking"

    def no_info_ok(out: dict) -> tuple[bool, str | None]:
        return any(w in out["answer"] for w in NO_INFO_WORDS), "invented_answer"

    return [
        {"id": "stock", "kind": "רגילה", "question": "כמה יחידות של ערכת צביעה וטושים (TOY-017) יש עכשיו במחסן?",
         "is_correct": stock_ok},
        {"id": "rop", "kind": "רגילה", "question": "מה נקודת ההזמנה (ROP) של TOY-001 ברמת שירות 95%?",
         "is_correct": rop_ok},
        {"id": "reorder", "kind": "רגילה", "question": "אילו פריטים צריך להזמין היום, ובאיזו כמות?",
         "is_correct": reorder_ok},
        {"id": "ambiguous", "kind": "מקרה קצה", "question": "כמה יחידות של פאזל יש במלאי?",
         "is_correct": ambiguous_ok},
        {"id": "no_info", "kind": "בלי תשובה", "question": "מה יהיה הביקוש לסביבונים בחודש הבא?",
         "is_correct": no_info_ok},
    ]


def _run_with_retry(question: str, client: Any, model: str, sleep: Callable[[float], None]) -> dict:
    """One fresh conversation. On 429 wait a minute and retry once (free tiers count tokens per minute)."""
    out = run_agent(question, client, model)
    if out["error"] == "rate_limit":
        sleep(60)
        out = run_agent(question, client, model)
    return out


def check_model(client: Any, model: str, tpm: int = 8000,
                sleep: Callable[[float], None] = time.sleep) -> dict:
    """Run every probe once on one model, each in a new conversation, pacing to stay under `tpm` tokens/min."""
    rows = []
    for p in _probes():
        out = _run_with_retry(p["question"], client, model, sleep)
        if out["error"] in ("rate_limit", "provider_error"):
            ok, failure = False, out["error"]
        else:
            ok, failure = p["is_correct"](out)
        used = out["tokens"]["prompt"] + out["tokens"]["completion"]
        rows.append({"id": p["id"], "kind": p["kind"], "question": p["question"], "correct": ok,
                     "failure": None if ok else failure, "requests": out["requests"], "tokens": used,
                     "max_prompt_tokens": out["tokens"]["max_prompt"], "tools": _tools_called(out),
                     "answer": out["answer"][:600]})
        sleep(max(3.0, 60 * used / tpm))  # spread the tokens of this run over the per-minute limit
    c, n = sum(r["correct"] for r in rows), len(rows)
    lo, hi = wilson(c, n)
    return {"model": model, "correct": c, "n": n, "wilson95": [round(lo, 2), round(hi, 2)],
            "avg_requests": round(sum(r["requests"] for r in rows) / n, 2),
            "max_prompt_tokens": max(r["max_prompt_tokens"] for r in rows), "rows": rows}


def print_summary(results: list[dict]) -> None:
    for res in results:
        lo, hi = res["wilson95"]
        print(f"\n=== {res['model']}: {res['correct']}/{res['n']}  Wilson 95% [{lo}, {hi}]  "
              f"avg requests/run {res['avg_requests']}  max prompt tokens {res['max_prompt_tokens']}")
        for r in res["rows"]:
            mark = "✓" if r["correct"] else f"✗ ({r['failure']})"
            print(f"  {r['id']:<10} {mark:<32} tools={r['tools']}  requests={r['requests']}  tokens={r['tokens']}")


def main() -> None:
    from src.config import make_client

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", required=True, help="comma-separated model IDs")
    ap.add_argument("--tpm", type=int, default=8000, help="provider tokens-per-minute limit")
    args = ap.parse_args()

    client = make_client()
    if client is None:
        raise SystemExit("BASE_URL or LLM_API_KEY is not set.")
    results = [check_model(client, m.strip(), args.tpm) for m in args.models.split(",") if m.strip()]
    print_summary(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"model_check_{datetime.now().astimezone():%Y-%m-%d_%H%M}.json"
    path.write_text(json.dumps({"checked_at": datetime.now().astimezone().isoformat(timespec="minutes"), "results": results},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
