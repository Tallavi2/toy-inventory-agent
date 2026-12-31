"""Full evaluation of the agent on at least 30 questions and two models (project guidelines, section 7).

Each question carries a correctness rule written before the run (eval/questions.json, format in docs/spec.md
section 8). Each run starts a fresh conversation, with the same system prompt, tools and temperature; only the
model changes. Results go to a JSONL file one row at a time, so a run that hits the provider's daily limit can
continue the next day (or on a teammate's key) from where it stopped.

    python -m eval.evaluate check                                   # validate the questions on the real data
    python -m eval.evaluate run --models openai/gpt-oss-120b,qwen/qwen3.8-27b --tag full
    python -m eval.evaluate run --models qwen/qwen3.8-27b --tag full --limit-requests 90
    python -m eval.evaluate summary --tag full                      # k/n and Wilson, overall and per kind

Needs BASE_URL and LLM_API_KEY in the environment for "run" (.env locally, Colab Secrets in the notebook).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.model_check import _has_number, _number_forms, _run_with_retry
from eval.stats import wilson
from src.tools import FUNCTIONS, inventory_policy

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / "questions.json"
RESULTS_DIR = EVAL_DIR / "results"

KINDS = ("רגילה", "מקרה קצה", "בלי תשובה או הבהרה")
EXPECT_KEYS = {"tool", "result", "numbers", "numbers_from", "contains_all", "contains_any", "min_of",
               "reorder_list", "no_info"}
FAILURE_LABELS = {  # the four failure classes in the guidelines, plus two that are not the model's answer
    "no_tool_call": "לא קרא לכלי",
    "wrong_tool": "קרא לכלי הלא נכון",
    "wrong_argument": "ארגומנט שגוי",
    "invented": "המציא תשובה",
    "max_steps": "נעצר במגבלת הצעדים",
    "infra": "שגיאת ספק (לא נספר, מריצים שוב)",
}
INFRA_ERRORS = ("rate_limit", "provider_error")

# "No information" needs a real disclaimer: "אין" alone also matches "אין בעיה" (review of PR #10).
NO_INFO_PATTERN = re.compile(
    r"אין(?:\s+\S+){0,2}?\s+(?:מידע|נתונים|תחזית|אפשרות|דרך|יכולת)"
    r"|לא\s+(?:ניתן|אוכל|יכול|יכולה|זמין|זמינה|קיים|קיימת)|אינו\s+זמין|אינה\s+זמינה")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# a no-break or narrow space between digit groups is a thousands separator ("69\u202f708.1" = 69,708.1)
GROUP_SPACE = re.compile(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))")


def _normalize_numbers(text: str) -> str:
    return GROUP_SPACE.sub(",", text)


# ---------- reading expectations ----------

def _get_path(obj: Any, path: str) -> Any:
    """"items.0.on_hand" -> obj["items"][0]["on_hand"]."""
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def _resolve_numbers_from(spec: dict) -> float:
    result = FUNCTIONS[spec["tool"]](**spec.get("args", {}))
    if "error" in result:
        raise ValueError(result["error"])
    return _get_path(result, spec["path"])


def _contains_pairs(obj: Any, expected: dict) -> bool:
    """True if obj, or a dict anywhere inside it, has every expected key with the expected value."""
    if isinstance(obj, dict):
        if all(k in obj and _same(obj[k], v) for k, v in expected.items()):
            return True
        return any(_contains_pairs(v, expected) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_pairs(v, expected) for v in obj)
    return False


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, abs_tol=1e-6)
    return a == b


# ---------- correctness ----------

def is_correct(question: dict, out: dict) -> tuple[bool, str | None]:
    """The rule for one question, applied to one finished run. Returns (ok, failure class or None)."""
    if out.get("error") in INFRA_ERRORS:
        return False, "infra"
    if out.get("error") == "max_steps":
        return False, "max_steps"

    exp = question["expect"]
    answer = out.get("answer") or ""
    trace = out.get("trace", [])
    called = [t["tool"] for t in trace]

    tool = exp.get("tool") or ("inventory_policy" if "reorder_list" in exp else None)
    if tool:
        if not called:
            return False, "no_tool_call"
        if tool not in called:
            return False, "wrong_tool"
        results = [t["result"] for t in trace if t["tool"] == tool]
        wanted = dict(exp.get("result", {}))
        if "reorder_list" in exp:
            wanted["service_level"] = exp["reorder_list"]
        needs_success = "result" in exp or "reorder_list" in exp
        if needs_success and not any("error" not in r and _contains_pairs(r, wanted) for r in results):
            return False, "wrong_argument"

    if not _answer_ok(exp, answer):
        return False, "invented"
    if exp.get("no_info") and not _numbers_grounded(answer, question.get("question", ""), trace):
        return False, "invented"
    return True, None


def _numbers_grounded(answer: str, question: str, trace: list[dict]) -> bool:
    """Every number in the answer appears in the question or in a tool result (rounded forms allowed).

    Used for questions without an answer in the data: a number from nowhere is an invented forecast.
    """
    known: set[str] = set(NUMBER.findall(question))
    for t in trace:
        text = json.dumps(t["result"], ensure_ascii=False)
        known.update(NUMBER.findall(text))
        for token in NUMBER.findall(text):
            value = float(token.replace(",", "")) if token.count(".") <= 1 else None
            if value is not None:
                known.update(_number_forms(value))
                if value <= 1:
                    known.update(_number_forms(value * 100))  # 0.95 may be said as 95%
    return all(n.replace(",", "") in known or n in known for n in NUMBER.findall(_normalize_numbers(answer)))


def _answer_ok(exp: dict, answer: str) -> bool:
    answer = _normalize_numbers(answer)
    numbers = list(exp.get("numbers", [])) + [_resolve_numbers_from(s) for s in exp.get("numbers_from", [])]
    if not all(_has_number(answer, _number_forms(float(n))) for n in numbers):
        return False
    if not all(s in answer for s in exp.get("contains_all", [])):
        return False
    if exp.get("contains_any") and not any(s in answer for s in exp["contains_any"]):
        return False
    if "min_of" in exp and sum(s in answer for s in exp["min_of"]["any_of"]) < exp["min_of"]["min"]:
        return False
    if exp.get("no_info") and not NO_INFO_PATTERN.search(answer):
        return False
    if "reorder_list" in exp:
        rows = inventory_policy(service_level=exp["reorder_list"])["to_order"]
        if not all((r["sku"] in answer or r["name"] in answer)
                   and _has_number(answer, {str(r["recommended_qty"])}) for r in rows):
            return False
    return True


def regrade(rows: list[dict], questions: list[dict]) -> list[dict]:
    """Apply the answer rules again to saved runs, after a fix in how answers are read (not in the rules).

    Only runs that reached the answer check and failed there ("invented") are graded again; runs that failed
    earlier (no tool call, wrong tool or argument, provider errors) keep their result. "Answer only when there
    is no data" questions are skipped, because their check needs the tool results, which are not saved.
    A fix can only turn a failure into a success, and the row records that it changed ("regraded").
    """
    by_id = {q["id"]: q for q in questions}
    out = []
    for row in rows:
        row = dict(row)
        exp = by_id.get(row["id"], {}).get("expect", {})
        if row.get("failure") == "invented" and exp and not exp.get("no_info") and _answer_ok(exp, row["answer"]):
            row.update(correct=True, failure=None, regraded="invented -> correct")
        out.append(row)
    return out


# ---------- the questions file ----------

def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def validate_questions(questions: list[dict], min_count: int = 30) -> list[str]:
    """Problems in the questions, in plain words. Empty list = ready to run. Checks numbers_from on the data."""
    problems = []
    if len(questions) < min_count:
        problems.append(f"only {len(questions)} questions; the guidelines ask for at least {min_count}")
    seen = set()
    for x in questions:
        qid = x.get("id", "?")
        if qid in seen:
            problems.append(f"{qid}: duplicate id")
        seen.add(qid)
        if x.get("kind") not in KINDS:
            problems.append(f"{qid}: unknown kind {x.get('kind')!r}; use one of {', '.join(KINDS)}")
        if not str(x.get("question", "")).strip():
            problems.append(f"{qid}: empty question")
        exp = x.get("expect", {})
        if not exp:
            problems.append(f"{qid}: no expectation")
        for key in exp:
            if key not in EXPECT_KEYS:
                problems.append(f"{qid}: unknown key {key}")
        if "result" in exp and "tool" not in exp:
            problems.append(f"{qid}: result needs tool")
        if exp.get("tool") and exp["tool"] not in FUNCTIONS:
            problems.append(f"{qid}: unknown tool {exp['tool']}")
        for spec in exp.get("numbers_from", []):
            try:
                float(_resolve_numbers_from(spec))
            except (KeyError, IndexError, TypeError, ValueError) as e:
                problems.append(f"{qid}: numbers_from {spec} fails on the data: {e}")
    return problems


# ---------- running ----------

def _done_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(r["model"], r["id"]) for r in rows if r.get("failure") != "infra"}


def run_eval(client: Any, models: list[str], questions: list[dict], path: Path, tpm: int = 8000,
             limit_requests: int | None = None, sleep: Callable[[float], None] = time.sleep,
             rpm: int = 10) -> int:
    """Run every (model, question) pair not yet in `path`, one fresh conversation each. Returns runs done.

    `limit_requests` is per model, because the provider's daily cap is per model: a model stops before going
    over it, and its remaining questions run tomorrow. Between runs it waits long enough for both the
    tokens-per-minute and the requests-per-minute limits (Groq free tier from 16.12.2026: 8K and 10).
    """
    done, ran = _done_pairs(path), 0
    path.parent.mkdir(parents=True, exist_ok=True)
    for model in models:
        sent = 0
        for x in questions:
            if (model, x["id"]) in done:
                continue
            if limit_requests is not None and sent >= limit_requests:
                break
            result = _run_with_retry(x["question"], client, model, sleep)
            ok, failure = is_correct(x, result)
            used = result["tokens"]["prompt"] + result["tokens"]["completion"]
            row = {"model": model, "id": x["id"], "kind": x["kind"], "question": x["question"], "correct": ok,
                   "failure": failure, "requests": result["requests"], "tokens": used,
                   "max_prompt_tokens": result["tokens"]["max_prompt"],
                   "tools": [t["tool"] for t in result["trace"]], "answer": (result["answer"] or "")[:800],
                   "ran_at": datetime.now().astimezone().isoformat(timespec="seconds")}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            sent += result["requests"]
            ran += 1
            sleep(max(3.0, 60 * used / tpm, 60 * result["requests"] / rpm))  # stay under both per-minute limits
    return ran


def estimate_requests(n_questions: int, n_models: int, r: float = 2.0) -> int:
    """Requests for the whole evaluation: questions × models × r (requests per run, measured: about 2)."""
    return math.ceil(n_questions * n_models * r)


# ---------- summary ----------

def _interval(c: int, n: int) -> list[float]:
    return [round(x, 2) for x in wilson(c, n)]


def summarize(rows: list[dict]) -> dict:
    """k/n and Wilson 95% per model, overall and per kind; failure classes; requests per run; comparison."""
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:  # a rerun of the same pair replaces the earlier row
        latest[(r["model"], r["id"])] = r
    models: dict[str, dict] = {}
    for model in dict.fromkeys(m for m, _ in latest):
        mine = [r for (m, _), r in latest.items() if m == model]
        counted = [r for r in mine if r.get("failure") != "infra"]
        c, n = sum(r["correct"] for r in counted), len(counted)
        by_kind = {}
        for kind in dict.fromkeys(r["kind"] for r in counted):
            ks = [r for r in counted if r["kind"] == kind]
            kc = sum(r["correct"] for r in ks)
            by_kind[kind] = {"correct": kc, "n": len(ks), "wilson95": _interval(kc, len(ks))}
        models[model] = {
            "correct": c, "n": n, "p_hat": round(c / n, 3) if n else None, "wilson95": _interval(c, n),
            "by_kind": by_kind, "not_run": len(mine) - n,
            "failures": dict(Counter(r["failure"] for r in counted if not r["correct"])),
            "avg_requests": round(sum(r["requests"] for r in counted) / n, 2) if n else None,
            "avg_tokens": round(sum(r["tokens"] for r in counted) / n) if n else None,
        }
    return {"models": models, "comparison": _compare(models)}


def _compare(models: dict) -> str:
    names = list(models)
    lines = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (alo, ahi), (blo, bhi) = models[a]["wilson95"], models[b]["wilson95"]
            if ahi < blo or bhi < alo:
                better = a if alo > bhi else b
                lines.append(f"{a} מול {b}: הרווחים לא חופפים, ולכן {better} טוב יותר באופן ברור על הסט הזה.")
            else:
                lines.append(f"{a} מול {b}: הרווחים חופפים, ולכן בסט בגודל הזה אי אפשר לקבוע שמודל אחד טוב "
                             "יותר. הבחירה נעשית לפי שאר הקריטריונים בטבלת הבחירה.")
    return "\n".join(lines)


def to_markdown(summary: dict) -> str:
    """Tables for the report and the README."""
    out = ["| מודל | k/n | p̂ | וילסון 95% | בקשות לריצה (r) | טוקנים לריצה |", "|---|---|---|---|---|---|"]
    for m, s in summary["models"].items():
        lo, hi = s["wilson95"]
        out.append(f"| {m} | {s['correct']}/{s['n']} | {s['p_hat']} | [{lo:.2f}, {hi:.2f}] | "
                   f"{s['avg_requests']} | {s['avg_tokens']} |")
    out += ["", "| מודל | סוג שאלה | k/n | וילסון 95% |", "|---|---|---|---|"]
    for m, s in summary["models"].items():
        for kind, k in s["by_kind"].items():
            out.append(f"| {m} | {kind} | {k['correct']}/{k['n']} | [{k['wilson95'][0]:.2f}, "
                       f"{k['wilson95'][1]:.2f}] |")
    out += ["", "| מודל | סוג כשל | ריצות |", "|---|---|---|"]
    for m, s in summary["models"].items():
        for f, count in s["failures"].items():
            out.append(f"| {m} | {FAILURE_LABELS.get(f, f)} | {count} |")
    out += ["", summary["comparison"]]
    return "\n".join(out)


# ---------- command line ----------

def _runs_path(tag: str) -> Path:
    return RESULTS_DIR / f"eval_{tag}.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="validate eval/questions.json on the data")
    run = sub.add_parser("run", help="run the questions on one or more models")
    run.add_argument("--models", required=True, help="comma-separated model IDs")
    run.add_argument("--tag", default="full", help="name of the results file: eval/results/eval_<tag>.jsonl")
    run.add_argument("--tpm", type=int, default=8000, help="provider tokens-per-minute limit")
    run.add_argument("--rpm", type=int, default=10, help="provider requests-per-minute limit")
    run.add_argument("--limit-requests", type=int, default=None,
                     help="per model: stop before this many requests (the daily limit is per model)")
    run.add_argument("--allow-small", action="store_true", help="allow fewer than 30 questions (trial run)")
    summ = sub.add_parser("summary", help="k/n and Wilson from a results file")
    summ.add_argument("--tag", default="full")
    reg = sub.add_parser("regrade", help="apply the answer rules again to a saved results file, then summarize")
    reg.add_argument("--tag", default="full")
    args = ap.parse_args()

    questions = load_questions()
    if args.cmd in ("check", "run"):
        problems = validate_questions(questions, min_count=1 if getattr(args, "allow_small", False) else 30)
        for p in problems:
            print("✗", p)
        if args.cmd == "check" or problems:
            print("OK" if not problems else f"{len(problems)} problems")
            raise SystemExit(1 if problems else 0)

    if args.cmd == "run":
        from src.config import make_client

        client = make_client()
        if client is None:
            raise SystemExit("BASE_URL or LLM_API_KEY is not set, or the key is not a real key.")
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        print(f"{len(questions)} questions ≈ {estimate_requests(len(questions), 1)} requests per model (r ≈ 2). "
              "Each model has its own daily limit; compare with it.")
        done = run_eval(client, models, questions, _runs_path(args.tag), args.tpm, args.limit_requests, rpm=args.rpm)
        print(f"Ran {done} questions. Results: {_runs_path(args.tag)}")

    path = _runs_path(args.tag)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.cmd == "regrade":
        new_rows = regrade(rows, questions)
        changed = [r for r, old in zip(new_rows, rows) if r != old]
        for r in changed:
            print(f"regraded: {r['model']} {r['id']} -> correct")
        rows = new_rows
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = summarize(rows)
    missing = len(questions) * len(summary["models"]) - sum(s["n"] for s in summary["models"].values())
    md = to_markdown(summary)
    print("\n" + md)
    if missing > 0:
        print(f"\n{missing} runs are still missing (daily limit or provider errors). Run again to complete them.")
    (RESULTS_DIR / f"summary_{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    (RESULTS_DIR / f"summary_{args.tag}.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
