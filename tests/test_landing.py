"""Tests for eval/landing.py: the evaluation summary -> docs/results.json for the landing page chart.

Expected values are copied by hand from the small summary below (the format of eval.evaluate.summarize).
"""

import json
from pathlib import Path

import pytest

from eval.landing import landing_results

SUMMARY = {
    "models": {
        "model-a": {"correct": 30, "n": 33, "p_hat": 0.909, "wilson95": [0.76, 0.97],
                    "by_kind": {"רגילה": {"correct": 14, "n": 14, "wilson95": [0.78, 1.0]},
                                "מקרה קצה": {"correct": 9, "n": 11, "wilson95": [0.52, 0.95]},
                                "בלי תשובה או הבהרה": {"correct": 7, "n": 8, "wilson95": [0.53, 0.98]}},
                    "avg_requests": 2.1},
        "model-b": {"correct": 26, "n": 33, "p_hat": 0.788, "wilson95": [0.62, 0.89],
                    "by_kind": {"רגילה": {"correct": 13, "n": 14, "wilson95": [0.69, 0.99]}},
                    "avg_requests": 1.8},
    },
    "comparison": "model-a מול model-b: הרווחים חופפים...",
}


# ---------- normal ----------

def test_copies_k_n_and_wilson_for_every_model():
    out = landing_results(SUMMARY, chosen="model-a", checked_at="2026-12-20")
    assert [m["model"] for m in out["models"]] == ["model-a", "model-b"]
    a = out["models"][0]
    assert (a["k"], a["n"], a["p_hat"], a["lo"], a["hi"]) == (30, 33, 0.909, 0.76, 0.97)
    assert a["by_kind"]["מקרה קצה"] == {"k": 9, "n": 11}


def test_keeps_chosen_model_date_and_comparison():
    out = landing_results(SUMMARY, chosen="model-b", checked_at="2026-12-20")
    assert out["chosen"] == "model-b"
    assert out["checked_at"] == "2026-12-20"
    assert out["comparison"] == SUMMARY["comparison"]


# ---------- boundary ----------

def test_model_with_no_counted_runs_has_no_rate():
    summary = {"models": {"m": {"correct": 0, "n": 0, "p_hat": None, "wilson95": [0.0, 1.0], "by_kind": {}}}}
    m = landing_results(summary, chosen=None, checked_at="2026-12-20")["models"][0]
    assert (m["k"], m["n"], m["p_hat"]) == (0, 0, None)


# ---------- missing ----------

def test_chosen_can_be_left_out_before_the_choice_is_made():
    assert landing_results(SUMMARY, chosen=None, checked_at="2026-12-20")["chosen"] is None


def test_summary_without_models_is_an_error():
    with pytest.raises(ValueError):
        landing_results({}, chosen=None, checked_at="2026-12-20")


# ---------- invalid ----------

def test_chosen_model_that_was_not_evaluated_is_an_error():
    with pytest.raises(ValueError, match="not in the summary"):
        landing_results(SUMMARY, chosen="model-c", checked_at="2026-12-20")


# ---------- business rules ----------

def test_numbers_are_not_recomputed_only_copied():
    # the page must show exactly what the evaluation reported (guidelines, section 11)
    out = landing_results(SUMMARY, chosen="model-a", checked_at="2026-12-20")
    for m in out["models"]:
        s = SUMMARY["models"][m["model"]]
        assert [m["lo"], m["hi"]] == s["wilson95"] and m["p_hat"] == s["p_hat"]


def test_committed_results_file_is_valid_for_the_page():
    data = json.loads((Path(__file__).resolve().parent.parent / "docs" / "results.json").read_text(encoding="utf-8"))
    assert set(data) >= {"models", "chosen", "checked_at", "comparison"}
    for m in data["models"]:
        assert {"model", "k", "n", "p_hat", "lo", "hi"} <= set(m)
