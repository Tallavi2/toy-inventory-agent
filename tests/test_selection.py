"""The model selection table (session 5, HM_05 step 3): filter, then S_i = sum_j w_j * s_ij.

The score bands are copied from the session 5 notebook; expected values below are computed by hand.
"""

import pytest

from eval import selection as sel


@pytest.mark.parametrize("runs,score", [(250, 5), (50, 5), (49, 4), (25, 4), (24, 3), (10, 3), (9, 2), (3, 2),
                                        (2, 1), (0, 1)])
def test_cost_score_bands(runs, score):
    assert sel.cost_score(runs) == score


@pytest.mark.parametrize("lo,score", [(0.95, 5), (0.90, 5), (0.89, 4), (0.75, 4), (0.74, 3), (0.60, 3),
                                      (0.59, 2), (0.40, 2), (0.39, 1), (0.0, 1)])
def test_tool_calling_score_uses_the_lower_wilson_bound(lo, score):
    assert sel.tool_calling_score(lo) == score


def test_integration_score():
    assert sel.integration_score("config_only") == 5
    assert sel.integration_score("extra_changes") == 3
    assert sel.integration_score("not_openai_compatible") == 1


def test_runs_per_member_per_day():
    # 1000 requests a day, 2 requests a run -> 500 runs; 2 members -> 250 each
    assert sel.runs_per_member(1000, 2.0, 2) == 250
    # 100 a day (the reported cut from 14.12), r = 1.8 -> floor(55.5) = 55 runs; 2 members -> 27
    assert sel.runs_per_member(100, 1.8, 2) == 27


def candidate(model, privacy=True, n_day=1000, integration="config_only"):
    return {"model": model, "provider": "Groq", "privacy": {"pass": privacy, "evidence": "e"},
            "n_day": n_day, "integration": integration}


MEASURED = {"a": {"r": 2.0, "wilson_lo": 0.80, "k": 28, "n": 30},
            "b": {"r": 2.0, "wilson_lo": 0.62, "k": 24, "n": 30}}


def test_table_scores_and_weighted_sum():
    rows = sel.selection_table([candidate("a"), candidate("b")], MEASURED, members=2)
    a = next(r for r in rows if r["model"] == "a")
    assert (a["cost"], a["integration"], a["tool_calling"]) == (5, 5, 4)
    assert a["score"] == pytest.approx(0.3 * 5 + 0.3 * 5 + 0.4 * 4)  # 4.6
    b = next(r for r in rows if r["model"] == "b")
    assert b["score"] == pytest.approx(0.3 * 5 + 0.3 * 5 + 0.4 * 3)  # 4.2
    assert [r["model"] for r in rows] == ["a", "b"]  # best first


def test_privacy_is_a_filter_not_a_score():
    rows = sel.selection_table([candidate("a", privacy=False), candidate("b")], MEASURED, members=2)
    a = next(r for r in rows if r["model"] == "a")
    assert a["passed"] is False and a["score"] is None
    assert rows[0]["model"] == "b"  # filtered candidates go last


def test_model_without_measurements_is_marked_not_scored():
    rows = sel.selection_table([candidate("a"), candidate("c")], MEASURED, members=2)
    c = next(r for r in rows if r["model"] == "c")
    assert c["score"] is None and c["tool_calling"] is None


def test_weights_must_be_set_before_scores_and_sum_to_one():
    with pytest.raises(ValueError):
        sel.selection_table([candidate("a")], MEASURED, members=2, weights={"cost": 0.5, "integration": 0.3,
                                                                              "tool_calling": 0.4})


def test_measured_from_evaluation_summary():
    summary = {"models": {"a": {"correct": 28, "n": 30, "wilson95": [0.79, 0.98], "avg_requests": 2.1}}}
    assert sel.measured_from_summary(summary) == {"a": {"r": 2.1, "wilson_lo": 0.79, "k": 28, "n": 30}}


def test_measured_from_model_check_results():
    check = {"results": [{"model": "a", "correct": 5, "n": 5, "wilson95": [0.57, 1.0], "avg_requests": 1.8}]}
    assert sel.measured_from_summary(check) == {"a": {"r": 1.8, "wilson_lo": 0.57, "k": 5, "n": 5}}


def test_markdown_shows_the_date_the_evidence_and_the_filter():
    rows = sel.selection_table([candidate("a", privacy=False), candidate("b")], MEASURED, members=2)
    md = sel.to_markdown(rows, checked_at="2026-12-10", source="eval_full")
    assert "2026-12-10" in md and "eval_full" in md
    assert "| b |" in md and "נפסל" in md


def test_each_member_with_her_own_key_gets_the_whole_daily_limit():
    # review of PR #10: Tal and Nitzan each have a key, so nothing is split between them
    assert sel.runs_per_member(1000, 2.0, members=2, keys=2) == 500
    assert sel.runs_per_member(100, 2.0, members=2, keys=2) == 50  # cost score 5, not 4, after a cut to 100
    assert sel.cost_score(sel.runs_per_member(100, 2.0, members=2, keys=2)) == 5


def test_table_uses_the_number_of_keys():
    rows = sel.selection_table([candidate("a", n_day=100)], MEASURED, members=2, keys=2)
    assert rows[0]["runs_per_member"] == 50 and rows[0]["cost"] == 5
