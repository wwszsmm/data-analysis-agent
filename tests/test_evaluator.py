import json

import pytest

from app.evaluator import (
    build_summary,
    compare_check_against_candidates,
    compare_result_with_rule,
    extract_successful_sql_results,
    load_comparison_rules,
)


def test_extra_actual_columns_are_ignored() -> None:
    expected = {
        "columns": ["run_id", "mission_id", "rate"],
        "rows": [[1, 1, 0.48]],
    }
    actual = {
        "columns": [
            "run_id",
            "mission_id",
            "extracted_images",
            "rate",
        ],
        "rows": [[1, 1, 3398, 0.48]],
    }
    check = {
        "columns": [
            {"expected": "run_id", "actual": ["run_id"]},
            {"expected": "mission_id", "actual": ["mission_id"]},
            {"expected": "rate", "actual": ["rate"]},
        ],
        "ordered": True,
        "row_policy": "exact",
    }

    matched, _ = compare_result_with_rule(
        actual,
        expected,
        check,
    )

    assert matched is True


def test_prefix_policy_allows_extra_rows() -> None:
    expected = {
        "columns": ["region", "count"],
        "rows": [["East", 20]],
    }
    actual = {
        "columns": ["region", "count"],
        "rows": [
            ["East", 20],
            ["North", 6],
        ],
    }
    check = {
        "columns": [
            {"expected": "region", "actual": ["region"]},
            {"expected": "count", "actual": ["count"]},
        ],
        "ordered": True,
        "row_policy": "prefix",
    }

    matched, _ = compare_result_with_rule(
        actual,
        expected,
        check,
    )

    assert matched is True


def test_month_normalization_matches_datetime() -> None:
    expected = {
        "columns": ["month", "count"],
        "rows": [["2026-06", 10]],
    }
    actual = {
        "columns": ["month", "count"],
        "rows": [["2026-06-01T00:00:00+00:00", 10]],
    }
    check = {
        "columns": [
            {
                "expected": "month",
                "actual": ["month"],
                "normalizer": "month",
            },
            {"expected": "count", "actual": ["count"]},
        ],
        "ordered": True,
        "row_policy": "exact",
    }

    matched, _ = compare_result_with_rule(
        actual,
        expected,
        check,
    )

    assert matched is True


def test_any_successful_sql_candidate_can_satisfy_check() -> None:
    expected = {
        "columns": ["model_version", "map50"],
        "rows": [["v4", 0.918]],
    }
    candidates = [
        {
            "columns": ["model_version", "map50"],
            "rows": [["v5", 0.907]],
        },
        {
            "columns": ["model_version", "map50"],
            "rows": [["v4", 0.918]],
        },
    ]
    check = {
        "id": "best_map50",
        "columns": [
            {
                "expected": "model_version",
                "actual": ["model_version"],
            },
            {"expected": "map50", "actual": ["map50"]},
        ],
        "ordered": True,
        "row_policy": "exact",
    }

    result = compare_check_against_candidates(
        expected,
        candidates,
        check,
    )

    assert result["matched"] is True
    assert result["matched_candidate_index"] == 1


def test_extracts_all_successful_sql_results() -> None:
    first_result = {
        "sql": "SELECT 1",
        "columns": ["value"],
        "rows": [[1]],
    }
    second_result = {
        "sql": "SELECT 2",
        "columns": ["value"],
        "rows": [[2]],
    }
    agent_result = {
        "tool_trace": [
            {
                "tool": "run_sql",
                "output": {
                    "ok": True,
                    "result": first_result,
                },
            },
            {
                "tool": "run_sql",
                "output": {
                    "ok": False,
                    "error": "bad query",
                },
            },
            {
                "tool": "run_sql",
                "output": {
                    "ok": True,
                    "result": second_result,
                },
            },
        ],
        "result": second_result,
    }

    results = extract_successful_sql_results(agent_result)

    assert results == [first_result, second_result]


def test_build_summary_reports_both_accuracies() -> None:
    results = [
        {
            "status": "completed",
            "semantic_result_match": True,
            "strict_result_match": False,
            "duration_ms": 1000,
            "sql_attempts": 1,
        },
        {
            "status": "completed",
            "semantic_result_match": False,
            "strict_result_match": False,
            "duration_ms": 3000,
            "sql_attempts": 2,
        },
    ]

    summary = build_summary(results)

    assert summary["semantic_result_accuracy"] == 0.5
    assert summary["strict_result_accuracy"] == 0.0
    assert summary["average_duration_ms"] == 2000
    assert summary["average_sql_attempts"] == 1.5


def test_load_comparison_rules_rejects_bad_row_policy(
    tmp_path,
) -> None:
    path = tmp_path / "rules.json"
    path.write_text(
        json.dumps(
            {
                "q1": {
                    "checks": [
                        {
                            "id": "main",
                            "columns": [],
                            "row_policy": "unsupported",
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported row policy",
    ):
        load_comparison_rules(path)
