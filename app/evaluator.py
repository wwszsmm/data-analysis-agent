from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from app.agent import ask_question
from app.tools import run_sql


DEFAULT_CASES_PATH = Path("evaluation/cases.json")
DEFAULT_RULES_PATH = Path("evaluation/comparison_rules.json")
DEFAULT_OUTPUT_DIR = Path("evaluation/results")


def load_cases(
    path: str | Path = DEFAULT_CASES_PATH,
) -> list[dict[str, Any]]:
    """Load and validate the base evaluation cases."""
    case_path = Path(path)

    with case_path.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    if not isinstance(cases, list) or not cases:
        raise ValueError(
            "Evaluation cases must be a non-empty JSON list."
        )

    required_fields = {
        "id",
        "category",
        "question",
        "reference_sql",
    }
    seen_ids: set[str] = set()

    for case in cases:
        missing = required_fields - set(case)

        if missing:
            raise ValueError(
                "Evaluation case is missing fields: "
                f"{sorted(missing)}"
            )

        case_id = case["id"]

        if case_id in seen_ids:
            raise ValueError(
                f"Duplicate evaluation case id: {case_id}"
            )

        seen_ids.add(case_id)

    return cases


def load_comparison_rules(
    path: str | Path = DEFAULT_RULES_PATH,
) -> dict[str, dict[str, Any]]:
    """Load semantic comparison rules for the evaluation cases."""
    rules_path = Path(path)

    with rules_path.open("r", encoding="utf-8") as file:
        rules = json.load(file)

    if not isinstance(rules, dict) or not rules:
        raise ValueError(
            "Comparison rules must be a non-empty JSON object."
        )

    for case_id, rule in rules.items():
        checks = rule.get("checks")

        if not isinstance(checks, list) or not checks:
            raise ValueError(
                f"Comparison rule '{case_id}' must contain checks."
            )

        for check in checks:
            if "id" not in check or "columns" not in check:
                raise ValueError(
                    f"Comparison check in '{case_id}' is incomplete."
                )

            if check.get("row_policy", "exact") not in {
                "exact",
                "prefix",
            }:
                raise ValueError(
                    f"Unsupported row policy in '{case_id}'."
                )

            for column_rule in check["columns"]:
                normalizer = column_rule.get("normalizer")

                if normalizer not in {
                    None,
                    "month",
                    "date",
                    "rate",
                }:
                    raise ValueError(
                        "Unsupported normalizer "
                        f"'{normalizer}' in '{case_id}'."
                    )

    return rules


def _is_percentage_column(column_name: str | None) -> bool:
    if not column_name:
        return False

    return bool(
        re.search(
            r"(?:^|_)(?:pct|percent|percentage)(?:_|$)",
            column_name.lower(),
        )
    )


def _normalize_rate(
    value: Any,
    column_name: str | None,
) -> Any:
    is_explicit_percentage = _is_percentage_column(
        column_name
    )

    if isinstance(value, bool):
        return value

    numeric_value: Decimal

    if isinstance(value, Decimal):
        numeric_value = value
    elif isinstance(value, (int, float)):
        numeric_value = Decimal(str(value))
    elif isinstance(value, str):
        text = value.strip()

        if text.endswith("%"):
            is_explicit_percentage = True
            text = text[:-1].strip()

        try:
            numeric_value = Decimal(text)
        except InvalidOperation:
            return value
    else:
        return value

    if is_explicit_percentage:
        numeric_value /= Decimal("100")

    return round(float(numeric_value), 6)


def _normalize_value(
    value: Any,
    normalizer: str | None = None,
    *,
    column_name: str | None = None,
) -> Any:
    if value is None:
        return None

    if normalizer == "month":
        text = str(value)
        match = re.match(r"^(\d{4})-(\d{2})", text)

        if match:
            return f"{match.group(1)}-{match.group(2)}"

        return text

    if normalizer == "date":
        text = str(value)
        match = re.match(r"^(\d{4}-\d{2}-\d{2})", text)

        if match:
            return match.group(1)

        return text

    if normalizer == "rate":
        return _normalize_rate(value, column_name)

    if isinstance(value, float):
        return round(value, 6)

    return value


def _column_index(
    columns: list[str],
    accepted_names: list[str],
) -> int | None:
    normalized = {
        column.lower(): index
        for index, column in enumerate(columns)
    }

    for name in accepted_names:
        index = normalized.get(name.lower())

        if index is not None:
            return index

    return None


def _project_rows(
    result: dict[str, Any],
    column_rules: list[dict[str, Any]],
    *,
    expected_side: bool,
) -> list[list[Any]] | None:
    columns = result.get("columns")
    rows = result.get("rows")

    if not isinstance(columns, list) or not isinstance(rows, list):
        return None

    indexes: list[int] = []
    selected_columns: list[str] = []

    for rule in column_rules:
        accepted_names = (
            [rule["expected"]]
            if expected_side
            else list(rule["actual"])
        )
        index = _column_index(columns, accepted_names)

        if index is None:
            return None

        indexes.append(index)
        selected_columns.append(columns[index])

    projected_rows: list[list[Any]] = []

    for row in rows:
        projected_row = []

        for index, column_name, rule in zip(
            indexes,
            selected_columns,
            column_rules,
        ):
            projected_row.append(
                _normalize_value(
                    row[index],
                    rule.get("normalizer"),
                    column_name=column_name,
                )
            )

        projected_rows.append(projected_row)

    return projected_rows


def _sorted_rows(rows: list[list[Any]]) -> list[list[Any]]:
    return sorted(
        rows,
        key=lambda row: json.dumps(
            row,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ),
    )


def compare_result_with_rule(
    actual: dict[str, Any],
    expected: dict[str, Any],
    check: dict[str, Any],
) -> tuple[bool, str]:
    """Compare only the semantically relevant columns and rows."""
    column_rules = check["columns"]
    expected_rows = _project_rows(
        expected,
        column_rules,
        expected_side=True,
    )
    actual_rows = _project_rows(
        actual,
        column_rules,
        expected_side=False,
    )

    if expected_rows is None:
        return False, "Reference result is missing configured columns."

    if actual_rows is None:
        return False, "Agent result is missing configured columns."

    ordered = bool(check.get("ordered", True))
    row_policy = check.get("row_policy", "exact")

    if not ordered:
        expected_rows = _sorted_rows(expected_rows)
        actual_rows = _sorted_rows(actual_rows)

    if row_policy == "prefix":
        if len(actual_rows) < len(expected_rows):
            return False, "Agent returned fewer rows than required."

        actual_rows = actual_rows[: len(expected_rows)]

    if actual_rows != expected_rows:
        return False, "Projected row values do not match."

    return True, "Semantic values match."


def extract_successful_sql_results(
    agent_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect every successful run_sql result from the tool trace."""
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    for step in agent_result.get("tool_trace", []):
        if step.get("tool") != "run_sql":
            continue

        output = step.get("output", {})

        if output.get("ok") is not True:
            continue

        result = output.get("result")

        if not isinstance(result, dict):
            continue

        fingerprint = json.dumps(
            {
                "sql": result.get("sql"),
                "columns": result.get("columns"),
                "rows": result.get("rows"),
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

        if fingerprint not in seen:
            seen.add(fingerprint)
            results.append(result)

    final_result = agent_result.get("result")

    if isinstance(final_result, dict):
        fingerprint = json.dumps(
            {
                "sql": final_result.get("sql"),
                "columns": final_result.get("columns"),
                "rows": final_result.get("rows"),
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

        if fingerprint not in seen:
            results.append(final_result)

    return results


def compare_check_against_candidates(
    expected: dict[str, Any],
    candidates: list[dict[str, Any]],
    check: dict[str, Any],
) -> dict[str, Any]:
    """Pass a check when any successful SQL result matches it."""
    candidate_notes: list[str] = []

    for candidate_index, candidate in enumerate(candidates):
        matched, note = compare_result_with_rule(
            candidate,
            expected,
            check,
        )
        candidate_notes.append(
            f"candidate {candidate_index + 1}: {note}"
        )

        if matched:
            return {
                "id": check["id"],
                "matched": True,
                "note": note,
                "matched_candidate_index": candidate_index,
                "expected_result": expected,
                "actual_result": candidate,
            }

    return {
        "id": check["id"],
        "matched": False,
        "note": "; ".join(candidate_notes)
        if candidate_notes
        else "Agent did not execute a successful SQL query.",
        "matched_candidate_index": None,
        "expected_result": expected,
        "actual_result": None,
    }


def compare_strict_final_result(
    actual: dict[str, Any] | None,
    expected: dict[str, Any],
    *,
    ordered: bool,
) -> bool:
    """Preserve the old whole-row comparison as a diagnostic metric."""
    if actual is None:
        return False

    actual_rows = [
        [_normalize_value(value) for value in row]
        for row in actual.get("rows", [])
    ]
    expected_rows = [
        [_normalize_value(value) for value in row]
        for row in expected.get("rows", [])
    ]

    if not ordered:
        actual_rows = _sorted_rows(actual_rows)
        expected_rows = _sorted_rows(expected_rows)

    return actual_rows == expected_rows


def evaluate_case(
    case: dict[str, Any],
    rule: dict[str, Any],
    *,
    agent_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one Agent evaluation case with semantic comparison."""
    try:
        agent_result = ask_question(
            case["question"],
            log_path=agent_log_path,
        )
    except Exception as error:
        return {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "status": "failed",
            "semantic_result_match": False,
            "strict_result_match": False,
            "check_results": [],
            "error_type": type(error).__name__,
            "error": str(error),
            "all_sql_results": [],
            "answer": None,
            "sql": None,
            "sql_attempts": None,
            "duration_ms": None,
            "answer_review": {
                "status": "pending",
                "criteria": rule.get(
                    "answer_review_criteria",
                    [],
                ),
                "answer_correct": None,
                "fully_supported": None,
                "no_unsupported_inference": None,
                "notes": "",
            },
        }

    candidates = extract_successful_sql_results(agent_result)
    check_results: list[dict[str, Any]] = []

    for check in rule["checks"]:
        reference_sql = check.get(
            "reference_sql",
            case["reference_sql"],
        )
        expected = run_sql(reference_sql)
        check_results.append(
            compare_check_against_candidates(
                expected,
                candidates,
                check,
            )
        )

    semantic_match = all(
        check_result["matched"]
        for check_result in check_results
    )

    first_expected = check_results[0]["expected_result"]
    strict_match = compare_strict_final_result(
        agent_result.get("result"),
        first_expected,
        ordered=bool(case.get("ordered", True)),
    )

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "status": "completed",
        "semantic_result_match": semantic_match,
        "strict_result_match": strict_match,
        "check_results": check_results,
        "error_type": None,
        "error": None,
        "all_sql_results": candidates,
        "answer": agent_result["answer"],
        "sql": agent_result["sql"],
        "sql_attempts": agent_result["sql_attempts"],
        "duration_ms": agent_result["duration_ms"],
        "answer_review": {
            "status": "pending",
            "criteria": rule.get(
                "answer_review_criteria",
                [],
            ),
            "answer_correct": None,
            "fully_supported": None,
            "no_unsupported_inference": None,
            "notes": "",
        },
    }


def build_summary(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build aggregate strict and semantic evaluation metrics."""
    total = len(results)
    completed = sum(
        result["status"] == "completed"
        for result in results
    )
    semantic_matches = sum(
        result["semantic_result_match"]
        for result in results
    )
    strict_matches = sum(
        result["strict_result_match"]
        for result in results
    )

    durations = [
        result["duration_ms"]
        for result in results
        if isinstance(result["duration_ms"], int)
    ]
    attempts = [
        result["sql_attempts"]
        for result in results
        if isinstance(result["sql_attempts"], int)
    ]

    return {
        "total_cases": total,
        "completed_cases": completed,
        "semantic_result_matches": semantic_matches,
        "strict_result_matches": strict_matches,
        "completion_rate": (
            round(completed / total, 4)
            if total
            else 0.0
        ),
        "semantic_result_accuracy": (
            round(semantic_matches / total, 4)
            if total
            else 0.0
        ),
        "strict_result_accuracy": (
            round(strict_matches / total, 4)
            if total
            else 0.0
        ),
        "average_duration_ms": (
            round(sum(durations) / len(durations))
            if durations
            else None
        ),
        "average_sql_attempts": (
            round(sum(attempts) / len(attempts), 2)
            if attempts
            else None
        ),
        "answer_reviews_pending": total,
    }


def save_report(
    results: list[dict[str, Any]],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path, Path]:
    """Save detailed JSON, summary CSV, and answer-review CSV."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")
    json_path = directory / f"evaluation_v2_{timestamp}.json"
    csv_path = directory / f"evaluation_v2_{timestamp}.csv"
    review_path = directory / f"answer_review_{timestamp}.csv"

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "summary": build_summary(results),
        "cases": results,
    }

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        fieldnames = [
            "id",
            "category",
            "status",
            "semantic_result_match",
            "strict_result_match",
            "sql_attempts",
            "duration_ms",
            "question",
            "sql",
            "answer",
            "error",
        ]
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for result in results:
            writer.writerow(
                {
                    key: result.get(key)
                    for key in fieldnames
                }
            )

    with review_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        fieldnames = [
            "id",
            "question",
            "answer",
            "criteria",
            "answer_correct",
            "fully_supported",
            "no_unsupported_inference",
            "notes",
        ]
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for result in results:
            review = result["answer_review"]
            writer.writerow(
                {
                    "id": result["id"],
                    "question": result["question"],
                    "answer": result["answer"],
                    "criteria": " | ".join(
                        review["criteria"]
                    ),
                    "answer_correct": "",
                    "fully_supported": "",
                    "no_unsupported_inference": "",
                    "notes": "",
                }
            )

    return json_path, csv_path, review_path


def run_evaluation(
    *,
    cases_path: str | Path = DEFAULT_CASES_PATH,
    rules_path: str | Path = DEFAULT_RULES_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    limit: int | None = None,
    case_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Run selected cases and save evaluation version 2 reports."""
    cases = load_cases(cases_path)
    rules = load_comparison_rules(rules_path)

    if case_ids:
        cases = [
            case
            for case in cases
            if case["id"] in case_ids
        ]

    if limit is not None:
        if limit <= 0:
            raise ValueError(
                "limit must be greater than zero."
            )
        cases = cases[:limit]

    if not cases:
        raise ValueError(
            "No evaluation cases were selected."
        )

    missing_rules = [
        case["id"]
        for case in cases
        if case["id"] not in rules
    ]

    if missing_rules:
        raise ValueError(
            "Missing comparison rules for: "
            f"{missing_rules}"
        )

    results: list[dict[str, Any]] = []
    agent_log_path = (
        Path(output_dir)
        / "evaluation_v2_agent_runs.jsonl"
    )

    for index, case in enumerate(cases, start=1):
        print(
            f"[{index}/{len(cases)}] "
            f"{case['id']}: {case['question']}"
        )
        result = evaluate_case(
            case,
            rules[case["id"]],
            agent_log_path=agent_log_path,
        )
        results.append(result)

        print(
            "  status="
            f"{result['status']}, "
            "semantic_match="
            f"{result['semantic_result_match']}, "
            "strict_match="
            f"{result['strict_result_match']}"
        )

    json_path, csv_path, review_path = save_report(
        results,
        output_dir=output_dir,
    )
    summary = build_summary(results)

    print("\nEvaluation summary:")
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")
    print(f"Answer review template: {review_path}")

    return {
        "summary": summary,
        "results": results,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "review_path": str(review_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run semantic and strict evaluation "
            "against the database Agent."
        )
    )
    parser.add_argument(
        "--cases",
        default=str(DEFAULT_CASES_PATH),
    )
    parser.add_argument(
        "--rules",
        default=str(DEFAULT_RULES_PATH),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
    )

    args = parser.parse_args()

    run_evaluation(
        cases_path=args.cases,
        rules_path=args.rules,
        output_dir=args.output_dir,
        limit=args.limit,
        case_ids=(
            set(args.case_ids)
            if args.case_ids
            else None
        ),
    )


if __name__ == "__main__":
    main()
