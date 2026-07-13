import pytest

from app.sql_validator import SQLValidationError
from app.tools import SQLExecutionError, run_sql


def test_run_sql_returns_model_with_highest_map50() -> None:
    result = run_sql(
        """
        SELECT model_version, map50
        FROM model_metrics
        ORDER BY map50 DESC
        LIMIT 1
        """
    )

    assert result["columns"] == [
        "model_version",
        "map50",
    ]

    assert result["row_count"] == 1
    assert result["rows"][0][0] == "v4"
    assert result["rows"][0][1] == pytest.approx(0.9180)


def test_run_sql_adds_default_limit() -> None:
    result = run_sql(
        """
        SELECT detection_id
        FROM detections
        ORDER BY detection_id
        """
    )

    assert result["row_count"] == 100
    assert result["max_rows"] == 100
    assert result["sql"].endswith("LIMIT 100")


def test_run_sql_preserves_smaller_limit() -> None:
    result = run_sql(
        """
        SELECT mission_id
        FROM flight_missions
        ORDER BY mission_id
        LIMIT 3
        """
    )

    assert result["row_count"] == 3
    assert result["sql"].endswith("LIMIT 3")


def test_run_sql_supports_empty_results() -> None:
    result = run_sql(
        """
        SELECT mission_id, region
        FROM flight_missions
        WHERE mission_date > DATE '2030-01-01'
        """
    )

    assert result["columns"] == [
        "mission_id",
        "region",
    ]

    assert result["rows"] == []
    assert result["row_count"] == 0


from datetime import date


def test_run_sql_converts_dates_to_strings() -> None:
    result = run_sql(
        """
        SELECT mission_date
        FROM flight_missions
        ORDER BY mission_date
        LIMIT 1
        """
    )

    mission_date = result["rows"][0][0]

    assert isinstance(mission_date, str)

    # Confirms that the returned string is a valid ISO date.
    parsed_date = date.fromisoformat(mission_date)
    assert isinstance(parsed_date, date)


def test_run_sql_rejects_write_query() -> None:
    with pytest.raises(SQLValidationError):
        run_sql(
            "DELETE FROM flight_missions"
        )


def test_run_sql_reports_database_error() -> None:
    with pytest.raises(
        SQLExecutionError,
        match="does_not_exist",
    ):
        run_sql(
            """
            SELECT does_not_exist
            FROM flight_missions
            """
        )
