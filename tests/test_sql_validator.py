import pytest

from app.sql_validator import (
    SQLValidationError,
    validate_and_prepare_sql,
)


def test_valid_select_gets_default_limit() -> None:
    query = "SELECT * FROM flight_missions"

    prepared = validate_and_prepare_sql(query)

    assert prepared == (
        "SELECT * FROM flight_missions LIMIT 100"
    )


def test_existing_smaller_limit_is_preserved() -> None:
    query = """
        SELECT *
        FROM detections
        LIMIT 20
    """

    prepared = validate_and_prepare_sql(query)

    assert prepared.endswith("LIMIT 20")


def test_existing_large_limit_is_reduced() -> None:
    query = """
        SELECT *
        FROM detections
        LIMIT 1000
    """

    prepared = validate_and_prepare_sql(
        query,
        max_rows=100,
    )

    assert prepared.endswith("LIMIT 100")


def test_valid_cte_query_is_allowed() -> None:
    query = """
        WITH latest_date AS (
            SELECT MAX(mission_date) AS value
            FROM flight_missions
        )
        SELECT region, COUNT(*) AS mission_count
        FROM flight_missions
        CROSS JOIN latest_date
        GROUP BY region
    """

    prepared = validate_and_prepare_sql(query)

    assert "WITH latest_date AS" in prepared
    assert prepared.endswith("LIMIT 100")


@pytest.mark.parametrize(
    "query",
    [
        (
            "INSERT INTO flight_missions "
            "(mission_date, region, video_count, "
            "total_video_duration_minutes) "
            "VALUES ('2026-01-01', 'East Zone', 1, 10)"
        ),
        "UPDATE flight_missions SET region = 'X'",
        "DELETE FROM flight_missions",
        "DROP TABLE flight_missions",
        "ALTER TABLE flight_missions ADD COLUMN x INTEGER",
        "TRUNCATE TABLE flight_missions",
        "CREATE TABLE test_table (id INTEGER)",
    ],
)
def test_write_and_ddl_queries_are_rejected(
    query: str,
) -> None:
    with pytest.raises(
        SQLValidationError,
    ):
        validate_and_prepare_sql(query)


def test_multiple_statements_are_rejected() -> None:
    query = """
        SELECT * FROM flight_missions;
        DELETE FROM flight_missions;
    """

    with pytest.raises(
        SQLValidationError,
        match="Exactly one SQL statement",
    ):
        validate_and_prepare_sql(query)


def test_data_modifying_cte_is_rejected() -> None:
    query = """
        WITH deleted_rows AS (
            DELETE FROM flight_missions
            RETURNING *
        )
        SELECT *
        FROM deleted_rows
    """

    with pytest.raises(
        SQLValidationError,
        match="Delete",
    ):
        validate_and_prepare_sql(query)


def test_unknown_table_is_rejected() -> None:
    query = "SELECT * FROM private_customer_data"

    with pytest.raises(
        SQLValidationError,
        match="not available",
    ):
        validate_and_prepare_sql(query)


def test_non_public_schema_is_rejected() -> None:
    query = "SELECT * FROM pg_catalog.pg_roles"

    with pytest.raises(
        SQLValidationError,
        match="public schema",
    ):
        validate_and_prepare_sql(query)


def test_select_for_update_is_rejected() -> None:
    query = """
        SELECT *
        FROM flight_missions
        FOR UPDATE
    """

    with pytest.raises(
        SQLValidationError,
        match="Lock",
    ):
        validate_and_prepare_sql(query)


def test_risky_function_is_rejected() -> None:
    query = "SELECT pg_sleep(10)"

    with pytest.raises(
        SQLValidationError,
        match="pg_sleep",
    ):
        validate_and_prepare_sql(query)


def test_empty_query_is_rejected() -> None:
    with pytest.raises(
        SQLValidationError,
        match="cannot be empty",
    ):
        validate_and_prepare_sql("")


def test_invalid_max_rows_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        validate_and_prepare_sql(
            "SELECT * FROM flight_missions",
            max_rows=0,
        )