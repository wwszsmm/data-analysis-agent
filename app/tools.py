from __future__ import annotations

from datetime import date, datetime, time
from decimal import Decimal
from typing import Any
from uuid import UUID

import psycopg

from app.database import get_database_config
from app.sql_validator import (
    DEFAULT_MAX_ROWS,
    validate_and_prepare_sql,
)


QUERY_TIMEOUT_MS = 5_000


class SQLExecutionError(RuntimeError):
    """Raised when a validated SQL query cannot be executed."""


def _make_json_safe(value: Any) -> Any:
    """Convert common PostgreSQL values into JSON-compatible values."""
    if isinstance(value, Decimal):
        return float(value)

    if isinstance(value, (datetime, date, time)):
        return value.isoformat()

    if isinstance(value, UUID):
        return str(value)

    return value


def run_sql(
    query: str,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """
    Validate and execute one read-only SQL query.

    The function:
    - validates SQL before opening a database connection;
    - uses the read-only database account;
    - enforces a five-second query timeout;
    - limits the maximum number of returned rows;
    - returns structured, JSON-compatible data.
    """
    prepared_sql = validate_and_prepare_sql(
        query,
        max_rows=max_rows,
    )

    try:
        with psycopg.connect(
            **get_database_config()
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SET TRANSACTION READ ONLY;"
                )

                cursor.execute(
                    """
                    SELECT set_config(
                        'statement_timeout',
                        %s,
                        true
                    );
                    """,
                    (f"{QUERY_TIMEOUT_MS}ms",),
                )

                cursor.execute(prepared_sql)

                if cursor.description is None:
                    raise SQLExecutionError(
                        "The query did not return a result set."
                    )

                columns = [
                    column.name
                    for column in cursor.description
                ]

                raw_rows = cursor.fetchall()

    except psycopg.errors.QueryCanceled as error:
        raise SQLExecutionError(
            "The query exceeded the five-second timeout."
        ) from error

    except psycopg.Error as error:
        message = (
            error.diag.message_primary
            if error.diag
            and error.diag.message_primary
            else str(error)
        )

        raise SQLExecutionError(
            f"SQL execution failed: {message}"
        ) from error

    rows = [
        [
            _make_json_safe(value)
            for value in row
        ]
        for row in raw_rows
    ]

    return {
        "sql": prepared_sql,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "max_rows": max_rows,
    }
