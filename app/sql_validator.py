from __future__ import annotations

from sqlglot import exp, parse
from sqlglot.errors import ParseError


DEFAULT_MAX_ROWS = 100

ALLOWED_TABLES = {
    "flight_missions",
    "pipeline_runs",
    "model_metrics",
    "detections",
}


DISALLOWED_EXPRESSION_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Copy,
    exp.Grant,
    exp.Revoke,
    exp.Lock,
    exp.Into,
    exp.Use,
    exp.Set,
    exp.Execute,
    exp.Analyze,
    exp.Cache,
    exp.Uncache,
    exp.LoadData,
    exp.Attach,
    exp.Detach,
)


DISALLOWED_FUNCTIONS = {
    "dblink",
    "dblink_exec",
    "lo_export",
    "lo_import",
    "nextval",
    "pg_advisory_lock",
    "pg_advisory_xact_lock",
    "pg_cancel_backend",
    "pg_create_restore_point",
    "pg_logical_emit_message",
    "pg_ls_dir",
    "pg_notify",
    "pg_read_binary_file",
    "pg_read_file",
    "pg_reload_conf",
    "pg_rotate_logfile",
    "pg_sleep",
    "pg_stat_file",
    "pg_terminate_backend",
    "pg_try_advisory_lock",
    "pg_try_advisory_xact_lock",
    "set_config",
    "setval",
}


class SQLValidationError(ValueError):
    """Raised when a SQL query does not satisfy the safety rules."""


def _get_limit_value(expression: exp.Query) -> int | None:
    """
    Return the numeric LIMIT/FETCH value.

    If the query has no numeric limit, return None.
    """
    limit = expression.args.get("limit")

    if isinstance(limit, exp.Limit):
        value = limit.expression
    elif isinstance(limit, exp.Fetch):
        value = limit.args.get("count")
    else:
        return None

    if not isinstance(value, exp.Literal):
        return None

    if not value.is_int:
        return None

    return int(value.this)


def _validate_tables(expression: exp.Query) -> None:
    """
    Allow only the four project tables.

    CTE aliases such as `latest_date` are allowed because they are
    temporary query results, not physical database tables.
    """
    cte_names = {
        cte.alias_or_name.lower()
        for cte in expression.find_all(exp.CTE)
        if cte.alias_or_name
    }

    for table in expression.find_all(exp.Table):
        table_name = table.name.lower()
        schema_name = table.db.lower() if table.db else ""

        if table.catalog:
            raise SQLValidationError(
                "Cross-database table references are not allowed."
            )

        if table_name in cte_names and not schema_name:
            continue

        if schema_name and schema_name != "public":
            raise SQLValidationError(
                "Only tables in the public schema are allowed."
            )

        if table_name not in ALLOWED_TABLES:
            raise SQLValidationError(
                f"Table '{table.name}' is not available to the agent."
            )


def _validate_functions(expression: exp.Query) -> None:
    """
    Reject PostgreSQL functions that can wait, alter session state,
    inspect server files, control processes, or create side effects.
    """
    for function in expression.find_all(exp.Anonymous):
        function_name = function.name.lower()

        if function_name in DISALLOWED_FUNCTIONS:
            raise SQLValidationError(
                f"Function '{function.name}' is not allowed."
            )


def validate_and_prepare_sql(
    query: str,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> str:
    """
    Validate a SQL query and return normalized PostgreSQL SQL.

    Rules:
    - Query cannot be empty.
    - Exactly one statement is allowed.
    - The top-level statement must be a query.
    - DML, DDL, locking and administrative operations are rejected.
    - Only approved project tables are allowed.
    - Selected risky PostgreSQL functions are rejected.
    - A maximum result limit is enforced.
    """
    if not isinstance(query, str) or not query.strip():
        raise SQLValidationError(
            "SQL query cannot be empty."
        )

    if max_rows <= 0:
        raise ValueError(
            "max_rows must be greater than zero."
        )

    try:
        statements = parse(
            query,
            read="postgres",
        )
    except ParseError as error:
        raise SQLValidationError(
            f"SQL could not be parsed: {error}"
        ) from error

    statements = [
        statement
        for statement in statements
        if statement is not None
    ]

    if len(statements) != 1:
        raise SQLValidationError(
            "Exactly one SQL statement is allowed."
        )

    expression = statements[0]

    if not isinstance(expression, exp.Query):
        raise SQLValidationError(
            "Only SELECT queries are allowed."
        )

    disallowed_node = next(
        (
            node
            for node in expression.walk()
            if isinstance(
                node,
                DISALLOWED_EXPRESSION_TYPES,
            )
        ),
        None,
    )

    if disallowed_node is not None:
        operation_name = type(
            disallowed_node
        ).__name__

        raise SQLValidationError(
            f"SQL operation '{operation_name}' "
            "is not allowed."
        )

    _validate_tables(expression)
    _validate_functions(expression)

    current_limit = _get_limit_value(expression)

    if (
        current_limit is None
        or current_limit > max_rows
    ):
        expression = expression.limit(max_rows)

    return expression.sql(
        dialect="postgres"
    )