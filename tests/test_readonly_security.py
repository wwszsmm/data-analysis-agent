import psycopg

from app.database import get_database_config


def test_readonly_account_rejects_direct_delete() -> None:
    """
    Confirm that PostgreSQL still blocks writes even if code bypasses
    the SQL validator and connects directly with the agent account.
    """
    connection = psycopg.connect(**get_database_config())

    try:
        with connection.cursor() as cursor:
            cursor.execute("SHOW transaction_read_only;")
            transaction_read_only = cursor.fetchone()[0]

            assert transaction_read_only == "on"

            try:
                cursor.execute(
                    "DELETE FROM flight_missions WHERE FALSE;"
                )
            except psycopg.Error:
                connection.rollback()
            else:
                raise AssertionError(
                    "The read-only database account unexpectedly "
                    "allowed a DELETE statement."
                )
    finally:
        connection.close()
