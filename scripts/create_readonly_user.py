from __future__ import annotations

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"


def load_required_settings() -> dict[str, str | int]:
    load_dotenv(ENV_FILE, override=True)

    required_variables = [
        "POSTGRES_DB",
        "POSTGRES_ADMIN_USER",
        "POSTGRES_ADMIN_PASSWORD",
        "POSTGRES_READONLY_USER",
        "POSTGRES_READONLY_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
    ]

    missing_variables = [
        variable
        for variable in required_variables
        if not os.getenv(variable)
    ]

    if missing_variables:
        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing_variables)
        )

    return {
        "database": os.environ["POSTGRES_DB"],
        "admin_user": os.environ["POSTGRES_ADMIN_USER"],
        "admin_password": os.environ["POSTGRES_ADMIN_PASSWORD"],
        "readonly_user": os.environ["POSTGRES_READONLY_USER"],
        "readonly_password": os.environ[
            "POSTGRES_READONLY_PASSWORD"
        ],
        "host": os.environ["POSTGRES_HOST"],
        "port": int(os.environ["POSTGRES_PORT"]),
    }


def create_readonly_user(
    settings: dict[str, str | int],
) -> None:
    admin_config = {
        "dbname": settings["database"],
        "user": settings["admin_user"],
        "password": settings["admin_password"],
        "host": settings["host"],
        "port": settings["port"],
    }

    database = str(settings["database"])
    admin_user = str(settings["admin_user"])
    readonly_user = str(settings["readonly_user"])
    readonly_password = str(settings["readonly_password"])

    with psycopg.connect(**admin_config) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM pg_roles
                    WHERE rolname = %s
                );
                """,
                (readonly_user,),
            )

            row = cursor.fetchone()

            if row is None:
                raise RuntimeError(
                    "PostgreSQL did not return the role lookup result."
                )

            user_exists = row[0]

            if user_exists:
                cursor.execute(
                    sql.SQL(
                        "ALTER ROLE {} WITH LOGIN PASSWORD {}"
                    ).format(
                        sql.Identifier(readonly_user),
                        sql.Literal(readonly_password),
                    )
                )
            else:
                cursor.execute(
                    sql.SQL(
                        "CREATE ROLE {} WITH LOGIN PASSWORD {}"
                    ).format(
                        sql.Identifier(readonly_user),
                        sql.Literal(readonly_password),
                    )
                )

            cursor.execute(
                sql.SQL(
                    "ALTER ROLE {} "
                    "SET default_transaction_read_only = on"
                ).format(
                    sql.Identifier(readonly_user)
                )
            )

            cursor.execute(
                sql.SQL(
                    "ALTER ROLE {} "
                    "SET statement_timeout = '5s'"
                ).format(
                    sql.Identifier(readonly_user)
                )
            )

            cursor.execute(
                sql.SQL(
                    "GRANT CONNECT ON DATABASE {} TO {}"
                ).format(
                    sql.Identifier(database),
                    sql.Identifier(readonly_user),
                )
            )

            cursor.execute(
                sql.SQL(
                    "GRANT USAGE ON SCHEMA public TO {}"
                ).format(
                    sql.Identifier(readonly_user)
                )
            )

            cursor.execute(
                sql.SQL(
                    "GRANT SELECT ON ALL TABLES "
                    "IN SCHEMA public TO {}"
                ).format(
                    sql.Identifier(readonly_user)
                )
            )

            cursor.execute(
                sql.SQL(
                    "ALTER DEFAULT PRIVILEGES "
                    "FOR ROLE {} "
                    "IN SCHEMA public "
                    "GRANT SELECT ON TABLES TO {}"
                ).format(
                    sql.Identifier(admin_user),
                    sql.Identifier(readonly_user),
                )
            )


def verify_readonly_user(
    settings: dict[str, str | int],
) -> None:
    readonly_config = {
        "dbname": settings["database"],
        "user": settings["readonly_user"],
        "password": settings["readonly_password"],
        "host": settings["host"],
        "port": settings["port"],
    }

    with psycopg.connect(**readonly_config) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) FROM flight_missions;"
            )

            row = cursor.fetchone()

            if row is None:
                raise RuntimeError(
                    "PostgreSQL did not return the mission count."
                )

            mission_count = row[0]

    print(
        "Read-only SELECT succeeded: "
        f"flight_missions has {mission_count} rows."
    )

    try:
        with psycopg.connect(**readonly_config) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM flight_missions WHERE FALSE;"
                )

    except psycopg.Error as error:
        print(
            "Write operation was correctly rejected: "
            f"{error.__class__.__name__}"
        )
        return

    raise RuntimeError(
        "Safety check failed: the read-only user "
        "was unexpectedly able to execute DELETE."
    )


def main() -> None:
    settings = load_required_settings()

    create_readonly_user(settings)
    verify_readonly_user(settings)

    print("Read-only database user is ready.")


if __name__ == "__main__":
    main()