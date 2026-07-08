from __future__ import annotations

import calendar
import os
import random
from datetime import date
from pathlib import Path

import psycopg
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEED = 42
MODEL_NAME = "uav-multiclass-detector"

MONTHLY_REGION_COUNTS = [
    {"North Zone": 2, "South Zone": 2, "East Zone": 2, "West Zone": 1},
    {"North Zone": 2, "South Zone": 2, "East Zone": 2, "West Zone": 2},
    {"North Zone": 2, "South Zone": 2, "East Zone": 2, "West Zone": 2},
    {"North Zone": 3, "South Zone": 2, "East Zone": 2, "West Zone": 2},
    {"North Zone": 2, "South Zone": 3, "East Zone": 2, "West Zone": 2},
    {"North Zone": 3, "South Zone": 2, "East Zone": 3, "West Zone": 2},
    {"North Zone": 2, "South Zone": 3, "East Zone": 3, "West Zone": 2},
    {"North Zone": 3, "South Zone": 3, "East Zone": 2, "West Zone": 2},
    {"North Zone": 3, "South Zone": 3, "East Zone": 3, "West Zone": 2},
    {"North Zone": 2, "South Zone": 2, "East Zone": 6, "West Zone": 2},
    {"North Zone": 2, "South Zone": 2, "East Zone": 7, "West Zone": 2},
    {"North Zone": 2, "South Zone": 2, "East Zone": 7, "West Zone": 2},
]

MODEL_DATA = [
    ("v1", date(2025, 7, 1), 0.7810, 0.7420, 0.8040, 0.6210),
    ("v2", date(2025, 9, 15), 0.8120, 0.7740, 0.8360, 0.6580),
    ("v3", date(2025, 11, 20), 0.8460, 0.8090, 0.8720, 0.7140),
    ("v4", date(2026, 1, 15), 0.8890, 0.8510, 0.9180, 0.7690),
    ("v5", date(2026, 3, 10), 0.8810, 0.8670, 0.9070, 0.7910),
    ("v6", date(2026, 5, 5), 0.8940, 0.8620, 0.9110, 0.7830),
]


def get_database_config() -> dict:
    load_dotenv(PROJECT_ROOT / ".env", override=True)

    required = [
        "POSTGRES_DB",
        "POSTGRES_ADMIN_USER",
        "POSTGRES_ADMIN_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
    ]

    missing = [
        name
        for name in required
        if not os.getenv(name)
    ]

    if missing:
        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
        )

    return {
        "dbname": os.environ["POSTGRES_DB"],
        "user": os.environ["POSTGRES_ADMIN_USER"],
        "password": os.environ["POSTGRES_ADMIN_PASSWORD"],
        "host": os.environ["POSTGRES_HOST"],
        "port": int(os.environ["POSTGRES_PORT"]),
    }


def generate_missions() -> list[tuple]:
    rng = random.Random(RANDOM_SEED)

    missions = []
    year = 2025
    month = 7

    for region_counts in MONTHLY_REGION_COUNTS:
        regions = [
            region
            for region, count in region_counts.items()
            for _ in range(count)
        ]

        rng.shuffle(regions)

        last_day = calendar.monthrange(year, month)[1]

        for index, region in enumerate(regions):
            day = rng.randint(1, last_day)

            # 保证数据库中的最新日期为 2026-06-30
            if (
                year == 2026
                and month == 6
                and index == len(regions) - 1
            ):
                day = 30

            video_count = rng.randint(3, 12)

            duration = round(
                video_count
                * rng.uniform(6.0, 11.5)
                * rng.uniform(0.90, 1.10),
                2,
            )

            missions.append(
                (
                    date(year, month, day),
                    region,
                    video_count,
                    duration,
                )
            )

        month += 1

        if month == 13:
            year += 1
            month = 1

    return sorted(
        missions,
        key=lambda row: row[0],
    )


def ensure_tables_are_empty(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM flight_missions),
                (SELECT COUNT(*) FROM model_metrics);
            """
        )

        mission_count, model_count = cursor.fetchone()

    if mission_count or model_count:
        raise RuntimeError(
            "flight_missions or model_metrics already contains data. "
            "The script stopped to avoid duplicate rows."
        )


def insert_data(connection) -> None:
    model_rows = [
        (MODEL_NAME, *model_data)
        for model_data in MODEL_DATA
    ]

    with connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO flight_missions (
                mission_date,
                region,
                video_count,
                total_video_duration_minutes
            )
            VALUES (%s, %s, %s, %s);
            """,
            generate_missions(),
        )

        cursor.executemany(
            """
            INSERT INTO model_metrics (
                model_name,
                model_version,
                training_date,
                precision,
                recall,
                map50,
                map50_95
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s);
            """,
            model_rows,
        )


def print_summary(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) FROM flight_missions;"
        )
        mission_count = cursor.fetchone()[0]

        cursor.execute(
            "SELECT COUNT(*) FROM model_metrics;"
        )
        model_count = cursor.fetchone()[0]

        cursor.execute(
            """
            WITH latest_date AS (
                SELECT MAX(mission_date) AS value
                FROM flight_missions
            )
            SELECT
                region,
                COUNT(*) AS mission_count
            FROM flight_missions, latest_date
            WHERE mission_date >=
                DATE_TRUNC('month', latest_date.value)
                - INTERVAL '2 months'
            GROUP BY region
            ORDER BY mission_count DESC, region;
            """
        )
        recent_counts = cursor.fetchall()

        cursor.execute(
            """
            SELECT model_version, map50
            FROM model_metrics
            ORDER BY map50 DESC
            LIMIT 1;
            """
        )
        best_map50 = cursor.fetchone()

        cursor.execute(
            """
            SELECT model_version, map50_95
            FROM model_metrics
            ORDER BY map50_95 DESC
            LIMIT 1;
            """
        )
        best_map50_95 = cursor.fetchone()

    print("Sample base data generated successfully.")
    print(f"flight_missions: {mission_count} rows")
    print(f"model_metrics: {model_count} rows")
    print("Latest three calendar months:")

    for region, count in recent_counts:
        print(f"  {region}: {count}")

    print(
        f"Highest mAP50: "
        f"{best_map50[0]} ({best_map50[1]})"
    )

    print(
        f"Highest mAP50-95: "
        f"{best_map50_95[0]} ({best_map50_95[1]})"
    )


def main() -> None:
    try:
        with psycopg.connect(
            **get_database_config()
        ) as connection:
            ensure_tables_are_empty(connection)
            insert_data(connection)
            print_summary(connection)

    except psycopg.Error as error:
        raise RuntimeError(
            f"Sample data generation failed: {error}"
        ) from error


if __name__ == "__main__":
    main()