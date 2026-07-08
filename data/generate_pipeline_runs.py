from __future__ import annotations

import random
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal

import psycopg

from generate_sample_data import get_database_config


RANDOM_SEED = 43

FAILED_MISSION_COUNT = 18
TUNING_RERUN_COUNT = 12

DUPLICATE_RATE_RANGES = {
    "North Zone": (0.12, 0.24),
    "South Zone": (0.28, 0.42),
    "East Zone": (0.10, 0.22),
    "West Zone": (0.08, 0.20),
}

FAILURE_ERRORS = {
    "video_copy": "Source video copy failed",
    "frame_extraction": "Video decoding failed during frame extraction",
    "image_gather": "Image gathering process was interrupted",
    "deduplication": "Feature extraction failed during deduplication",
    "image_validation": "Image validation process was interrupted",
}


def calculate_extracted_images(
    mission_date,
    video_duration: Decimal,
    rng: random.Random,
) -> int:
    month_index = (
        (mission_date.year - 2025) * 12
        + mission_date.month
        - 7
    )

    growth_factor = 1 + max(month_index, 0) * 0.02

    extracted_images = int(
        float(video_duration)
        * rng.uniform(35, 55)
        * growth_factor
    )

    return max(extracted_images, 100)


def create_start_time(
    mission_date,
    rng: random.Random,
) -> datetime:
    start_clock = time(
        hour=rng.randint(8, 17),
        minute=rng.choice([0, 15, 30, 45]),
        tzinfo=timezone.utc,
    )

    return datetime.combine(
        mission_date,
        start_clock,
    ) + timedelta(days=rng.randint(1, 4))


def create_successful_run(
    mission,
    started_at: datetime,
    rng: random.Random,
    forced_duplicate_rate: float | None = None,
) -> tuple:
    (
        mission_id,
        mission_date,
        region,
        video_duration,
    ) = mission

    extracted_images = calculate_extracted_images(
        mission_date,
        video_duration,
        rng,
    )

    if forced_duplicate_rate is None:
        low_rate, high_rate = DUPLICATE_RATE_RANGES[region]
        duplicate_rate = rng.uniform(low_rate, high_rate)
    else:
        duplicate_rate = forced_duplicate_rate

    invalid_rate = rng.uniform(0.002, 0.025)

    duplicate_images_removed = int(
        extracted_images * duplicate_rate
    )

    invalid_images_removed = int(
        extracted_images * invalid_rate
    )

    output_images = (
        extracted_images
        - duplicate_images_removed
        - invalid_images_removed
    )

    processing_minutes = max(
        5,
        int(extracted_images * rng.uniform(0.002, 0.006)),
    )

    finished_at = started_at + timedelta(
        minutes=processing_minutes
    )

    return (
        mission_id,
        started_at,
        finished_at,
        extracted_images,
        duplicate_images_removed,
        invalid_images_removed,
        output_images,
        "success",
        None,
        None,
    )


def create_failed_run(
    mission,
    started_at: datetime,
    rng: random.Random,
) -> tuple:
    (
        mission_id,
        mission_date,
        region,
        video_duration,
    ) = mission

    failure_stage = rng.choice(
        list(FAILURE_ERRORS)
    )

    expected_images = calculate_extracted_images(
        mission_date,
        video_duration,
        rng,
    )

    duplicate_images_removed = 0
    invalid_images_removed = 0
    output_images = 0

    if failure_stage == "video_copy":
        extracted_images = 0

    elif failure_stage == "frame_extraction":
        extracted_images = int(
            expected_images * rng.uniform(0.15, 0.55)
        )

    elif failure_stage == "image_gather":
        extracted_images = expected_images

    elif failure_stage == "deduplication":
        extracted_images = expected_images

        low_rate, high_rate = DUPLICATE_RATE_RANGES[region]

        duplicate_images_removed = int(
            extracted_images
            * rng.uniform(low_rate, high_rate)
            * rng.uniform(0.25, 0.70)
        )

    else:
        extracted_images = expected_images

        low_rate, high_rate = DUPLICATE_RATE_RANGES[region]

        duplicate_images_removed = int(
            extracted_images
            * rng.uniform(low_rate, high_rate)
        )

        invalid_images_removed = int(
            extracted_images
            * rng.uniform(0.001, 0.010)
        )

    finished_at = started_at + timedelta(
        minutes=rng.randint(5, 45)
    )

    return (
        mission_id,
        started_at,
        finished_at,
        extracted_images,
        duplicate_images_removed,
        invalid_images_removed,
        output_images,
        "failed",
        failure_stage,
        FAILURE_ERRORS[failure_stage],
    )


def load_missions(connection) -> list[tuple]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT
                mission_id,
                mission_date,
                region,
                total_video_duration_minutes
            FROM flight_missions
            ORDER BY mission_id;
            """
        )

        missions = cursor.fetchall()

    if len(missions) != 120:
        raise RuntimeError(
            "Expected 120 flight missions before generating "
            f"pipeline runs, but found {len(missions)}."
        )

    return missions


def ensure_pipeline_runs_are_empty(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) FROM pipeline_runs;"
        )
        run_count = cursor.fetchone()[0]

    if run_count:
        raise RuntimeError(
            "pipeline_runs already contains data. "
            "The script stopped to avoid duplicate rows."
        )


def generate_pipeline_runs(
    missions: list[tuple],
) -> list[tuple]:
    rng = random.Random(RANDOM_SEED)

    mission_ids = [
        mission[0]
        for mission in missions
    ]

    failed_mission_ids = set(
        rng.sample(
            mission_ids,
            FAILED_MISSION_COUNT,
        )
    )

    remaining_ids = [
        mission_id
        for mission_id in mission_ids
        if mission_id not in failed_mission_ids
    ]

    tuning_rerun_ids = set(
        rng.sample(
            remaining_ids,
            TUNING_RERUN_COUNT,
        )
    )

    anomaly_mission_id = next(
        mission[0]
        for mission in missions
        if (
            mission[2] == "South Zone"
            and mission[0] not in failed_mission_ids
        )
    )

    runs = []

    for mission in missions:
        mission_id = mission[0]

        first_start = create_start_time(
            mission[1],
            rng,
        )

        if mission_id in failed_mission_ids:
            failed_run = create_failed_run(
                mission,
                first_start,
                rng,
            )

            runs.append(failed_run)

            retry_start = failed_run[2] + timedelta(
                days=rng.randint(1, 3)
            )

            runs.append(
                create_successful_run(
                    mission,
                    retry_start,
                    rng,
                )
            )

            continue

        forced_rate = (
            0.48
            if mission_id == anomaly_mission_id
            else None
        )

        first_run = create_successful_run(
            mission,
            first_start,
            rng,
            forced_duplicate_rate=forced_rate,
        )

        runs.append(first_run)

        if mission_id in tuning_rerun_ids:
            rerun_start = first_run[2] + timedelta(
                days=rng.randint(1, 3)
            )

            runs.append(
                create_successful_run(
                    mission,
                    rerun_start,
                    rng,
                )
            )

    return sorted(
        runs,
        key=lambda row: row[1],
    )


def insert_pipeline_runs(
    connection,
    runs: list[tuple],
) -> None:
    with connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO pipeline_runs (
                mission_id,
                started_at,
                finished_at,
                extracted_images,
                duplicate_images_removed,
                invalid_images_removed,
                output_images,
                status,
                failure_stage,
                error_message
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s
            );
            """,
            runs,
        )


def print_summary(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_runs,
                COUNT(*) FILTER (
                    WHERE status = 'success'
                ) AS successful_runs,
                COUNT(*) FILTER (
                    WHERE status = 'failed'
                ) AS failed_runs
            FROM pipeline_runs;
            """
        )

        total, successful, failed = cursor.fetchone()

        cursor.execute(
            """
            SELECT
                fm.region,
                ROUND(
                    AVG(
                        pr.duplicate_images_removed::NUMERIC
                        / NULLIF(pr.extracted_images, 0)
                    ),
                    4
                ) AS average_duplicate_rate
            FROM pipeline_runs AS pr
            JOIN flight_missions AS fm
                ON fm.mission_id = pr.mission_id
            WHERE
                pr.status = 'success'
                AND pr.extracted_images > 0
            GROUP BY fm.region
            ORDER BY average_duplicate_rate DESC;
            """
        )

        regional_rates = cursor.fetchall()

        cursor.execute(
            """
            SELECT
                pr.run_id,
                fm.region,
                ROUND(
                    pr.duplicate_images_removed::NUMERIC
                    / NULLIF(pr.extracted_images, 0),
                    4
                ) AS duplicate_rate
            FROM pipeline_runs AS pr
            JOIN flight_missions AS fm
                ON fm.mission_id = pr.mission_id
            WHERE
                pr.status = 'success'
                AND pr.extracted_images > 0
            ORDER BY duplicate_rate DESC
            LIMIT 1;
            """
        )

        highest_duplicate_run = cursor.fetchone()

    print("Pipeline run data generated successfully.")
    print(f"Total runs: {total}")
    print(f"Successful runs: {successful}")
    print(f"Failed runs: {failed}")

    print("Average duplicate rate by region:")

    for region, rate in regional_rates:
        print(f"  {region}: {rate}")

    print(
        "Highest duplicate-rate run: "
        f"run {highest_duplicate_run[0]}, "
        f"{highest_duplicate_run[1]}, "
        f"{highest_duplicate_run[2]}"
    )


def main() -> None:
    try:
        with psycopg.connect(
            **get_database_config()
        ) as connection:
            ensure_pipeline_runs_are_empty(connection)

            missions = load_missions(connection)
            runs = generate_pipeline_runs(missions)

            insert_pipeline_runs(
                connection,
                runs,
            )

            print_summary(connection)

    except psycopg.Error as error:
        raise RuntimeError(
            f"Pipeline data generation failed: {error}"
        ) from error


if __name__ == "__main__":
    main()