from __future__ import annotations

import random
from datetime import date

import psycopg

from generate_sample_data import get_database_config


RANDOM_SEED = 44
LOW_CONFIDENCE_THRESHOLD = 0.40

CLASS_NAMES = [
    "vehicle",
    "small_vehicle",
    "construction_equipment",
    "person",
    "boat",
]

CLASS_WEIGHTS = [
    0.42,
    0.25,
    0.16,
    0.10,
    0.07,
]

BASE_CONFIDENCE = {
    "vehicle": 0.79,
    "small_vehicle": 0.52,
    "construction_equipment": 0.74,
    "person": 0.66,
    "boat": 0.71,
}

MODEL_CONFIDENCE_BONUS = {
    "v1": 0.00,
    "v2": 0.02,
    "v3": 0.04,
    "v4": 0.07,
    "v5": 0.08,
    "v6": 0.09,
}


def ensure_detections_are_empty(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FROM detections;")
        detection_count = cursor.fetchone()[0]

    if detection_count:
        raise RuntimeError(
            "detections already contains data. "
            "The script stopped to avoid duplicate rows."
        )


def load_models(connection) -> list[tuple]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT
                model_id,
                model_version,
                training_date
            FROM model_metrics
            ORDER BY training_date;
            """
        )
        models = cursor.fetchall()

    if not models:
        raise RuntimeError(
            "No model metrics were found."
        )

    return models


def load_successful_runs(connection) -> list[tuple]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT
                pr.run_id,
                pr.mission_id,
                pr.started_at,
                pr.output_images
            FROM pipeline_runs AS pr
            WHERE
                pr.status = 'success'
                AND pr.output_images > 0
            ORDER BY pr.run_id;
            """
        )
        runs = cursor.fetchall()

    if not runs:
        raise RuntimeError(
            "No successful pipeline runs were found."
        )

    return runs


def choose_model(
    run_date: date,
    models: list[tuple],
) -> tuple[int, str]:
    available_models = [
        model
        for model in models
        if model[2] <= run_date
    ]

    if not available_models:
        raise RuntimeError(
            f"No model was available on {run_date}."
        )

    model_id, model_version, _ = available_models[-1]

    return model_id, model_version


def clip_confidence(value: float) -> float:
    return round(
        min(max(value, 0.01), 0.99),
        4,
    )


def generate_confidence(
    class_name: str,
    model_version: str,
    penalty: float,
    rng: random.Random,
) -> float:
    value = rng.normalvariate(
        BASE_CONFIDENCE[class_name],
        0.12,
    )

    value += MODEL_CONFIDENCE_BONUS[model_version]
    value -= penalty

    return clip_confidence(value)


def generate_detections(
    runs: list[tuple],
    models: list[tuple],
) -> list[tuple]:
    rng = random.Random(RANDOM_SEED)

    mission_ids = sorted({
        run[1]
        for run in runs
    })

    special_missions = rng.sample(
        mission_ids,
        6,
    )

    high_count_mission_id = special_missions[0]
    high_ratio_mission_id = special_missions[1]
    other_challenging_ids = set(
        special_missions[2:]
    )

    protected_missions = {
        high_count_mission_id,
        high_ratio_mission_id,
        *other_challenging_ids,
    }

    normal_run_ids = [
        run[0]
        for run in runs
        if run[1] not in protected_missions
    ]

    zero_detection_run_ids = set(
        rng.sample(
            normal_run_ids,
            min(4, len(normal_run_ids)),
        )
    )

    rows = []

    for (
        run_id,
        mission_id,
        started_at,
        output_images,
    ) in runs:
        if run_id in zero_detection_run_ids:
            continue

        model_id, model_version = choose_model(
            started_at.date(),
            models,
        )

        if mission_id == high_count_mission_id:
            detection_count = rng.randint(210, 240)
            confidence_penalty = 0.18

        elif mission_id == high_ratio_mission_id:
            detection_count = rng.randint(85, 105)
            confidence_penalty = 0.30

        elif mission_id in other_challenging_ids:
            detection_count = rng.randint(130, 170)
            confidence_penalty = 0.14

        else:
            detection_count = rng.randint(85, 145)
            confidence_penalty = 0.00

        detection_count = min(
            detection_count,
            max(output_images, 1),
        )

        available_image_count = max(
            1,
            min(
                output_images,
                max(25, detection_count // 2),
            ),
        )

        for _ in range(detection_count):
            class_name = rng.choices(
                CLASS_NAMES,
                weights=CLASS_WEIGHTS,
                k=1,
            )[0]

            confidence = generate_confidence(
                class_name,
                model_version,
                confidence_penalty,
                rng,
            )

            image_index = rng.randint(
                1,
                available_image_count,
            )

            image_name = (
                f"mission_{mission_id:04d}_"
                f"run_{run_id:04d}_"
                f"image_{image_index:05d}.jpg"
            )

            rows.append(
                (
                    run_id,
                    model_id,
                    image_name,
                    class_name,
                    confidence,
                )
            )

    return rows


def insert_detections(
    connection,
    detections: list[tuple],
) -> None:
    with connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO detections (
                run_id,
                model_id,
                image_name,
                class_name,
                confidence
            )
            VALUES (%s, %s, %s, %s, %s);
            """,
            detections,
        )


def print_summary(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) FROM detections;"
        )
        total_detections = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT
                class_name,
                COUNT(*) AS detection_count,
                ROUND(AVG(confidence), 4) AS average_confidence,
                ROUND(
                    COUNT(*) FILTER (
                        WHERE confidence < %s
                    )::NUMERIC
                    / COUNT(*),
                    4
                ) AS low_confidence_rate
            FROM detections
            GROUP BY class_name
            ORDER BY average_confidence;
            """,
            (LOW_CONFIDENCE_THRESHOLD,),
        )
        class_summary = cursor.fetchall()

        cursor.execute(
            """
            SELECT
                pr.mission_id,
                COUNT(*) FILTER (
                    WHERE d.confidence < %s
                ) AS low_confidence_count,
                ROUND(
                    COUNT(*) FILTER (
                        WHERE d.confidence < %s
                    )::NUMERIC
                    / COUNT(*),
                    4
                ) AS low_confidence_rate
            FROM detections AS d
            JOIN pipeline_runs AS pr
                ON pr.run_id = d.run_id
            GROUP BY pr.mission_id
            HAVING COUNT(*) FILTER (
                WHERE d.confidence < %s
            ) > 0
            ORDER BY
                low_confidence_count DESC,
                low_confidence_rate DESC
            LIMIT 5;
            """,
            (
                LOW_CONFIDENCE_THRESHOLD,
                LOW_CONFIDENCE_THRESHOLD,
                LOW_CONFIDENCE_THRESHOLD,
            ),
        )
        top_missions = cursor.fetchall()

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM pipeline_runs AS pr
            WHERE
                pr.status = 'success'
                AND NOT EXISTS (
                    SELECT 1
                    FROM detections AS d
                    WHERE d.run_id = pr.run_id
                );
            """
        )
        runs_without_detections = cursor.fetchone()[0]

    print("Detection data generated successfully.")
    print(f"Total detections: {total_detections}")
    print(
        "Successful runs without detections: "
        f"{runs_without_detections}"
    )

    print("Class summary:")

    for (
        class_name,
        count,
        average_confidence,
        low_confidence_rate,
    ) in class_summary:
        print(
            f"  {class_name}: "
            f"count={count}, "
            f"average_confidence={average_confidence}, "
            f"low_confidence_rate={low_confidence_rate}"
        )

    print("Top missions by low-confidence count:")

    for (
        mission_id,
        low_count,
        low_rate,
    ) in top_missions:
        print(
            f"  mission {mission_id}: "
            f"count={low_count}, "
            f"rate={low_rate}"
        )


def main() -> None:
    try:
        with psycopg.connect(
            **get_database_config()
        ) as connection:
            ensure_detections_are_empty(connection)

            models = load_models(connection)
            runs = load_successful_runs(connection)

            detections = generate_detections(
                runs,
                models,
            )

            insert_detections(
                connection,
                detections,
            )

            print_summary(connection)

    except psycopg.Error as error:
        raise RuntimeError(
            f"Detection data generation failed: {error}"
        ) from error


if __name__ == "__main__":
    main()