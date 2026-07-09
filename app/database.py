from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"


TABLE_DESCRIPTIONS = {
    "flight_missions": (
        "Stores UAV flight missions and summary information "
        "about the videos recorded during each mission."
    ),
    "pipeline_runs": (
        "Stores each execution of the video-to-image processing pipeline."
    ),
    "model_metrics": (
        "Stores evaluation metrics for each model version."
    ),
    "detections": (
        "Stores individual model predictions generated from processed images."
    ),
}


COLUMN_DESCRIPTIONS = {
    "flight_missions": {
        "mission_id": "Unique identifier for a flight mission.",
        "mission_date": "Date when the flight mission was conducted.",
        "region": "Anonymous region where the mission took place.",
        "video_count": "Number of videos recorded during the mission.",
        "total_video_duration_minutes": (
            "Combined duration of all mission videos in minutes."
        ),
    },
    "pipeline_runs": {
        "run_id": "Unique identifier for a pipeline run.",
        "mission_id": "Flight mission whose videos were processed.",
        "started_at": "Time when the pipeline run started.",
        "finished_at": "Time when the pipeline run finished.",
        "extracted_images": (
            "Number of images extracted from mission videos."
        ),
        "duplicate_images_removed": (
            "Number of duplicate or highly similar images removed."
        ),
        "invalid_images_removed": (
            "Number of corrupted or invalid images removed."
        ),
        "output_images": (
            "Number of usable images remaining after processing."
        ),
        "status": "Final run status: success or failed.",
        "failure_stage": (
            "Pipeline stage where a failed run stopped."
        ),
        "error_message": (
            "General error description for a failed run."
        ),
    },
    "model_metrics": {
        "model_id": "Unique identifier for a model version.",
        "model_name": "Name of the model series.",
        "model_version": "Version label of the model.",
        "training_date": "Date when the model version was trained.",
        "precision": "Model precision measured from 0 to 1.",
        "recall": "Model recall measured from 0 to 1.",
        "map50": "Mean average precision at IoU 0.50.",
        "map50_95": (
            "Mean average precision averaged from IoU 0.50 to 0.95."
        ),
    },
    "detections": {
        "detection_id": "Unique identifier for one predicted object.",
        "run_id": (
            "Pipeline run that produced the processed image."
        ),
        "model_id": "Model version used for the prediction.",
        "image_name": "Synthetic identifier of the processed image.",
        "class_name": "Predicted object category.",
        "confidence": (
            "Prediction confidence score measured from 0 to 1."
        ),
    },
}


def get_database_config() -> dict[str, str | int]:
    load_dotenv(ENV_FILE, override=True)

    required_variables = [
        "POSTGRES_DB",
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
        "dbname": os.environ["POSTGRES_DB"],
        "user": os.environ["POSTGRES_READONLY_USER"],
        "password": os.environ["POSTGRES_READONLY_PASSWORD"],
        "host": os.environ["POSTGRES_HOST"],
        "port": int(os.environ["POSTGRES_PORT"]),
    }


def get_current_database_user() -> str:
    try:
        with psycopg.connect(
            **get_database_config()
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT CURRENT_USER;")
                row = cursor.fetchone()

    except psycopg.Error as error:
        raise RuntimeError(
            f"Failed to read current database user: {error}"
        ) from error

    if row is None:
        raise RuntimeError(
            "The database did not return the current user."
        )

    return row[0]


def list_tables() -> list[str]:
    query = """
        SELECT table_name
        FROM information_schema.tables
        WHERE
            table_schema = 'public'
            AND table_type = 'BASE TABLE'
        ORDER BY table_name;
    """

    try:
        with psycopg.connect(
            **get_database_config()
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query)
                rows = cursor.fetchall()

    except psycopg.Error as error:
        raise RuntimeError(
            f"Failed to list database tables: {error}"
        ) from error

    return [
        table_name
        for (table_name,) in rows
    ]


def describe_table(table_name: str) -> dict[str, Any]:
    column_query = """
        SELECT
            column_name,
            data_type,
            is_nullable,
            column_default,
            is_identity
        FROM information_schema.columns
        WHERE
            table_schema = 'public'
            AND table_name = %s
        ORDER BY ordinal_position;
    """

    primary_key_query = """
        SELECT
            attribute.attname AS column_name
        FROM pg_constraint AS constraint_info
        JOIN pg_class AS table_info
            ON table_info.oid = constraint_info.conrelid
        JOIN pg_namespace AS schema_info
            ON schema_info.oid = table_info.relnamespace
        JOIN LATERAL unnest(
            constraint_info.conkey
        ) WITH ORDINALITY AS key_column(
            attribute_number,
            position
        )
            ON TRUE
        JOIN pg_attribute AS attribute
            ON attribute.attrelid = table_info.oid
            AND attribute.attnum = key_column.attribute_number
        WHERE
            schema_info.nspname = 'public'
            AND table_info.relname = %s
            AND constraint_info.contype = 'p'
        ORDER BY key_column.position;
    """

    foreign_key_query = """
        SELECT
            source_attribute.attname AS column_name,
            target_table.relname AS referenced_table,
            target_attribute.attname AS referenced_column
        FROM pg_constraint AS constraint_info
        JOIN pg_class AS source_table
            ON source_table.oid = constraint_info.conrelid
        JOIN pg_namespace AS source_schema
            ON source_schema.oid = source_table.relnamespace
        JOIN pg_class AS target_table
            ON target_table.oid = constraint_info.confrelid
        JOIN LATERAL unnest(
            constraint_info.conkey
        ) WITH ORDINALITY AS source_key(
            attribute_number,
            position
        )
            ON TRUE
        JOIN LATERAL unnest(
            constraint_info.confkey
        ) WITH ORDINALITY AS target_key(
            attribute_number,
            position
        )
            ON target_key.position = source_key.position
        JOIN pg_attribute AS source_attribute
            ON source_attribute.attrelid = source_table.oid
            AND source_attribute.attnum = source_key.attribute_number
        JOIN pg_attribute AS target_attribute
            ON target_attribute.attrelid = target_table.oid
            AND target_attribute.attnum = target_key.attribute_number
        WHERE
            source_schema.nspname = 'public'
            AND source_table.relname = %s
            AND constraint_info.contype = 'f'
        ORDER BY source_key.position;
    """

    try:
        with psycopg.connect(
            **get_database_config()
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(column_query, (table_name,))
                column_rows = cursor.fetchall()

                if not column_rows:
                    raise ValueError(
                        f"Table '{table_name}' does not exist "
                        "in the public schema."
                    )

                cursor.execute(
                    primary_key_query,
                    (table_name,),
                )
                primary_keys = {
                    row[0]
                    for row in cursor.fetchall()
                }

                cursor.execute(
                    foreign_key_query,
                    (table_name,),
                )
                foreign_keys = {
                    column_name: {
                        "table": referenced_table,
                        "column": referenced_column,
                    }
                    for (
                        column_name,
                        referenced_table,
                        referenced_column,
                    ) in cursor.fetchall()
                }

    except psycopg.Error as error:
        raise RuntimeError(
            f"Failed to describe table '{table_name}': {error}"
        ) from error

    descriptions = COLUMN_DESCRIPTIONS.get(
        table_name,
        {},
    )

    columns = []

    for (
        column_name,
        data_type,
        is_nullable,
        column_default,
        is_identity,
    ) in column_rows:
        columns.append(
            {
                "name": column_name,
                "data_type": data_type,
                "nullable": is_nullable == "YES",
                "default": column_default,
                "identity": is_identity == "YES",
                "primary_key": column_name in primary_keys,
                "foreign_key": foreign_keys.get(column_name),
                "description": descriptions.get(
                    column_name,
                    "No description available.",
                ),
            }
        )

    return {
        "table_name": table_name,
        "description": TABLE_DESCRIPTIONS.get(
            table_name,
            "No table description available.",
        ),
        "columns": columns,
    }