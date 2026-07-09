import pytest

from app.database import (
    describe_table,
    get_current_database_user,
    list_tables,
)

EXPECTED_TABLES = {
    "flight_missions",
    "pipeline_runs",
    "model_metrics",
    "detections",
}


def test_list_tables_returns_expected_tables() -> None:
    tables = set(list_tables())

    assert tables == EXPECTED_TABLES


def test_describe_pipeline_runs_returns_columns() -> None:
    table = describe_table("pipeline_runs")

    assert table["table_name"] == "pipeline_runs"
    assert table["description"]

    column_names = {
        column["name"]
        for column in table["columns"]
    }

    assert column_names == {
        "run_id",
        "mission_id",
        "started_at",
        "finished_at",
        "extracted_images",
        "duplicate_images_removed",
        "invalid_images_removed",
        "output_images",
        "status",
        "failure_stage",
        "error_message",
    }


def test_pipeline_runs_primary_key_is_detected() -> None:
    table = describe_table("pipeline_runs")

    run_id = next(
        column
        for column in table["columns"]
        if column["name"] == "run_id"
    )

    assert run_id["primary_key"] is True
    assert run_id["identity"] is True
    assert run_id["foreign_key"] is None


def test_pipeline_runs_foreign_key_is_detected() -> None:
    table = describe_table("pipeline_runs")

    mission_id = next(
        column
        for column in table["columns"]
        if column["name"] == "mission_id"
    )

    assert mission_id["primary_key"] is False
    assert mission_id["foreign_key"] == {
        "table": "flight_missions",
        "column": "mission_id",
    }


def test_nullable_columns_are_detected() -> None:
    table = describe_table("pipeline_runs")

    columns = {
        column["name"]: column
        for column in table["columns"]
    }

    assert columns["status"]["nullable"] is False
    assert columns["failure_stage"]["nullable"] is True
    assert columns["error_message"]["nullable"] is True


def test_describe_unknown_table_raises_error() -> None:
    with pytest.raises(
        ValueError,
        match="does not exist",
    ):
        describe_table("unknown_table")

def test_database_tools_use_readonly_user() -> None:
    assert get_current_database_user() == "data_agent_reader"