from app.run_logger import (
    load_run_logs,
    write_run_log,
)


def test_write_and_load_multiple_records(
    tmp_path,
) -> None:
    log_path = tmp_path / "agent_runs.jsonl"

    write_run_log(
        {
            "run_id": "run-1",
            "status": "success",
        },
        log_path,
    )
    write_run_log(
        {
            "run_id": "run-2",
            "status": "failed",
        },
        log_path,
    )

    records = load_run_logs(log_path)

    assert [
        record["run_id"]
        for record in records
    ] == [
        "run-1",
        "run-2",
    ]
    assert all(
        "logged_at" in record
        for record in records
    )


def test_missing_log_file_returns_empty_list(
    tmp_path,
) -> None:
    records = load_run_logs(
        tmp_path / "missing.jsonl"
    )

    assert records == []
