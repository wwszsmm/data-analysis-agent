import json
from types import SimpleNamespace

import pytest

import app.agent as agent
from app.run_logger import load_run_logs


class FakeCompletions:
    def __init__(self, scripted_responses):
        self.scripted_responses = list(scripted_responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)

        if not self.scripted_responses:
            raise AssertionError(
                "No scripted response remains."
            )

        return self.scripted_responses.pop(0)


class FakeClient:
    def __init__(self, scripted_responses):
        self.chat = SimpleNamespace(
            completions=FakeCompletions(
                scripted_responses
            )
        )


def function_call_response(
    name: str,
    arguments: dict,
    call_id: str,
):
    tool_call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments),
        ),
    )
    message = SimpleNamespace(
        content=None,
        tool_calls=[tool_call],
    )

    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=message)
        ]
    )


def final_answer_response(text: str):
    message = SimpleNamespace(
        content=text,
        tool_calls=None,
    )

    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=message)
        ]
    )


def test_successful_agent_run_is_logged(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        agent,
        "list_tables",
        lambda: ["model_metrics"],
    )
    monkeypatch.setattr(
        agent,
        "describe_table",
        lambda table_name: {
            "table_name": table_name,
            "columns": [
                {
                    "name": "model_version",
                    "data_type": "character varying",
                },
                {
                    "name": "map50",
                    "data_type": "numeric",
                },
            ],
        },
    )
    monkeypatch.setattr(
        agent,
        "run_sql",
        lambda query: {
            "sql": query,
            "columns": [
                "model_version",
                "map50",
            ],
            "rows": [["v4", 0.918]],
            "row_count": 1,
            "max_rows": 100,
        },
    )

    fake_client = FakeClient(
        [
            function_call_response(
                "list_tables",
                {},
                "call_1",
            ),
            function_call_response(
                "describe_table",
                {
                    "table_name": "model_metrics"
                },
                "call_2",
            ),
            function_call_response(
                "run_sql",
                {
                    "query": (
                        "SELECT model_version, map50 "
                        "FROM model_metrics "
                        "ORDER BY map50 DESC LIMIT 1"
                    )
                },
                "call_3",
            ),
            final_answer_response(
                "Model version v4 has the "
                "highest mAP50 at 0.918."
            ),
        ]
    )

    log_path = tmp_path / "agent_runs.jsonl"

    result = agent.ask_question(
        "Which model has the highest mAP50?",
        client=fake_client,
        model="test-model",
        log_path=log_path,
    )

    assert result["sql_attempts"] == 1
    assert result["result"]["rows"] == [
        ["v4", 0.918]
    ]

    records = load_run_logs(log_path)

    assert len(records) == 1
    assert records[0]["status"] == "success"
    assert records[0]["sql_attempts"] == 1
    assert records[0]["run_id"] == result["run_id"]


def test_sql_error_can_be_corrected(
    monkeypatch,
    tmp_path,
) -> None:
    call_count = 0

    def run_sql_with_one_failure(query: str):
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            raise RuntimeError(
                "column does_not_exist"
            )

        return {
            "sql": query,
            "columns": ["model_version"],
            "rows": [["v4"]],
            "row_count": 1,
            "max_rows": 100,
        }

    monkeypatch.setattr(
        agent,
        "run_sql",
        run_sql_with_one_failure,
    )

    fake_client = FakeClient(
        [
            function_call_response(
                "run_sql",
                {
                    "query": (
                        "SELECT does_not_exist "
                        "FROM model_metrics"
                    )
                },
                "call_1",
            ),
            function_call_response(
                "run_sql",
                {
                    "query": (
                        "SELECT model_version "
                        "FROM model_metrics "
                        "ORDER BY map50 DESC LIMIT 1"
                    )
                },
                "call_2",
            ),
            final_answer_response(
                "The highest-mAP50 model is v4."
            ),
        ]
    )

    log_path = tmp_path / "agent_runs.jsonl"

    result = agent.ask_question(
        "Which model has the highest mAP50?",
        client=fake_client,
        model="test-model",
        log_path=log_path,
        max_sql_attempts=3,
    )

    assert result["sql_attempts"] == 2
    assert (
        result["tool_trace"][0]["output"]["ok"]
        is False
    )
    assert (
        result["tool_trace"][1]["output"]["ok"]
        is True
    )

    records = load_run_logs(log_path)

    assert records[0]["status"] == "success"
    assert records[0]["sql_attempts"] == 2


def test_sql_attempt_limit_is_logged(
    monkeypatch,
    tmp_path,
) -> None:
    def always_fail(query: str):
        raise RuntimeError(
            "column does_not_exist"
        )

    monkeypatch.setattr(
        agent,
        "run_sql",
        always_fail,
    )

    fake_client = FakeClient(
        [
            function_call_response(
                "run_sql",
                {
                    "query": (
                        "SELECT wrong_one "
                        "FROM model_metrics"
                    )
                },
                "call_1",
            ),
            function_call_response(
                "run_sql",
                {
                    "query": (
                        "SELECT wrong_two "
                        "FROM model_metrics"
                    )
                },
                "call_2",
            ),
        ]
    )

    log_path = tmp_path / "agent_runs.jsonl"

    with pytest.raises(
        agent.AgentError,
        match="failed after 2 attempts",
    ):
        agent.ask_question(
            "Run a failing query.",
            client=fake_client,
            model="test-model",
            log_path=log_path,
            max_sql_attempts=2,
        )

    records = load_run_logs(log_path)

    assert len(records) == 1
    assert records[0]["status"] == "failed"
    assert records[0]["sql_attempts"] == 2
    assert records[0]["error_type"] == "AgentError"


def test_empty_question_is_rejected(
    tmp_path,
) -> None:
    log_path = tmp_path / "agent_runs.jsonl"

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        agent.ask_question(
            "",
            client=FakeClient([]),
            log_path=log_path,
        )

    assert not log_path.exists()


def test_tool_round_limit_is_enforced_and_logged(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        agent,
        "list_tables",
        lambda: ["flight_missions"],
    )

    fake_client = FakeClient(
        [
            function_call_response(
                "list_tables",
                {},
                "call_1",
            )
        ]
    )

    log_path = tmp_path / "agent_runs.jsonl"

    with pytest.raises(
        agent.AgentError,
        match="maximum number of tool rounds",
    ):
        agent.ask_question(
            "List the tables.",
            client=fake_client,
            model="test-model",
            max_tool_rounds=1,
            log_path=log_path,
        )

    records = load_run_logs(log_path)

    assert records[0]["status"] == "failed"
    assert records[0]["sql_attempts"] == 0
