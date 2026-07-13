import json
from types import SimpleNamespace

import pytest

import app.agent as agent


class FakeCompletions:
    def __init__(self, scripted_responses):
        self.scripted_responses = list(
            scripted_responses
        )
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


def test_ask_question_uses_database_tools(
    monkeypatch,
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
                    "data_type": (
                        "character varying"
                    ),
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
                    "table_name": (
                        "model_metrics"
                    )
                },
                "call_2",
            ),
            function_call_response(
                "run_sql",
                {
                    "query": (
                        "SELECT model_version, map50 "
                        "FROM model_metrics "
                        "ORDER BY map50 DESC "
                        "LIMIT 1"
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

    result = agent.ask_question(
        "Which model has the highest mAP50?",
        client=fake_client,
        model="test-model",
    )

    assert result["answer"] == (
        "Model version v4 has the "
        "highest mAP50 at 0.918."
    )
    assert result["sql"].startswith(
        "SELECT model_version"
    )
    assert result["result"]["rows"] == [
        ["v4", 0.918]
    ]
    assert [
        step["tool"]
        for step in result["tool_trace"]
    ] == [
        "list_tables",
        "describe_table",
        "run_sql",
    ]
    assert len(
        fake_client.chat.completions.calls
    ) == 4
    assert all(
        call["extra_body"]["thinking"]["type"]
        == "disabled"
        for call in (
            fake_client.chat.completions.calls
        )
    )


def test_tool_error_is_returned_to_model(
    monkeypatch,
) -> None:
    def fail_run_sql(query: str):
        raise RuntimeError(
            "column does_not_exist"
        )

    monkeypatch.setattr(
        agent,
        "run_sql",
        fail_run_sql,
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
            final_answer_response(
                "The query failed because the "
                "requested column does not exist."
            ),
        ]
    )

    result = agent.ask_question(
        "Run a bad query.",
        client=fake_client,
        model="test-model",
    )

    assert result["sql"] is None
    assert (
        result["tool_trace"][0]["output"]["ok"]
        is False
    )
    assert "does_not_exist" in (
        result["tool_trace"][0]["output"]["error"]
    )


def test_empty_question_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        agent.ask_question(
            "",
            client=FakeClient([]),
        )


def test_tool_round_limit_is_enforced(
    monkeypatch,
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

    with pytest.raises(
        agent.AgentError,
        match="maximum number",
    ):
        agent.ask_question(
            "List the tables.",
            client=fake_client,
            model="test-model",
            max_tool_rounds=1,
        )
