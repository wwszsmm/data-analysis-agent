import json
from types import SimpleNamespace

import app.agent as agent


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


def test_prompt_requires_deterministic_top_n_ordering() -> None:
    assert "deterministic ordering" in agent.SYSTEM_PROMPT
    assert "low-confidence count DESC" in agent.SYSTEM_PROMPT
    assert "mission_id ASC" in agent.SYSTEM_PROMPT


def test_prompt_blocks_unsupported_answer_claims() -> None:
    assert "Do not add causal explanations" in agent.SYSTEM_PROMPT
    assert "Do not add \"key takeaways\"" in agent.SYSTEM_PROMPT
    assert "re-check every number" in agent.SYSTEM_PROMPT


def test_run_sql_output_includes_answer_checklist(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        agent,
        "run_sql",
        lambda query: {
            "sql": query,
            "columns": ["mission_id", "low_confidence_count"],
            "rows": [[67, 55]],
            "row_count": 1,
            "max_rows": 100,
        },
    )

    fake_client = FakeClient(
        [
            function_call_response(
                "run_sql",
                {
                    "query": (
                        "SELECT mission_id, "
                        "55 AS low_confidence_count "
                        "FROM flight_missions LIMIT 1"
                    )
                },
                "call_1",
            ),
            final_answer_response(
                "Mission 67 has 55 low-confidence detections."
            ),
        ]
    )

    result = agent.ask_question(
        "Which mission ranks first?",
        client=fake_client,
        model="test-model",
        log_path=tmp_path / "agent_runs.jsonl",
    )

    tool_output = result["tool_trace"][0]["output"]

    assert tool_output["ok"] is True
    assert (
        tool_output["final_answer_checklist"]
        == agent.FINAL_ANSWER_CHECKLIST
    )

    second_request_messages = (
        fake_client.chat.completions.calls[1]["messages"]
    )
    tool_messages = [
        message
        for message in second_request_messages
        if message["role"] == "tool"
    ]
    serialized_output = json.loads(
        tool_messages[-1]["content"]
    )

    assert "final_answer_checklist" in serialized_output
