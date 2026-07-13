from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from app.database import describe_table, list_tables
from app.tools import run_sql


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_MAX_TOOL_ROUNDS = 8


SYSTEM_PROMPT = """
You are a traceable data analysis agent for an ML operations database.

Your job is to answer the user's question using the available database tools.

Required workflow:
1. Inspect the available tables.
2. Inspect the schema of every table needed for the question.
3. Write PostgreSQL SELECT-only SQL.
4. Execute SQL through run_sql.
5. Base the final answer only on the returned query result.

Rules:
- Never invent tables, columns, values, or query results.
- Never ask for or expose database credentials or API keys.
- Do not perform writes or administrative SQL.
- Keep the final answer concise and state when the data is insufficient.
- Treat "recent three months" as the three calendar months ending at the
  maximum mission_date in the database, not the current real-world date.
- Low confidence means confidence < 0.40.
- Duplicate removal rate means
  duplicate_images_removed / extracted_images.
- Final usable image rate means output_images / extracted_images.
- Avoid division by zero with NULLIF when calculating rates.
""".strip()


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": (
                "List the public database tables available to the "
                "analysis agent."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": (
                "Return columns, types, nullability, keys, and descriptions "
                "for one available database table."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table_name": {
                        "type": "string",
                        "description": (
                            "Exact table name returned by list_tables."
                        ),
                    }
                },
                "required": ["table_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "Validate and execute one read-only PostgreSQL query. "
                "Returns the prepared SQL, column names, rows, and row count."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "One PostgreSQL SELECT query.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


class AgentConfigurationError(RuntimeError):
    """Raised when required Agent configuration is missing."""


class AgentError(RuntimeError):
    """Raised when the Agent cannot complete a request."""


def _create_client() -> OpenAI:
    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv(
        "DEEPSEEK_BASE_URL",
        DEFAULT_BASE_URL,
    )

    if not api_key:
        raise AgentConfigurationError(
            "DEEPSEEK_API_KEY is missing. "
            "Add it to the local .env file."
        )

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=60.0,
        max_retries=2,
    )


def _execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    if tool_name == "list_tables":
        return list_tables()

    if tool_name == "describe_table":
        return describe_table(arguments["table_name"])

    if tool_name == "run_sql":
        return run_sql(arguments["query"])

    raise AgentError(
        f"Unknown tool requested: {tool_name}"
    )


def _assistant_message_to_dict(
    message: Any,
) -> dict[str, Any]:
    """
    Convert an SDK assistant message into a plain dictionary that can
    be sent back in the next Chat Completions request.
    """
    result: dict[str, Any] = {
        "role": "assistant",
        "content": message.content,
    }

    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in message.tool_calls
        ]

    return result


def ask_question(
    question: str,
    *,
    client: Any | None = None,
    model: str | None = None,
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
) -> dict[str, Any]:
    """
    Answer one natural-language database question with DeepSeek.

    The model chooses from three local tools:
    list_tables, describe_table, and run_sql.

    Tool calls and results are returned as a trace so the answer can be
    inspected and evaluated later.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    if max_tool_rounds <= 0:
        raise ValueError(
            "max_tool_rounds must be greater than zero."
        )

    load_dotenv()

    selected_model = (
        model
        or os.getenv("DEEPSEEK_MODEL")
        or DEFAULT_MODEL
    )
    deepseek_client = client or _create_client()

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": question.strip(),
        },
    ]

    tool_trace: list[dict[str, Any]] = []
    last_sql_result: dict[str, Any] | None = None

    for _ in range(max_tool_rounds):
        try:
            response = (
                deepseek_client.chat.completions.create(
                    model=selected_model,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    stream=False,
                    temperature=0,
                    max_tokens=1500,
                    extra_body={
                        "thinking": {
                            "type": "disabled",
                        }
                    },
                )
            )
        except OpenAIError as error:
            raise AgentError(
                f"DeepSeek request failed: {error}"
            ) from error

        if not response.choices:
            raise AgentError(
                "DeepSeek returned no response choices."
            )

        message = response.choices[0].message
        messages.append(
            _assistant_message_to_dict(message)
        )

        tool_calls = message.tool_calls or []

        if not tool_calls:
            answer = (
                message.content.strip()
                if message.content
                else ""
            )

            if not answer:
                raise AgentError(
                    "The model returned neither a tool call "
                    "nor a final answer."
                )

            return {
                "question": question.strip(),
                "answer": answer,
                "sql": (
                    last_sql_result["sql"]
                    if last_sql_result
                    else None
                ),
                "result": last_sql_result,
                "tool_trace": tool_trace,
                "model": selected_model,
            }

        for tool_call in tool_calls:
            parsed_arguments: dict[str, Any] | None = None

            try:
                parsed_arguments = json.loads(
                    tool_call.function.arguments
                )

                if not isinstance(
                    parsed_arguments,
                    dict,
                ):
                    raise ValueError(
                        "Tool arguments must be a JSON object."
                    )
            except (
                json.JSONDecodeError,
                ValueError,
            ) as error:
                tool_output = {
                    "ok": False,
                    "error": (
                        "Tool arguments were invalid: "
                        f"{error}"
                    ),
                }
            else:
                try:
                    result = _execute_tool(
                        tool_call.function.name,
                        parsed_arguments,
                    )
                except Exception as error:
                    tool_output = {
                        "ok": False,
                        "error": (
                            f"{type(error).__name__}: "
                            f"{error}"
                        ),
                    }
                else:
                    tool_output = {
                        "ok": True,
                        "result": result,
                    }

                    if (
                        tool_call.function.name
                        == "run_sql"
                        and isinstance(result, dict)
                    ):
                        last_sql_result = result

            tool_trace.append(
                {
                    "tool": tool_call.function.name,
                    "arguments": parsed_arguments,
                    "output": tool_output,
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        tool_output,
                        ensure_ascii=False,
                        default=str,
                    ),
                }
            )

    raise AgentError(
        "The Agent exceeded the maximum number "
        "of tool rounds."
    )


def main() -> None:
    question = input("Question: ").strip()
    result = ask_question(question)

    print("\nAnswer:")
    print(result["answer"])

    if result["sql"]:
        print("\nSQL:")
        print(result["sql"])

    if result["result"] is not None:
        print("\nColumns:")
        print(result["result"]["columns"])

        print("\nRows:")
        for row in result["result"]["rows"]:
            print(row)


if __name__ == "__main__":
    main()
