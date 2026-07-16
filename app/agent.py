from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from time import perf_counter
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from app.database import describe_table, list_tables
from app.run_logger import write_run_log
from app.tools import run_sql


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_MAX_TOOL_ROUNDS = 8
DEFAULT_MAX_SQL_ATTEMPTS = 3


FINAL_ANSWER_CHECKLIST = [
    (
        "Use only values that appear in successful tool results or are "
        "directly and transparently calculated from them."
    ),
    (
        "Preserve the SQL result order for rankings and top-N lists. "
        "Do not reorder rows while writing the answer."
    ),
    (
        "Do not add causal explanations, business diagnoses, or performance "
        "implications unless the query result directly supports them."
    ),
    (
        "Do not state ratios, percentage ranges, multipliers, totals, or "
        "category counts unless they were returned by SQL or explicitly "
        "calculated and checked."
    ),
    (
        "For list questions, return the requested list or table and avoid "
        "extra key takeaways that introduce new factual claims."
    ),
    (
        "Before answering, re-check every number, comparison, count, and "
        "ranking against the tool result."
    ),
]


SYSTEM_PROMPT = """
You are a traceable data analysis agent for an ML operations database.

Your job is to answer the user's question using the available database tools.

Required workflow:
1. Inspect the available tables.
2. Inspect the schema of every table needed for the question.
3. Write PostgreSQL SELECT-only SQL.
4. Execute SQL through run_sql.
5. Base the final answer only on successful SQL results.

SQL rules:
- Never invent tables, columns, values, or query results.
- Never ask for or expose database credentials or API keys.
- Do not perform writes or administrative SQL.
- Prefer one SQL query when it can answer the question clearly.
- For rankings and top-N queries, always use deterministic ordering.
- Include every requested ranking metric in ORDER BY, then add a stable
  identifier such as mission_id or run_id as the final tie-breaker.
- For the low-confidence mission ranking, use:
  low-confidence count DESC,
  low-confidence rate DESC,
  mission_id ASC.
- Treat "recent three months" as the three calendar months ending at the
  maximum mission_date in the database, not the current real-world date.
- Low confidence means confidence < 0.40.
- Duplicate removal rate means
  duplicate_images_removed / extracted_images.
- Final usable image rate means output_images / extracted_images.
- Avoid division by zero with NULLIF when calculating rates.
- When run_sql returns an error, inspect the error and schema, then correct
  the SQL. Do not repeat the same failed SQL unchanged.

Final-answer rules:
- Keep the answer concise and directly answer the question.
- Preserve the exact order returned by SQL for rankings and top-N lists.
- Use only values returned by successful SQL or calculations you explicitly
  perform and verify from those values.
- Do not add causal explanations, diagnoses, or unsupported implications.
- Do not add "key takeaways" unless the user asks for interpretation.
- Do not state a percentage range, multiplier, total, or category count
  unless it was returned by SQL or carefully calculated and checked.
- For list questions, provide the requested table or list without inventing
  an additional summary.
- For metric comparisons, report which item leads on each metric without
  inferring broader model behavior.
- Before sending the final answer, re-check every number, comparison, count,
  and ranking against the tool results.
- If the data is insufficient, say so clearly.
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
                "Returns the prepared SQL, column names, rows, and row count. "
                "For top-N queries, use deterministic ORDER BY rules with "
                "all requested ranking metrics and a stable ID tie-breaker."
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
    base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)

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

    raise AgentError(f"Unknown tool requested: {tool_name}")


def _assistant_message_to_dict(message: Any) -> dict[str, Any]:
    """Convert an SDK assistant message into a plain dictionary."""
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


def _build_log_record(
    *,
    run_id: str,
    started_at: str,
    duration_ms: int,
    status: str,
    question: str,
    model: str,
    sql_attempts: int,
    tool_trace: list[dict[str, Any]],
    answer: str | None = None,
    sql: str | None = None,
    result: dict[str, Any] | None = None,
    error: Exception | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "status": status,
        "question": question,
        "model": model,
        "sql_attempts": sql_attempts,
        "tool_trace": tool_trace,
        "answer": answer,
        "sql": sql,
        "result": result,
        "error_type": type(error).__name__ if error else None,
        "error": str(error) if error else None,
    }


def ask_question(
    question: str,
    *,
    client: Any | None = None,
    model: str | None = None,
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    max_sql_attempts: int = DEFAULT_MAX_SQL_ATTEMPTS,
    log_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """
    Answer one natural-language database question with DeepSeek.

    SQL failures are returned to the model for correction. The total
    number of run_sql calls is limited, and every completed or failed
    Agent run is appended to a JSONL log.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if max_tool_rounds <= 0:
        raise ValueError(
            "max_tool_rounds must be greater than zero."
        )

    if max_sql_attempts <= 0:
        raise ValueError(
            "max_sql_attempts must be greater than zero."
        )

    load_dotenv()

    normalized_question = question.strip()
    selected_model = (
        model
        or os.getenv("DEEPSEEK_MODEL")
        or DEFAULT_MODEL
    )
    deepseek_client = client or _create_client()

    run_id = str(uuid4())
    started_at = datetime.now(timezone.utc).isoformat()
    timer_start = perf_counter()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": normalized_question},
    ]

    tool_trace: list[dict[str, Any]] = []
    last_sql_result: dict[str, Any] | None = None
    sql_attempts = 0

    try:
        for _ in range(max_tool_rounds):
            try:
                response = deepseek_client.chat.completions.create(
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
            except OpenAIError as error:
                raise AgentError(
                    f"DeepSeek request failed: {error}"
                ) from error

            if not response.choices:
                raise AgentError(
                    "DeepSeek returned no response choices."
                )

            message = response.choices[0].message
            messages.append(_assistant_message_to_dict(message))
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

                duration_ms = round(
                    (perf_counter() - timer_start) * 1000
                )
                sql = (
                    last_sql_result["sql"]
                    if last_sql_result
                    else None
                )

                payload = {
                    "run_id": run_id,
                    "question": normalized_question,
                    "answer": answer,
                    "sql": sql,
                    "result": last_sql_result,
                    "tool_trace": tool_trace,
                    "model": selected_model,
                    "sql_attempts": sql_attempts,
                    "duration_ms": duration_ms,
                }

                write_run_log(
                    _build_log_record(
                        run_id=run_id,
                        started_at=started_at,
                        duration_ms=duration_ms,
                        status="success",
                        question=normalized_question,
                        model=selected_model,
                        sql_attempts=sql_attempts,
                        tool_trace=tool_trace,
                        answer=answer,
                        sql=sql,
                        result=last_sql_result,
                    ),
                    log_path=log_path,
                )

                return payload

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                parsed_arguments: dict[str, Any] | None = None

                if tool_name == "run_sql":
                    sql_attempts += 1

                    if sql_attempts > max_sql_attempts:
                        raise AgentError(
                            "The Agent exceeded the maximum "
                            f"number of SQL attempts "
                            f"({max_sql_attempts})."
                        )

                try:
                    parsed_arguments = json.loads(
                        tool_call.function.arguments
                    )

                    if not isinstance(parsed_arguments, dict):
                        raise ValueError(
                            "Tool arguments must be a JSON object."
                        )
                except (json.JSONDecodeError, ValueError) as error:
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
                            tool_name,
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

                        if tool_name == "run_sql":
                            tool_output["final_answer_checklist"] = (
                                FINAL_ANSWER_CHECKLIST
                            )

                        if (
                            tool_name == "run_sql"
                            and isinstance(result, dict)
                        ):
                            last_sql_result = result

                tool_trace.append(
                    {
                        "tool": tool_name,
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

                if (
                    tool_name == "run_sql"
                    and tool_output["ok"] is False
                    and sql_attempts >= max_sql_attempts
                ):
                    raise AgentError(
                        "SQL execution failed after "
                        f"{max_sql_attempts} attempts. "
                        f"Last error: {tool_output['error']}"
                    )

        raise AgentError(
            "The Agent exceeded the maximum number "
            "of tool rounds."
        )

    except Exception as error:
        duration_ms = round(
            (perf_counter() - timer_start) * 1000
        )

        write_run_log(
            _build_log_record(
                run_id=run_id,
                started_at=started_at,
                duration_ms=duration_ms,
                status="failed",
                question=normalized_question,
                model=selected_model,
                sql_attempts=sql_attempts,
                tool_trace=tool_trace,
                sql=(
                    last_sql_result["sql"]
                    if last_sql_result
                    else None
                ),
                result=last_sql_result,
                error=error,
            ),
            log_path=log_path,
        )
        raise


def main() -> None:
    question = input("Question: ").strip()

    try:
        result = ask_question(question)
    except (AgentConfigurationError, AgentError) as error:
        print("\nError:")
        print(error)
        raise SystemExit(1) from error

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

    print("\nTrace:")
    print(
        f"run_id={result['run_id']}, "
        f"sql_attempts={result['sql_attempts']}, "
        f"duration_ms={result['duration_ms']}"
    )


if __name__ == "__main__":
    main()
