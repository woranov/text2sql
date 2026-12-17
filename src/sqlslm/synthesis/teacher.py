"""Shared LangChain loop for both stages of teacher synthesis."""

import os
from collections.abc import Awaitable, Callable
from functools import cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    Runtime,
    ToolCallRequest,
    after_model,
    before_model,
    wrap_tool_call,
)
from langchain.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain.tools import BaseTool
from langchain_openrouter import ChatOpenRouter
from langgraph.types import Command
from pydantic import TypeAdapter, ValidationError

from sqlslm import models
from sqlslm.agent.tools import LLMInputError

from .schemas import TeacherState
from .transcript import RETRY, TERMINAL_TOOLS, reasoning

DEFAULT_TEACHER = "qwen/qwen3.5-27b"

# `ChatOpenRouter` forwards this value to the OpenRouter SDK as milliseconds.
MODEL_REQUEST_TIMEOUT_MS = 60_000


@cache
def teacher_model(model: str, presence_penalty: float) -> ChatOpenRouter:
    return ChatOpenRouter(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),  # pyright: ignore[reportArgumentType]
        timeout=MODEL_REQUEST_TIMEOUT_MS,
        temperature=0.6,
        top_p=0.95,
        presence_penalty=presence_penalty,
        model_kwargs={"repetition_penalty": 1.0, "top_k": 20, "min_p": 0.0},
        openrouter_provider={"require_parameters": True},
        reasoning={"enabled": True, "effort": "medium", "exclude": False},
    )


class ConsecutiveModelErrorLimitExceeded(Exception):
    """The teacher failed to recover within the retry budget."""


@before_model
async def check_progress(state: TeacherState, runtime: Runtime) -> dict | None:
    failures = 0
    for message in reversed(state["messages"]):
        if isinstance(message, ToolMessage):
            if message.status != "error":
                break
            failures += 1
        elif message.name == RETRY:
            failures += 1
    if failures >= 5:
        raise ConsecutiveModelErrorLimitExceeded("Five consecutive teacher errors.")
    return None


@wrap_tool_call
async def handle_tool_errors(
    request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
) -> ToolMessage | Command[Any]:
    try:
        return await handler(request)
    except LLMInputError as exc:
        return ToolMessage(
            content=str(exc), name=request.tool_call["name"], tool_call_id=request.tool_call["id"], status="error"
        )


async def run_teacher(
    *,
    example: models.TrainingExample,
    step: int,
    model: str,
    tools: list[BaseTool],
    prefix: str | None = None,
    require_review: bool = False,
    synthesis_dir: Path,
    presence_penalty: float,
    system_prompt: str,
    user_prompt: str,
) -> tuple[list[AnyMessage], list[AnyMessage], dict[str, Any]]:
    """Capture node outputs once, before LangGraph can replace or remove messages by ID."""
    schemas = {tool.name: tool.tool_call_schema for tool in tools}

    @after_model(can_jump_to=["model"])
    async def validate_response(state: TeacherState, runtime: Runtime) -> dict | None:
        """Retry malformed replies without dispatching their calls or editing the original message."""
        *history, reply = state["messages"]
        assert isinstance(reply, AIMessage)
        first_turn = not any(isinstance(m, ToolMessage) for m in history)
        ids = [call["id"] for call in reply.tool_calls]
        body = reasoning(reply)
        if not ids or reply.invalid_tool_calls or not all(ids) or len(set(ids)) != len(ids):
            error = "Make a valid structured tool call after the reasoning block."
        elif not body:
            error = "Write one nonempty <reasoning>...</reasoning> block before calling a tool."
        elif prefix and first_turn and not reply.text.strip().startswith(prefix):
            error = f"Start the response with this exact prefix:\n{prefix}"
        elif (not first_turn or not prefix) and body.startswith(("Objective ", "Goal:", "Plan:")):
            error = "Continue the current objective without repeating the heading."
        elif reply.tool_calls[0]["name"] == "submit_sql" and require_review and "Review:" not in body:
            error = "Include a Review: section before submitting the final query."
        elif len(reply.tool_calls) > 1 and any(c["name"] in TERMINAL_TOOLS for c in reply.tool_calls):
            error = "Call the stage completion tool separately."
        else:
            for call in reply.tool_calls:
                schema = schemas.get(call["name"])
                if schema is None:
                    error = f"Choose an available tool from {', '.join(schemas)}."
                    break
                try:
                    schema.model_validate(call["args"], strict=True, extra="forbid")
                except ValidationError as exc:
                    error = f"Invalid arguments for {call['name']}: {exc}"
                    break
            else:
                # Discard past format feedback once the retry succeeds. Execution errors stay visible.
                stale = [RemoveMessage(id=m.id) for m in history if m.name == RETRY and m.id]
                return {"messages": stale} if stale else None

        warning = HumanMessage(content=f"System Error: {error}\nRetry the full response.", name=RETRY)
        return {"messages": [RemoveMessage(id=reply.id), warning], "jump_to": "model"}

    agent = create_agent(
        model=teacher_model(model, presence_penalty).model_copy(),
        tools=tools,
        state_schema=TeacherState,
        middleware=[
            check_progress,
            validate_response,
            handle_tool_errors,
            ModelCallLimitMiddleware(thread_limit=20, exit_behavior="error"),
        ],
    )
    working = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    state = TeacherState(example=example, messages=working)
    raw = [message.model_copy(deep=True) for message in working]
    try:
        async for mode, event in agent.astream(state, stream_mode=["updates", "values"]):
            if mode == "values":
                working = event["messages"]
                continue
            for update in event.values():
                if not update:
                    continue
                for message in update.get("messages", []):
                    if not isinstance(message, RemoveMessage):
                        raw.append(message.model_copy(deep=True))
        reply, result = raw[-2:]
        if (
            not isinstance(reply, AIMessage)
            or not isinstance(result, ToolMessage)
            or result.name not in TERMINAL_TOOLS
            or result.status == "error"
            or reply.tool_calls[0]["id"] != result.tool_call_id
        ):
            raise RuntimeError("Teacher stopped before completing the stage.")
    except Exception:
        # An exhausted retry budget or a provider error must not discard earlier replies.
        failed = synthesis_dir / "failed"
        failed.mkdir(parents=True, exist_ok=True)
        qid = example.question_id.replace("/", "_")
        path = failed / f"{qid}-{step}-{uuid4().hex}.json"
        path.write_bytes(TypeAdapter(list[AnyMessage]).dump_json(raw))
        raise
    return working, raw, reply.tool_calls[0]["args"]
