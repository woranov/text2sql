"""Read teacher turns without modifying the recorded LangChain messages."""

import re
from collections.abc import Iterator, Sequence

from langchain.messages import AIMessage, AnyMessage, ToolMessage

TERMINAL_TOOLS = {"note_columns", "submit_sql"}
RETRY = "format_retry"
REASONING = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)
PROTOCOL = re.compile(
    r"</?(?:think|thinking|tool_call|function|parameter|reasoning|answer|submit|note)\b|\b(?:note_columns|submit_sql)\b"
)


def reasoning(message: AIMessage) -> str:
    """Only the explicit task reasoning belongs in the student conversation."""
    match = REASONING.fullmatch(message.text.strip())
    if not match:
        return ""
    body = match[1].strip()
    if PROTOCOL.search(body) or body.count("```") % 2:
        return ""
    return body


def turns(messages: Sequence[AnyMessage]) -> Iterator[tuple[AIMessage, list[ToolMessage]]]:
    """Pair calls with their observations. A format retry supersedes its rejected response."""
    i = 0
    while i < len(messages):
        message = messages[i]
        i += 1
        if isinstance(message, ToolMessage):
            raise ValueError(f"Unexpected tool observation {message.tool_call_id}")
        if not isinstance(message, AIMessage):
            continue
        if i < len(messages) and messages[i].type == "human" and messages[i].name == RETRY:
            continue

        observations = []
        while i < len(messages) and isinstance(messages[i], ToolMessage):
            observations.append(messages[i])
            i += 1
        ids = [c["id"] for c in message.tool_calls]
        if (
            not ids
            or len(set(ids)) != len(ids)
            or len(ids) != len(observations)
            or set(ids) != {tool.tool_call_id for tool in observations}
        ):
            raise ValueError(f"Unmatched tool calls in teacher message {message.id}")
        if any(call["name"] in TERMINAL_TOOLS for call in message.tool_calls):
            if len(message.tool_calls) != 1:
                raise ValueError("Stage completion must be a separate tool call.")
            if observations[0].status == "error":
                continue
        yield message, observations
