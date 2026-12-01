"""A scripted chat model for deterministic graph tests, with no API calls.

LangChain's built-in fake chat models do not support ``bind_tools``, which the agent
needs, so this one returns a fixed list of replies in order and accepts tools.
"""

from typing import Any, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class ScriptedChatModel(BaseChatModel):
    replies: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop: Optional[list[str]] = None, run_manager=None, **kwargs: Any) -> ChatResult:
        if len(self.calls) >= len(self.replies):
            raise AssertionError(f"Model called {len(self.calls) + 1} times but only {len(self.replies)} replies were scripted.")
        self.calls.append(list(messages))
        reply = self.replies[len(self.calls) - 1]
        return ChatResult(generations=[ChatGeneration(message=reply.model_copy())])

    def bind_tools(self, tools, **kwargs: Any):
        return self

    def with_structured_output(self, schema, *, include_raw: bool = False, method: Optional[str] = None, **kwargs: Any):
        return super().with_structured_output(schema, include_raw=include_raw, **kwargs)


_counter = 0


def tool_call(name: str, **args: Any) -> dict:
    global _counter
    _counter += 1
    return {"name": name, "args": args, "id": f"call_{_counter}", "type": "tool_call"}


def calls(*tool_calls: dict, text: str = "") -> AIMessage:
    return AIMessage(content=text, tool_calls=list(tool_calls))


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


def final_answer(summary: str, claims: list[dict], enough_evidence: bool = True) -> AIMessage:
    """The structured-output reply: a call to the AgentAnswer tool."""
    return calls(tool_call("AgentAnswer", summary=summary, claims=claims, enough_evidence=enough_evidence))
