"""Fakes for the tests only. The app ships no built-in model."""

import asyncio
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedModel(BaseChatModel):
    """Plays one scripted step per call; the last step repeats.

    A step is an exception to raise, "hang" (never answers) or the text of a reply.
    """

    script: list[Any]
    usage: tuple[int, int] | None = (9, 2)
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        step = self.script[min(len(self.calls), len(self.script) - 1)]
        self.calls = [*self.calls, messages]
        if isinstance(step, BaseException):
            raise step
        if step == "hang":
            await asyncio.Event().wait()
        usage = None
        if self.usage:
            sent, received = self.usage
            usage = {
                "input_tokens": sent,
                "output_tokens": received,
                "total_tokens": sent + received,
            }
        reply = AIMessage(content=step, usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=reply)])


class FakeResponse:
    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = headers


class StatusError(Exception):
    """Shaped like a provider library error that carries an HTTP status."""

    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        super().__init__("SECRET-PROMPT-ECHO the provider repeated the request")
        self.status_code = status_code
        self.response = FakeResponse(headers or {})
