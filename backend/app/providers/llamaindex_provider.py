"""LlamaIndex providers: `llamaindex:openai`, and the wrapper all LlamaIndex models use.

llama-index-core is imported only when a LlamaIndex model is called, so the rest of the app
does not need it installed. Install it with: uv sync --extra llamaindex
"""

import importlib
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.core.config import Settings
from app.core.exceptions import AppError
from app.providers.base import Provider, api_key, installed, require_key
from app.services.pricing import Target

_ROLES = {"human": "user", "ai": "assistant", "system": "system"}

# choice -> (module, class). Add a line here to support another LlamaIndex LLM class.
LLAMAINDEX_LLMS = {"openai": ("llama_index.llms.openai", "OpenAI")}


def _usage(additional_kwargs: dict[str, Any]) -> dict[str, int] | None:
    """Token counts as LlamaIndex LLMs report them, if they do."""
    sent = additional_kwargs.get("prompt_tokens")
    received = additional_kwargs.get("completion_tokens")
    if not isinstance(sent, int) or not isinstance(received, int):
        return None
    return {"input_tokens": sent, "output_tokens": received, "total_tokens": sent + received}


class LlamaIndexChatModel(BaseChatModel):
    """Presents a LlamaIndex LLM as a LangChain chat model."""

    llm: Any

    @property
    def _llm_type(self) -> str:
        return "llamaindex"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Use the async methods: this wrapper wraps an async LLM.")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        from llama_index.core.llms import ChatMessage

        converted = [ChatMessage(role=_ROLES.get(m.type, "user"), content=m.text) for m in messages]
        response = await self.llm.achat(converted)
        reply = AIMessage(
            content=response.message.content or "",
            usage_metadata=_usage(response.additional_kwargs),
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])


class LlamaIndexProvider(Provider):
    def build(self, settings: Settings, target: Target) -> BaseChatModel:
        location = LLAMAINDEX_LLMS.get(self.choice)
        if location is None:
            raise AppError(
                "PROVIDER_UNKNOWN",
                f"{target.provider!r} (model id {target.id!r}) is not supported. "
                f"Use llamaindex:{' or llamaindex:'.join(LLAMAINDEX_LLMS)}, or custom.",
                status_code=400,
            )
        key = api_key(settings, self.choice)
        require_key(key, self.choice)
        try:
            module_name, class_name = location
            llm_class = getattr(importlib.import_module(module_name), class_name)
        except ImportError as error:
            raise AppError(
                "PROVIDER_PACKAGE_MISSING",
                "LlamaIndex is not installed. Run: uv sync --extra llamaindex",
                status_code=400,
            ) from error
        # max_retries=0: the gateway does the retrying.
        options: dict[str, Any] = {"model": target.model, "api_key": key, "max_retries": 0}
        if target.base_url:
            options["api_base"] = target.base_url
        return LlamaIndexChatModel(llm=llm_class(**options))

    def is_available(self, settings: Settings, target: Target) -> bool:
        location = LLAMAINDEX_LLMS.get(self.choice)
        if location is None or not api_key(settings, self.choice):
            return False
        return installed(location[0])
