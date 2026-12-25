"""Your own model: a row with `"provider": "custom"` and `"factory": "module:function"`.

The function takes no arguments and returns a LangChain chat model or a LlamaIndex LLM.
Put the module in backend/ (or mount it into /app in Docker).
"""

import importlib

from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.core.exceptions import AppError
from app.providers.base import Provider
from app.providers.llamaindex_provider import LlamaIndexChatModel
from app.services.pricing import Target


class CustomProvider(Provider):
    def build(self, settings: Settings, target: Target) -> BaseChatModel:
        module_name, _, function_name = target.factory.partition(":")
        try:
            model = getattr(importlib.import_module(module_name), function_name)()
        except Exception as error:  # the message names the setting; the cause is not shown
            raise AppError(
                "MODEL_FACTORY_INVALID",
                f"The factory {target.factory!r} could not be loaded. Use module:function.",
                status_code=400,
            ) from error
        if isinstance(model, BaseChatModel):
            return model
        if hasattr(model, "achat"):
            return LlamaIndexChatModel(llm=model)
        raise AppError(
            "MODEL_FACTORY_INVALID",
            "The factory must return a LangChain chat model or a LlamaIndex LLM.",
            status_code=400,
        )

    def is_available(self, settings: Settings, target: Target) -> bool:
        # The factory is not run here: it is your code and may be slow or need the network.
        return True
