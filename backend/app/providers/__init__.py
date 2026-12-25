"""Picks a provider from a row's `provider` value and builds the chat model.

    openai, anthropic, google_genai, groq   LangChain by name (also written langchain:openai)
    llamaindex:openai                       a LlamaIndex LLM
    custom                                  your own function, see the row's factory

To add a provider family, write a Provider subclass and add it to REGISTRY.
"""

from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.providers.base import Provider
from app.providers.custom_provider import CustomProvider
from app.providers.langchain_provider import LangChainProvider
from app.providers.llamaindex_provider import LlamaIndexProvider
from app.services.pricing import Target

REGISTRY: dict[str, type[Provider]] = {
    "langchain": LangChainProvider,
    "llamaindex": LlamaIndexProvider,
    "custom": CustomProvider,
}


def get_provider(name: str) -> Provider:
    family, separator, choice = name.partition(":")
    if separator and family in REGISTRY:
        return REGISTRY[family](choice)
    if name == "custom":
        return CustomProvider("")
    return LangChainProvider(name)  # a bare name is a LangChain provider


def build_chat_model(settings: Settings, target: Target) -> BaseChatModel:
    return get_provider(target.provider).build(settings, target)


def is_available(settings: Settings, target: Target) -> bool:
    return get_provider(target.provider).is_available(settings, target)
