"""Factories for the custom provider tests."""

from tests.fakes import ScriptedModel


def langchain_model() -> ScriptedModel:
    return ScriptedModel(script=["from my own LangChain model"])


def llamaindex_model():
    from llama_index.core.llms import MockLLM

    return MockLLM(max_tokens=3)


def not_a_model() -> str:
    return "nope"


def broken():
    raise RuntimeError("boom")
