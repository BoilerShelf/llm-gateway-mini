"""The real provider libraries against a fake HTTP server on this machine.

This checks, per library: one attempt is one request, the key sent is that provider's own,
token usage arrives, and each kind of failure is read as temporary or not.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import HumanMessage

from app.providers import build_chat_model
from app.services.errors import as_transient
from app.services.pricing import Target
from tests.conftest import make_settings

OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-6-luna",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello."}}
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
}
ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Hello."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 9, "output_tokens": 2},
}
GOOGLE_REPLY = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "Hello."}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "totalTokenCount": 11},
}

# provider -> (package it needs, model id, reply body)
PROVIDERS = {
    "openai": ("langchain_openai", "gpt-6-luna", OPENAI_REPLY),
    "anthropic": ("langchain_anthropic", "claude-haiku-5-5", ANTHROPIC_REPLY),
    "google_genai": ("langchain_google_genai", "gemini-3.5-flash-lite", GOOGLE_REPLY),
    "groq": ("langchain_groq", "openai/gpt-oss-20b", OPENAI_REPLY),
    "llamaindex:openai": ("llama_index.llms.openai", "gpt-6-luna", OPENAI_REPLY),
}
KEYS = {
    "openai_api_key": "key-of-openai",
    "anthropic_api_key": "key-of-anthropic",
    "google_api_key": "key-of-google",
    "groq_api_key": "key-of-groq",
}


class FakeServer:
    def __init__(self) -> None:
        self.status = 200
        self.body: dict = {}
        self.headers: dict[str, str] = {}
        self.requests: list[str] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", 0)))
                fake.requests.append(f"{self.path}\n{self.headers}")
                ok = fake.status == 200
                body = (
                    fake.body
                    if ok
                    else {
                        "type": "error",
                        "error": {
                            "type": "error",
                            "code": fake.status,
                            "message": "no",
                            "status": "NO",
                        },
                    }
                )
                data = json.dumps(body).encode()
                self.send_response(fake.status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                for name, value in fake.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def build(provider: str, url: str):
    package, model, _ = PROVIDERS[provider]
    pytest.importorskip(package)
    # model_construct: the models file allows base_url for OpenAI only; the tests need it for all.
    target = Target.model_construct(
        id="t", provider=provider, model=model, factory="", base_url=url
    )
    return build_chat_model(make_settings(**KEYS), target)


def base_url(provider: str, url: str) -> str:
    return f"{url}/v1" if provider.endswith("openai") else url


async def ask(model):
    async with asyncio.timeout(20):
        return await model.ainvoke([HumanMessage(content="Say hello.")])


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_reply_usage_and_key(server, provider):
    server.body = PROVIDERS[provider][2]
    reply = await ask(build(provider, base_url(provider, server.url)))
    assert reply.text == "Hello."
    assert reply.usage_metadata["input_tokens"] == 9
    assert reply.usage_metadata["output_tokens"] == 2
    assert len(server.requests) == 1
    own = "key-of-" + provider.split(":")[-1].replace("_genai", "")
    assert own in server.requests[0]
    assert server.requests[0].count("key-of-") == 1


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    ("status", "temporary"),
    [
        (400, False),
        (401, False),
        (404, False),
        (408, True),
        (409, True),
        (429, True),
        (500, True),
        (503, True),
        (529, True),
    ],
)
async def test_failures_are_one_request_and_classified(server, provider, status, temporary):
    server.status = status
    server.headers = {"retry-after": "3"}
    model = build(provider, base_url(provider, server.url))
    with pytest.raises(Exception) as failure:
        await ask(model)
    assert len(server.requests) == 1, "the library retried on its own"
    transient = as_transient(failure.value)
    assert (transient is not None) is temporary, repr(failure.value)
    if temporary:
        assert transient.retry_after_s == 3


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_unreachable_server_is_temporary(provider):
    model = build(provider, base_url(provider, "http://127.0.0.1:9"))
    with pytest.raises(Exception) as failure:
        await ask(model)
    assert as_transient(failure.value) is not None, repr(failure.value)
