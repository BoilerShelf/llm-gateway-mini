import os
from decimal import Decimal

import httpx
import pytest

from app.core.config import Settings
from app.services.gateway import Gateway
from app.services.pricing import Target
from app.services.usage_log import UsageLog
from tests.fakes import ScriptedModel

PROVIDER_ENV = (
    "OPENAI_",
    "ANTHROPIC_",
    "GOOGLE_",
    "GEMINI_",
    "GROQ_",
    "MODELS_FILE",
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
    "MAX_RETRIES",
    "ATTEMPT_TIMEOUT",
    "TOTAL_TIMEOUT",
    "USAGE_LOG",
    "CORS_",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see the developer's keys, settings or proxy."""
    for name in list(os.environ):
        if name.upper().startswith(PROVIDER_ENV) or name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


def make_settings(**values) -> Settings:
    values = {"default_model": "main", "fallback_model": "backup", **values}
    return Settings(_env_file=None, **values)


def make_target(model_id: str, **values) -> Target:
    defaults = {
        "id": model_id,
        "provider": "openai",
        "model": f"{model_id}-model",
        "input_price_per_million": Decimal("1.00"),
        "output_price_per_million": Decimal("5.00"),
    }
    return Target(**{**defaults, **values})


class Harness:
    """The real app with scripted models, a fake clock and no real waiting."""

    def __init__(self, models: dict, settings: Settings, catalog: dict[str, Target]) -> None:
        from main import create_app

        self.models = models
        self.catalog = catalog
        self.waits: list[float] = []
        self.now = 0.0
        self.app = create_app(Settings(_env_file=None))
        self.gateway = Gateway(
            settings,
            catalog,
            UsageLog(settings.usage_log_size),
            self._build,
            sleep=self._sleep,
            jitter=lambda low, high: low,
            clock=lambda: self.now,
        )
        self.app.state.gateway = self.gateway

    def _build(self, settings: Settings, target: Target):
        model = self.models[target.id]
        if isinstance(model, Exception):
            raise model
        return model

    async def _sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds

    async def request(self, method: str, url: str, **kwargs) -> httpx.Response:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    async def chat(self, content: str = "Say hello.", **body) -> httpx.Response:
        body = {"messages": [{"role": "user", "content": content}], **body}
        return await self.request("POST", "/api/v1/gateway/chat", json=body)

    async def usage(self, query: str = "") -> dict:
        return (await self.request("GET", f"/api/v1/usage{query}")).json()


@pytest.fixture
def harness():
    def build(main=("Hello.",), backup=("From the backup.",), catalog=None, **settings) -> Harness:
        models = {
            "main": main if isinstance(main, Exception) else ScriptedModel(script=list(main)),
            "backup": backup
            if isinstance(backup, Exception)
            else ScriptedModel(script=list(backup)),
        }
        catalog = catalog or {name: make_target(name) for name in models}
        return Harness(models, make_settings(**settings), catalog)

    return build
