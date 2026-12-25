"""The model list, the models route, the settings and the providers."""

import json
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from app.core.config import BACKEND_DIR, Settings
from app.core.exceptions import AppError
from app.providers import base, build_chat_model, is_available
from app.services.pricing import ModelsFileError, Target, cost_usd, load_catalog
from main import create_app
from tests.conftest import make_settings, make_target

ROW = {"id": "a", "provider": "openai", "model": "m"}


def write(tmp_path: Path, rows: list | str) -> Path:
    path = tmp_path / "models.json"
    path.write_text(rows if isinstance(rows, str) else json.dumps({"models": rows}))
    return path


def test_shipped_model_list():
    catalog = load_catalog(BACKEND_DIR / "models.json")
    assert {"openai-main", "openai-backup"} <= set(catalog)
    assert {row.provider for row in catalog.values()} == {
        "openai",
        "anthropic",
        "google_genai",
        "groq",
        "llamaindex:openai",
    }
    for row in catalog.values():
        assert row.input_price_per_million is not None and row.price_read_on is not None


def test_json_numbers_stay_exact(tmp_path):
    path = write(
        tmp_path,
        '{"models": [{"id": "a", "provider": "openai", "model": "m",'
        ' "input_price_per_million": 0.1, "output_price_per_million": 0.2}]}',
    )
    row = load_catalog(path)["a"]
    assert cost_usd(row, 1, 1) == Decimal("0.0000003")


@pytest.mark.parametrize(
    "rows",
    [
        "not json",
        [],
        [ROW, ROW],
        [{**ROW, "input_price_per_million": "-1"}],
        [{**ROW, "model": ""}],
        [{"id": "a", "provider": "custom"}],
        [{**ROW, "provider": "anthropic", "base_url": "http://x"}],
        [{**ROW, "price": "1"}],
    ],
)
def test_bad_model_list(tmp_path, rows):
    with pytest.raises(ModelsFileError):
        load_catalog(write(tmp_path, rows))


@pytest.mark.parametrize("values", [{"default_model": "x"}, {"fallback_model": "x"}])
def test_app_does_not_start_on_an_unlisted_default(values):
    with pytest.raises(ModelsFileError):
        create_app(Settings(_env_file=None, **values))


def test_settings_come_from_the_env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text("ANTHROPIC_API_KEY=from-file\nFALLBACK_MODEL=\n")
    settings = Settings(_env_file=path)
    assert settings.anthropic_api_key.get_secret_value() == "from-file"
    assert settings.fallback_model == ""
    assert "from-file" not in repr(settings)


def test_env_example_has_no_values_for_keys_and_matches_the_defaults():
    example = BACKEND_DIR / ".env.example"
    lines = [x for x in example.read_text().splitlines() if x and not x.startswith("#")]
    assert all(line.endswith("=") for line in lines if "API_KEY" in line)
    assert Settings(_env_file=example) == Settings(_env_file=None)


def test_no_key_at_all():
    """The shipped app with no key: it starts, says what is missing and lists nothing usable."""
    client = TestClient(create_app(Settings(_env_file=None)))
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post(
        "/api/v1/gateway/chat", json={"messages": [{"role": "user", "content": "Hi"}]}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "PROVIDER_KEY_MISSING"
    assert "OPENAI_API_KEY" in response.json()["error"]["message"]
    models = client.get("/api/v1/models").json()["models"]
    assert not any(row["available"] for row in models)
    assert models[0] == {
        "id": "openai-main",
        "provider": "openai",
        "model": "gpt-6-luna",
        "input_price_per_million": "0.10",
        "output_price_per_million": "0.50",
        "price_read_on": "2026-12-03",
        "available": False,
        "is_default": True,
        "is_fallback": False,
    }


def test_one_key_makes_only_its_provider_available():
    client = TestClient(create_app(Settings(_env_file=None, openai_api_key="k")))
    rows = client.get("/api/v1/models").json()["models"]
    available = {row["id"] for row in rows if row["available"]}
    assert {"openai-main", "openai-backup"} <= available
    assert not available & {"anthropic", "google", "groq"}


def test_cors_is_off_unless_set():
    preflight = {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"}
    off = TestClient(create_app(Settings(_env_file=None)))
    on = TestClient(create_app(Settings(_env_file=None, cors_origins="http://localhost:3000")))
    url = "/api/v1/gateway/chat"
    assert "access-control-allow-origin" not in off.options(url, headers=preflight).headers
    assert on.options(url, headers=preflight).headers["access-control-allow-origin"] == (
        "http://localhost:3000"
    )


@pytest.mark.parametrize(
    ("provider", "variable"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("langchain:openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("google_genai", "GOOGLE_API_KEY"),
        ("groq", "GROQ_API_KEY"),
        ("llamaindex:openai", "OPENAI_API_KEY"),
    ],
)
def test_missing_key_names_the_variable(provider, variable):
    with pytest.raises(AppError) as error:
        build_chat_model(make_settings(), make_target("t", provider=provider))
    assert error.value.code == "PROVIDER_KEY_MISSING"
    assert variable in error.value.message


@pytest.mark.parametrize("provider", ["nonsense", "llamaindex:other"])
def test_unknown_provider(provider):
    target = make_target("t", provider=provider)
    with pytest.raises(AppError) as error:
        build_chat_model(make_settings(), target)
    assert error.value.code == "PROVIDER_UNKNOWN"
    assert not is_available(make_settings(), target)


def test_missing_package(monkeypatch):
    def refuse(*args, **kwargs):
        raise ImportError("not installed")

    monkeypatch.setattr("app.providers.langchain_provider.init_chat_model", refuse)
    monkeypatch.setattr(base, "find_spec", lambda name: None)
    settings = make_settings(groq_api_key="k")
    target = make_target("t", provider="groq")
    with pytest.raises(AppError) as error:
        build_chat_model(settings, target)
    assert error.value.code == "PROVIDER_PACKAGE_MISSING"
    assert "uv sync --extra groq" in error.value.message
    assert not is_available(settings, target)


def custom(factory: str) -> Target:
    return Target(id="mine", provider="custom", factory=f"tests.factory_models:{factory}")


async def test_custom_langchain_model():
    model = build_chat_model(make_settings(), custom("langchain_model"))
    reply = await model.ainvoke([HumanMessage(content="Hi")])
    assert reply.text == "from my own LangChain model"


async def test_custom_llamaindex_model_without_usage():
    pytest.importorskip("llama_index.core")
    model = build_chat_model(make_settings(), custom("llamaindex_model"))
    reply = await model.ainvoke([HumanMessage(content="Hi")])
    assert reply.text
    assert reply.usage_metadata is None


@pytest.mark.parametrize("factory", ["not_a_model", "broken", "missing"])
def test_bad_factory(factory):
    with pytest.raises(AppError) as error:
        build_chat_model(make_settings(), custom(factory))
    assert error.value.code == "MODEL_FACTORY_INVALID"
