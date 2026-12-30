# LLM Gateway Mini: FastAPI Gateway for Multiple LLM Providers

[![CI](https://github.com/BoilerShelf/llm-gateway-mini/actions/workflows/ci.yml/badge.svg)](https://github.com/BoilerShelf/llm-gateway-mini/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A FastAPI LLM gateway: one endpoint in front of several LLM providers, with one request shape, retry on temporary errors, one fallback model and a usage log with tokens and cost. It is a small backend for developers who want to see how to route requests across OpenAI, Anthropic, Google and Groq before building their own gateway.

You bring the model: add your own API key, or plug in your own LangChain or LlamaIndex model. Without a key the app still starts, and a chat request returns a clear error that names the variable to set.

Need the full application? See [BoilerShelf AI SaaS Core](https://www.boilershelf.com/store/micro-saas-products/boilershelf-ai-saas-core?utm_source=github&utm_medium=readme&utm_campaign=llm-gateway-mini).

## Example: LLM gateway with retry and fallback

A real run: the requested model pointed at an address where nothing listens, and the fallback was set to the `google` row (`gemini-3.5-flash-lite`). See [See a retry and a fallback](#see-a-retry-and-a-fallback) for how to try it.

```json
{
  "request_id": "req_a510030f50c44cfc",
  "content": "Hello! How can I help you today?",
  "model": "unreachable",
  "served_model": "google",
  "provider": "google_genai",
  "attempts": 3,
  "used_fallback": true,
  "usage": {"status": "reported", "input_tokens": 4, "output_tokens": 9, "cost_usd": "0.0000237"}
}
```

The server log for the same request:

```text
WARNING app.services.gateway: req_a510030f50c44cfc attempt 1 on unreachable failed: OpenAIConnectionError status=None temporary=True
WARNING app.services.gateway: req_a510030f50c44cfc attempt 2 on unreachable failed: OpenAIConnectionError status=None temporary=True
```

## Features

- One request shape for every model. A client picks a model by id from a list you control.
- Retry for temporary errors only: timeouts, connection errors, `408`, `409`, `429` and `5xx`. A bad key or a bad request fails at once.
- `Retry-After` honoured, a timeout for each attempt and a deadline for the whole request.
- One fallback model when the requested one keeps failing.
- The libraries' own retries switched off, so `attempts` counts real requests.
- Cost computed from per-model prices with decimal arithmetic and stored on each usage record.
- A provider folder: LangChain providers by name, LlamaIndex, or your own model, all behind one small interface.

**Stack:** Python 3.12, FastAPI, LangChain, LlamaIndex (optional), Docker Compose, pytest.

## Quick start: run the LLM gateway locally

Needs Docker and an API key from your model provider.

```bash
git clone https://github.com/BoilerShelf/llm-gateway-mini.git
cd llm-gateway-mini
cp backend/.env.example backend/.env
```

Open `backend/.env` and set `OPENAI_API_KEY`. The default models are OpenAI ones; for another provider see [Choose a model](#choose-a-model). Then:

```bash
docker compose up
```

The API listens on http://localhost:8000. Send a message:

```bash
curl -X POST http://localhost:8000/api/v1/gateway/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explain an LLM gateway in one sentence."}]}'
```

The reply holds the text, which model served it, how many attempts it took, and the tokens and cost. `curl http://localhost:8000/api/v1/usage` shows the log. Interactive API docs are at http://localhost:8000/docs.

Without a key the chat request returns `400` with `PROVIDER_KEY_MISSING`.

## API: gateway, models and usage endpoints

### `POST /api/v1/gateway/chat`

```json
{"model": "openai-main", "messages": [{"role": "user", "content": "Say hello."}]}
```

`model` is optional and defaults to `DEFAULT_MODEL`. Send 1 to 20 messages with the roles `system`, `user` or `assistant`, each 1 to 4,000 characters and not blank. The reply is not streamed.

A successful reply looks like the [example output](#example-llm-gateway-with-retry-and-fallback) above. `model` is the id that was asked for and `served_model` the one that answered.

`usage.status` is `unavailable`, with `null` tokens and cost, when a model reports no usage. A model without a price reports tokens and `"cost_usd": null`.

| Status | `error.code` | Cause |
|---|---|---|
| `422` | `VALIDATION_ERROR` | The request body is not valid |
| `422` | `UNKNOWN_MODEL` | No model with that id in the list |
| `400` | `PROVIDER_KEY_MISSING` | No key for the provider. The message names the variable |
| `400` | `PROVIDER_PACKAGE_MISSING` | The provider's package is not installed. The message names the command |
| `400` | `PROVIDER_UNKNOWN` | The row's `provider` is not a known value |
| `400` | `MODEL_FACTORY_INVALID` | A custom factory cannot be loaded or does not return a model |
| `502` | `PROVIDER_REJECTED` | An error a retry cannot fix: wrong key, wrong model id, invalid request, or an error the gateway does not recognise |
| `502` | `GATEWAY_UNAVAILABLE` | Temporary errors on every model that was tried |
| `504` | `PROVIDER_TIMEOUT` | The last attempt ran out of time |

All errors have the shape `{"error": {"code": "...", "message": "...", "details": {...}}}`. For `502` and `504`, `details` holds `request_id`, `attempts` and `used_fallback`. Text from the provider's own error is not passed to the client.

### `GET /api/v1/models`

The model list with prices, the date each price was read, which rows are the default and the fallback, and `available`: whether the key and the package are there. No call is made to find out, so `available` does not mean the key is accepted. A custom row always shows `true`.

### `GET /api/v1/usage?page=1&page_size=20`

Records newest first (`page_size` up to 100) and totals since the start. Each record has the request id, time, requested and served model, provider, status, attempts, whether the fallback was used, tokens, cost, latency and error code. `totals.requests_without_cost` counts successful requests that `totals.cost_usd` does not include. The response carries the note `Kept in memory. Cleared on restart.`

`GET /health` returns `{"status": "ok"}`.

## How it works: retry, fallback and cost

```text
client --POST {model, messages}--> /api/v1/gateway/chat
                                      |
                      requested model: attempt, retry on a temporary error
                                      |  still failing
                      fallback model:  attempt, retry on a temporary error
                                      |
                      reply, or error  --> one usage record (tokens, cost, attempts)
```

The gateway tries the requested model, then `FALLBACK_MODEL` if it is a different one. Each gets `1 + MAX_RETRIES` attempts. Before a retry it waits for the provider's `Retry-After`, or a random 0.1 to 0.3 seconds, whichever is longer. If that wait does not fit in the time left, it moves on to the next model. An error that is not temporary ends the request without a retry or a fallback, because a second model would hide a mistake you need to see. If the fallback is not set up (no key, for example), the request reports the first model's failure.

Each library raises its own errors. `backend/app/services/errors.py` reduces them to one question, whether a retry is worth it: the HTTP status when there is one, otherwise the type of the error. The loop is in `backend/app/services/gateway.py`.

Two things to know about money. A retry after a timeout can be billed twice, because the provider may have finished the first call. And a client that disconnects does not cancel a call that is already running.


## Choose a model

Clients can call only the models listed in `backend/models.json`. The shipped rows:

| id | `provider` | Needs |
|---|---|---|
| `openai-main` (default), `openai-backup` (fallback) | `openai` | `OPENAI_API_KEY` |
| `anthropic` | `anthropic` | `ANTHROPIC_API_KEY` and the `anthropic` extra |
| `google` | `google_genai` | `GOOGLE_API_KEY` and the `google` extra |
| `groq` | `groq` | `GROQ_API_KEY` and the `groq` extra |
| `llamaindex-openai` | `llamaindex:openai` | `OPENAI_API_KEY` and the `llamaindex` extra |

Only OpenAI is installed by default. Add extras with Docker like this:

```bash
EXTRAS="--extra anthropic --extra groq" docker compose up --build
```

or without Docker with `uv sync --extra anthropic --extra groq`. To use another provider by default, set `DEFAULT_MODEL` and `FALLBACK_MODEL` to ids from the list.

Each provider is sent only its own key.

**What has been checked.** The tests run each of the five built-in providers' real libraries against a fake server on the same machine: one attempt is one request, token usage is read, and failures are classified. Against the provider itself, the `openai-main`, `openai-backup` and `google` rows have answered requests, and the fallback from an unreachable row has answered from `openai-backup` and from `google`. The other rows have not been run against their providers by the kit's authors, so confirm your key and model ids on first use.

### The model list and prices

```json
{
  "id": "openai-main",
  "provider": "openai",
  "model": "gpt-6-luna",
  "input_price_per_million": "0.10",
  "output_price_per_million": "0.50",
  "price_read_on": "2026-12-03"
}
```

Prices are US dollars per million tokens. **They are examples**: standard rates read from each provider's pages on the date in the row, and they change. Check them before you rely on a cost. The cost is `input tokens x input price + output tokens x output price`. It ignores discounts for cached input, higher rates for very long prompts, and calls that failed or timed out but were still billed. It is an estimate, not your invoice.

- Leave the prices out for a model you have no price for; its cost is then `null`.
- `base_url` points an `openai` or `llamaindex:openai` row at an OpenAI-compatible server. `llamaindex:openai` accepts OpenAI model names only, so use `openai` for other names.
- The list is read at start. After an edit run `docker compose restart`. The app does not start if the list is invalid or `DEFAULT_MODEL` or `FALLBACK_MODEL` is not in it.

### Your own model

Add a row with `"provider": "custom"` and `"factory": "module:function"`:

```json
{"id": "local", "provider": "custom", "factory": "my_models:build_model"}
```

The function takes no arguments and returns a LangChain chat model or a LlamaIndex LLM. Put the module in `backend/` and rebuild with `docker compose up --build`.

```python
# backend/my_models.py
from langchain_openai import ChatOpenAI


def build_model():
    # Inside Docker, localhost is the container. Use an address the container can reach.
    return ChatOpenAI(
        model="<model id>",
        base_url="http://host.docker.internal:11434/v1",
        api_key="unused",
        max_retries=0,  # let the gateway do the retrying
    )
```

For your own model:

- Switch off its own retries, or `attempts` will count fewer requests than were sent.
- It needs real async support. A LlamaIndex LLM that only blocks stops the whole server until it returns, and the timeouts cannot cut it off.
- Cost needs token counts from the model and prices in its row.
- It reads its own keys. Docker passes `backend/.env` into the container; without Docker, export the variables in your shell.

A LlamaIndex LLM needs the `llamaindex` extra.

### Add a provider

A provider is a small class in `backend/app/providers/` with two methods: `build(settings, target)` returns a LangChain chat model, and `is_available(settings, target)` says whether it is set up. Add it to `REGISTRY` in `backend/app/providers/__init__.py`, and a row with `"provider": "<family>:<choice>"` reaches it.

## See a retry and a fallback

Add a row that points at an address where nothing listens, to the `models` list in `backend/models.json`:

```json
{"id": "unreachable", "provider": "openai", "model": "gpt-6-luna", "base_url": "http://localhost:9/v1"}
```

```bash
docker compose restart
curl -X POST http://localhost:8000/api/v1/gateway/chat \
  -H "Content-Type: application/json" \
  -d '{"model": "unreachable", "messages": [{"role": "user", "content": "Say hello."}]}'
```

The first model fails twice with a connection error, then the fallback answers: `"attempts": 3`, `"used_fallback": true`. This needs a working key for the fallback. The server log shows one line for each failed attempt. Remove the row when you are done.

## Configuration

All settings are environment variables, read from `backend/.env`. See `backend/.env.example`. After a change run `docker compose up -d` again.

| Variable | Default | Use |
|---|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY` | empty | One key per provider |
| `MODELS_FILE` | `models.json` | The model list, relative to `backend/` |
| `DEFAULT_MODEL` | `openai-main` | Used when a request names no model |
| `FALLBACK_MODEL` | `openai-backup` | Empty switches the fallback off |
| `MAX_RETRIES` | `1` | Retries per model, 0 to 5 |
| `ATTEMPT_TIMEOUT_SECONDS` | `20` | Raise it for slow or reasoning models |
| `TOTAL_TIMEOUT_SECONDS` | `60` | All attempts of one request |
| `USAGE_LOG_SIZE` | `500` | Records kept |
| `CORS_ORIGINS` | empty | Browser origins allowed to call the API, comma separated |

**This API has no login and spends your key.** For that reason Docker publishes it on `127.0.0.1` only and no browser origin is allowed by default. Put authentication in front of it before anyone else can reach it.

## Run without Docker

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
cd backend
cp .env.example .env      # then set OPENAI_API_KEY
uv sync
uv run uvicorn main:app --port 8000
```

With plain `pip`: `python -m venv .venv`, activate it, `pip install -e .`, then `uvicorn main:app --port 8000`.

## Tests and linting

```bash
cd backend
uv sync --extra anthropic --extra google --extra groq --extra llamaindex
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

133 tests run with no API key and no internet. Their fake models and fake server live in `backend/tests/` only. They cover retries, the fallback, `Retry-After`, both time limits, which errors are not retried, cost, the usage log, the model list, key handling, custom models, that prompt and reply text stay out of logs and records, and the five provider libraries against the fake server. Without the extras, the tests that need them are skipped. CI runs the linter, the tests and a secret scan on pull requests and on pushes to `main`.

## Project layout

```text
backend/
  main.py                    app factory, CORS, /health
  models.json                the model list and prices
  app/routers/               gateway, models and usage routes
  app/schemas/gateway.py     request and response bodies
  app/services/gateway.py    targets, attempts, time limits, usage record
  app/services/errors.py     which errors are temporary
  app/services/pricing.py    the model list and cost
  app/services/usage_log.py  the in-memory log
  app/providers/             registry, LangChain, LlamaIndex and custom providers
  app/core/                  settings and the error shape
  tests/                     fakes and tests
```

## What is not included

This is a starter that shows one pattern. It has no user interface, no streaming, no caching, no budgets or quotas, no rate limiting of your own clients, no accounts or authentication, no per-user keys or key storage, no database, no saved usage log, no background jobs, no CSV export, no dashboards, no routing by price or capability and no more than one fallback.

The usage log belongs to one process. It is empty after a restart, and several server processes would each keep their own.

## Taking it further

To use this for real you would add: authentication, a database for usage records and prices, a background worker that writes them, budgets and rate limits per user, encrypted storage for provider keys, reports on cost by month, and streaming.

## Free kit or full kit

| | This free kit | [BoilerShelf AI SaaS Core](https://www.boilershelf.com/store/micro-saas-products/boilershelf-ai-saas-core?utm_source=github&utm_medium=readme&utm_campaign=llm-gateway-mini) |
|---|---|---|
| Interface | API only | Next.js dashboard |
| Providers | LangChain providers, LlamaIndex or your own model | OpenAI, Anthropic, Gemini and Groq |
| Usage records | Kept in memory, empty after a restart | Cost tracking with price history and CSV export |
| Keys | Set in `backend/.env` | Provider key manager, encrypted at rest |
| Accounts | None | Users and roles; multi-tenant billing in one edition |

The full kit column comes from its product page. Editions differ.

## FAQ
**Does it need an API key?**
Yes, for a real model: set the key for the provider you call, or plug in a local model through a `custom` row. Without a key the app starts and a chat request returns a clear error.

**Which errors are retried?**
Only temporary ones: timeouts, connection errors, `408`, `409`, `429` and `5xx`. A bad key or a bad request fails at once, and `Retry-After` is honoured.

**Are the costs exact?**
No. The cost is an estimate from the prices in `backend/models.json`, which are examples read on a given date. Check them before you rely on a cost.

**Can I use it in a commercial project?**
Yes. It is MIT licensed. Add authentication first: the API has no login and spends your key.

## Learn more
- Guide: [Build a FastAPI LLM Gateway for Multiple Providers](https://www.boilershelf.com/articles/llm-gateway-fastapi-multiple-providers?utm_source=github&utm_medium=readme&utm_campaign=llm-gateway-mini)
- Full application: [BoilerShelf AI SaaS Core](https://www.boilershelf.com/store/micro-saas-products/boilershelf-ai-saas-core?utm_source=github&utm_medium=readme&utm_campaign=llm-gateway-mini) is paid source code for a complete AI SaaS foundation.
- All kits: [boilershelf.com](https://www.boilershelf.com/?utm_source=github&utm_medium=readme&utm_campaign=llm-gateway-mini)

## Contributing
Bug reports and small fixes are welcome. Please open an issue before a large change.

## License

MIT. See [LICENSE](LICENSE).
