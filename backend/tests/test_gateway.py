"""Routing, retries, fallback, time limits and what each request records."""

import asyncio
import logging
from decimal import Decimal

import pytest

from app.core.exceptions import AppError
from tests.conftest import make_target
from tests.fakes import StatusError


async def test_reply_with_tokens_and_cost(harness):
    app = harness()
    response = await app.chat()
    assert response.status_code == 200
    body = response.json()
    assert body.pop("request_id").startswith("req_")
    assert body == {
        "content": "Hello.",
        "model": "main",
        "served_model": "main",
        "provider": "openai",
        "attempts": 1,
        "used_fallback": False,
        # 9 x 1.00 / 1e6 + 2 x 5.00 / 1e6
        "usage": {
            "status": "reported",
            "input_tokens": 9,
            "output_tokens": 2,
            "cost_usd": "0.000019",
        },
    }


async def test_requested_model_and_roles_reach_the_provider(harness):
    app = harness()
    messages = [
        {"role": "system", "content": "Be short."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Again"},
    ]
    response = await app.request(
        "POST", "/api/v1/gateway/chat", json={"model": "backup", "messages": messages}
    )
    assert response.json()["served_model"] == "backup"
    sent = app.models["backup"].calls[0]
    assert [(m.type, m.content) for m in sent] == [
        ("system", "Be short."),
        ("human", "Hi"),
        ("ai", "Hello"),
        ("human", "Again"),
    ]
    assert app.models["main"].calls == []


async def test_temporary_error_is_retried_on_the_same_model(harness):
    app = harness(main=(StatusError(429), "Hello."))
    body = (await app.chat()).json()
    assert (body["attempts"], body["used_fallback"], body["served_model"]) == (2, False, "main")
    assert app.waits == [0.1]


async def test_fallback_after_the_retries(harness):
    app = harness(main=(StatusError(503),))
    body = (await app.chat()).json()
    assert body["content"] == "From the backup."
    assert (body["attempts"], body["used_fallback"], body["served_model"]) == (3, True, "backup")
    assert (len(app.models["main"].calls), len(app.models["backup"].calls)) == (2, 1)
    record = (await app.usage())["items"][0]
    assert (record["requested_model"], record["served_model"]) == ("main", "backup")


async def test_max_retries_applies_to_each_model(harness):
    app = harness(main=(StatusError(503),), backup=(StatusError(503),), max_retries=2)
    error = (await app.chat()).json()["error"]
    assert error["details"]["attempts"] == 6


async def test_everything_down(harness):
    app = harness(main=(StatusError(503),), backup=(ConnectionError(),))
    response = await app.chat()
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "GATEWAY_UNAVAILABLE"
    assert error["details"]["attempts"] == 4
    assert error["details"]["used_fallback"] is True
    usage = await app.usage()
    assert usage["total"] == 1
    record = usage["items"][0]
    assert record["status"] == "failed"
    assert record["error_code"] == "GATEWAY_UNAVAILABLE"
    assert record["served_model"] is None
    assert record["cost_usd"] is None
    assert record["request_id"] == error["details"]["request_id"]
    assert usage["totals"]["failed_requests"] == 1


@pytest.mark.parametrize("fallback", ["", "main"])
async def test_no_fallback_configured(harness, fallback):
    app = harness(main=(StatusError(500),), fallback_model=fallback)
    error = (await app.chat()).json()["error"]
    assert error["code"] == "GATEWAY_UNAVAILABLE"
    assert error["details"] | {"request_id": ""} == {
        "request_id": "",
        "attempts": 2,
        "used_fallback": False,
    }
    assert app.models["backup"].calls == []


@pytest.mark.parametrize("error", [StatusError(400), StatusError(401), ValueError("odd")])
async def test_other_errors_fail_at_once(harness, error):
    app = harness(main=(error,))
    response = await app.chat()
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "PROVIDER_REJECTED"
    assert response.json()["error"]["details"]["attempts"] == 1
    assert app.models["backup"].calls == []
    assert app.waits == []


async def test_retry_after_is_honoured(harness):
    app = harness(main=(StatusError(429, {"retry-after": "7"}), "Hello."))
    await app.chat()
    assert app.waits == [7.0]


async def test_retry_after_beyond_the_deadline_skips_to_the_fallback(harness):
    app = harness(main=(StatusError(429, {"retry-after": "600"}),))
    body = (await app.chat()).json()
    assert (body["attempts"], body["served_model"]) == (2, "backup")
    assert app.waits == []


async def test_attempt_timeout_then_fallback(harness):
    app = harness(main=("hang",), attempt_timeout_seconds=0.02)
    body = (await app.chat()).json()
    assert (body["attempts"], body["served_model"]) == (3, "backup")


async def test_timeouts_everywhere_give_504(harness):
    app = harness(main=("hang",), backup=("hang",), attempt_timeout_seconds=0.02)
    response = await app.chat()
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "PROVIDER_TIMEOUT"


async def test_total_deadline_stops_further_attempts(harness):
    app = harness(main=(StatusError(503),), total_timeout_seconds=10, max_retries=5)

    async def slow_wait(seconds: float) -> None:
        app.now += 4

    app.gateway._sleep = slow_wait
    response = await app.chat()
    # Waits end at 4, 8 and 12 seconds: three attempts, and none left for the fallback.
    assert response.json()["error"]["details"]["attempts"] == 3
    assert app.models["backup"].calls == []
    assert response.json()["error"]["code"] == "GATEWAY_UNAVAILABLE"


async def test_attempt_is_cut_by_the_remaining_deadline(harness):
    app = harness(main=("hang",), attempt_timeout_seconds=30, total_timeout_seconds=0.02)

    ticks = iter([0.0, 0.0, 0.0])
    app.gateway._clock = lambda: next(ticks, 1.0)
    async with asyncio.timeout(5):  # without the cut the attempt would last 30 seconds
        response = await app.chat()
    assert response.status_code == 504
    assert response.json()["error"]["details"]["attempts"] == 1


async def test_setup_error_on_the_requested_model(harness):
    app = harness(main=AppError("PROVIDER_KEY_MISSING", "Set the key.", status_code=400))
    response = await app.chat()
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "PROVIDER_KEY_MISSING"
    assert app.models["backup"].calls == []
    record = (await app.usage())["items"][0]
    assert (record["attempts"], record["error_code"]) == (0, "PROVIDER_KEY_MISSING")


async def test_unusable_fallback_reports_the_first_failure(harness):
    app = harness(
        main=(StatusError(503),),
        backup=AppError("PROVIDER_KEY_MISSING", "Set the key.", status_code=400),
    )
    error = (await app.chat()).json()["error"]
    assert error["code"] == "GATEWAY_UNAVAILABLE"
    assert error["details"]["attempts"] == 2
    assert error["details"]["used_fallback"] is False


async def test_model_that_cannot_be_built_is_rejected(harness):
    app = harness(main=TypeError("unexpected setting"))
    response = await app.chat()
    assert response.json()["error"]["code"] == "PROVIDER_REJECTED"
    assert (await app.usage())["total"] == 1


async def test_no_usage_reported(harness):
    app = harness()
    app.models["main"].usage = None
    usage = (await app.chat()).json()["usage"]
    assert usage == {
        "status": "unavailable",
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }
    assert (await app.usage())["totals"]["requests_without_cost"] == 1


async def test_no_price(harness):
    catalog = {
        "main": make_target("main", input_price_per_million=None),
        "backup": make_target("backup"),
    }
    app = harness(catalog=catalog)
    usage = (await app.chat()).json()["usage"]
    assert (usage["status"], usage["input_tokens"], usage["cost_usd"]) == ("reported", 9, None)


async def test_cost_is_priced_by_the_model_that_served(harness):
    catalog = {
        "main": make_target("main"),
        "backup": make_target(
            "backup",
            input_price_per_million=Decimal("100"),
            output_price_per_million=Decimal("0"),
        ),
    }
    app = harness(main=(StatusError(503),), catalog=catalog)
    assert (await app.chat()).json()["usage"]["cost_usd"] == "0.0009"


async def test_a_price_change_does_not_change_old_records(harness):
    app = harness()
    await app.chat()
    app.catalog["main"] = make_target("main", input_price_per_million=Decimal("1000"))
    await app.chat()
    usage = await app.usage()
    assert [item["cost_usd"] for item in usage["items"]] == ["0.00901", "0.000019"]
    assert usage["totals"]["cost_usd"] == "0.009029"


async def test_usage_pages_totals_and_bound(harness):
    app = harness(usage_log_size=3)
    ids = [(await app.chat()).json()["request_id"] for _ in range(5)]
    first = await app.usage("?page_size=2")
    second = await app.usage("?page=2&page_size=2")
    assert [i["request_id"] for i in first["items"] + second["items"]] == ids[:1:-1]
    assert first["total"] == 3
    # Totals count every request since the start, also those that dropped out of the log.
    assert first["totals"]["requests"] == 5
    assert first["totals"]["input_tokens"] == 45
    assert first["note"] == "Kept in memory. Cleared on restart."


@pytest.mark.parametrize("query", ["?page=0", "?page_size=0", "?page_size=101"])
async def test_usage_paging_limits(harness, query):
    response = await harness().request("GET", f"/api/v1/usage{query}")
    assert response.status_code == 422


async def test_unknown_model(harness):
    app = harness()
    response = await app.chat(model="nope")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL"
    assert (await app.usage())["total"] == 0


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"messages": []},
        {"messages": [{"role": "user", "content": "  "}]},
        {"messages": [{"role": "user", "content": "x" * 4001}]},
        {"messages": [{"role": "tool", "content": "x"}]},
        {"messages": [{"role": "user", "content": "x"}] * 21},
        {"messages": [{"role": "user", "content": "x"}], "base_url": "http://elsewhere"},
    ],
)
async def test_invalid_requests(harness, body):
    app = harness()
    response = await app.request("POST", "/api/v1/gateway/chat", json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert app.models["main"].calls == []


async def test_a_web_page_cannot_send_a_request_without_preflight(harness):
    """A browser sends text/plain across origins without asking first. It must not be read."""
    app = harness()
    response = await app.request(
        "POST",
        "/api/v1/gateway/chat",
        content='{"messages": [{"role": "user", "content": "spend"}]}',
        headers={"Content-Type": "text/plain", "Origin": "https://elsewhere.example"},
    )
    assert response.status_code == 422
    assert "access-control-allow-origin" not in response.headers
    assert app.models["main"].calls == []


async def test_no_prompt_or_reply_text_in_logs_or_records(harness, caplog):
    caplog.set_level(logging.DEBUG)
    app = harness(main=(StatusError(503), StatusError(503)), backup=("REPLY-TEXT",))
    await app.chat("PROMPT-TEXT")
    app.models["main"].script = [StatusError(400)]
    app.models["main"].calls = []
    await app.chat("PROMPT-TEXT")
    seen = caplog.text + (await app.request("GET", "/api/v1/usage")).text
    assert "StatusError status=503" in seen
    for secret in ("PROMPT-TEXT", "REPLY-TEXT", "SECRET-PROMPT-ECHO"):
        assert secret not in seen
