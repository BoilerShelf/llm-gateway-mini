"""The gateway: pick the targets, try each within the time limits, record what happened.

Order of events for one request:
  1. Targets are the requested model, then FALLBACK_MODEL if it is a different one.
  2. Each target gets 1 + MAX_RETRIES attempts. One attempt has its own timeout, and all
     attempts together have a deadline.
  3. Only temporary errors are retried or fallen back from. A bad key or a bad request
     fails at once: falling back would hide a mistake that needs fixing.
"""

import asyncio
import logging
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from app.core.config import Settings
from app.core.exceptions import AppError
from app.services.errors import TransientProviderError, as_transient, status_of
from app.services.pricing import Target, cost_usd
from app.services.usage_log import UsageLog, UsageRecord

logger = logging.getLogger(__name__)

# Without a Retry-After header the wait before a retry is a random value in this range.
JITTER_SECONDS = (0.1, 0.3)

BuildModel = Callable[[Settings, Target], BaseChatModel]


class GatewayUnavailable(AppError):
    """Every target was tried and the failures were temporary."""

    def __init__(self, *, timed_out: bool, details: dict) -> None:
        if timed_out:
            code, message, status = "PROVIDER_TIMEOUT", "The model did not answer in time.", 504
        else:
            code, status = "GATEWAY_UNAVAILABLE", 502
            message = "No model could answer. Try again later."
        super().__init__(code, message, status_code=status, details=details)


@dataclass
class _Run:
    """What is known about one request while it is being served."""

    request_id: str
    requested: str
    target: Target
    attempts: int = 0
    used_fallback: bool = False

    def details(self) -> dict:
        return {
            "request_id": self.request_id,
            "attempts": self.attempts,
            "used_fallback": self.used_fallback,
        }


@dataclass(frozen=True)
class Result:
    content: str
    record: UsageRecord


class Gateway:
    def __init__(
        self,
        settings: Settings,
        catalog: dict[str, Target],
        usage_log: UsageLog,
        build: BuildModel,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.usage_log = usage_log
        self._build = build
        self._sleep = sleep
        self._jitter = jitter
        self._clock = clock

    def targets(self, model_id: str | None) -> list[Target]:
        requested = model_id or self.settings.default_model
        if requested not in self.catalog:
            raise AppError(
                "UNKNOWN_MODEL",
                f"There is no model {requested!r}. GET /api/v1/models lists them.",
                status_code=422,
            )
        fallback = self.settings.fallback_model
        ids = [requested] + ([fallback] if fallback and fallback != requested else [])
        return [self.catalog[i] for i in ids]

    async def chat(self, model_id: str | None, messages: list[BaseMessage]) -> Result:
        targets = self.targets(model_id)
        run = _Run(f"req_{uuid.uuid4().hex[:16]}", targets[0].id, targets[0])
        started = self._clock()
        try:
            reply = await self._serve(run, targets, messages, started)
        except AppError as error:
            self._record(run, started, error_code=error.code)
            raise
        record = self._record(run, started, reply=reply)
        return Result(reply.text, record)

    async def _serve(
        self, run: _Run, targets: list[Target], messages: list[BaseMessage], started: float
    ) -> AIMessage:
        deadline = started + self.settings.total_timeout_seconds
        failure = TransientProviderError(timed_out=True)
        for position, target in enumerate(targets):
            if deadline - self._clock() <= 0:
                break
            try:
                model = self._model(run, target)
            except AppError as error:
                if position == 0:
                    run.target = target
                    raise
                # The fallback is not set up. The caller gets the first model's failure.
                logger.warning("%s fallback %s unusable: %s", run.request_id, target.id, error.code)
                break
            run.target = target
            run.used_fallback = position > 0
            for retry in range(1 + self.settings.max_retries):
                remaining = deadline - self._clock()
                if remaining <= 0:
                    break
                run.attempts += 1
                try:
                    async with asyncio.timeout(
                        min(self.settings.attempt_timeout_seconds, remaining)
                    ):
                        return await model.ainvoke(messages)
                except Exception as error:
                    failure = self._temporary(run, error)
                if retry == self.settings.max_retries:
                    break
                wait = max(failure.retry_after_s, self._jitter(*JITTER_SECONDS))
                if wait >= deadline - self._clock():
                    break  # no time to wait and try again: go to the next target
                await self._sleep(wait)
        raise GatewayUnavailable(timed_out=failure.timed_out, details=run.details())

    def _model(self, run: _Run, target: Target) -> BaseChatModel:
        try:
            return self._build(self.settings, target)
        except AppError:
            raise
        except Exception as error:  # a library refused its settings
            logger.warning(
                "%s model %s could not be built: %s",
                run.request_id,
                target.id,
                type(error).__name__,
            )
            raise self._rejected(run) from error

    def _temporary(self, run: _Run, error: Exception) -> TransientProviderError:
        """Log the failed attempt. Return it as temporary, or raise PROVIDER_REJECTED."""
        transient = as_transient(error)
        # The error text is not logged: providers may repeat parts of the prompt in it.
        logger.warning(
            "%s attempt %d on %s failed: %s status=%s temporary=%s",
            run.request_id,
            run.attempts,
            run.target.id,
            type(error).__name__,
            status_of(error),
            transient is not None,
        )
        if transient is None:
            raise self._rejected(run) from error
        return transient

    @staticmethod
    def _rejected(run: _Run) -> AppError:
        return AppError(
            "PROVIDER_REJECTED",
            "The provider refused the request. Check the key, the model id and the request; "
            "the server log names the error type.",
            status_code=502,
            details=run.details(),
        )

    def _record(
        self,
        run: _Run,
        started: float,
        *,
        reply: AIMessage | None = None,
        error_code: str | None = None,
    ) -> UsageRecord:
        usage = reply.usage_metadata if reply else None
        sent = usage["input_tokens"] if usage else None
        received = usage["output_tokens"] if usage else None
        record = UsageRecord(
            request_id=run.request_id,
            created_at=datetime.now(UTC),
            requested_model=run.requested,
            served_model=run.target.id if reply else None,
            provider=run.target.provider,
            status="success" if reply else "failed",
            attempts=run.attempts,
            used_fallback=run.used_fallback,
            usage_status="reported" if usage else "unavailable",
            input_tokens=sent,
            output_tokens=received,
            cost_usd=cost_usd(run.target, sent, received),
            latency_ms=round((self._clock() - started) * 1000),
            error_code=error_code,
        )
        self.usage_log.add(record)
        return record
