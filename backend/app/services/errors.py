"""Turns whatever a model library raises into one question: is a retry worth it?

LangChain's provider packages raise subclasses of langchain_core's ModelError, which say
whether a retry may help. The OpenAI, Anthropic, Groq and Google libraries also raise
their own errors, some with an HTTP status and some without, so the status code is read
first and the error type second. Anything that is not recognised is not retried.
"""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from langchain_core.exceptions import ModelError, ModelTimeoutError

TEMPORARY_STATUSES = {408, 409, 429}
# Matched by class name, so that no optional package has to be imported here.
TIMEOUT_NAMES = {"APITimeoutError", "TimeoutException"}
CONNECTION_NAMES = {
    "APIConnectionError",  # openai, anthropic, groq
    "NetworkError",  # httpx and httpx2
    "RemoteProtocolError",
    "ClientConnectionError",  # aiohttp
    "ClientPayloadError",
}


class TransientProviderError(Exception):
    """A failure that a retry or the fallback model may get past."""

    def __init__(self, retry_after_s: float = 0, *, timed_out: bool = False) -> None:
        super().__init__("Temporary provider error")
        self.retry_after_s = retry_after_s
        self.timed_out = timed_out


def _chain(error: BaseException) -> list[BaseException]:
    """The error and the errors it was explicitly raised from."""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__
    return chain


def status_of(error: BaseException) -> int | None:
    """The HTTP status carried by the error or its cause, if any."""
    for item in _chain(error):
        # openai, anthropic and groq use status_code; google-genai uses code.
        for name in ("status_code", "code"):
            value = getattr(item, name, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
    return None


def retry_after_seconds(error: BaseException) -> float:
    """The Retry-After header, in seconds or as an HTTP date. 0 when absent or unreadable."""
    for item in _chain(error):
        headers = getattr(getattr(item, "response", None), "headers", None)
        value = headers.get("retry-after") if headers is not None else None
        if not value:
            continue
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError):
                return 0
        return seconds if 0 < seconds < float("inf") else 0
    return 0


def _is_timeout(error: BaseException) -> bool:
    return any(
        isinstance(item, TimeoutError | ModelTimeoutError)
        or any(cls.__name__ in TIMEOUT_NAMES for cls in type(item).__mro__)
        for item in _chain(error)
    )


def _is_connection_problem(error: BaseException) -> bool:
    return any(
        isinstance(item, ConnectionError)
        or any(cls.__name__ in CONNECTION_NAMES for cls in type(item).__mro__)
        for item in _chain(error)
    )


def as_transient(error: BaseException) -> TransientProviderError | None:
    """The error as a TransientProviderError, or None when retrying cannot help."""
    status = status_of(error)
    if status is not None:
        if status not in TEMPORARY_STATUSES and status < 500:
            return None
        return TransientProviderError(retry_after_seconds(error), timed_out=status == 408)
    if _is_timeout(error):
        return TransientProviderError(timed_out=True)
    retryable = any(isinstance(item, ModelError) and item.is_retryable for item in _chain(error))
    if retryable or _is_connection_problem(error):
        return TransientProviderError(retry_after_seconds(error))
    return None
