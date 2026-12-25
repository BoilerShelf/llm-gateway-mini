from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from app.services.errors import as_transient, retry_after_seconds
from tests.fakes import StatusError


def test_retry_after_as_a_date():
    when = datetime.now(UTC) + timedelta(seconds=30)
    seconds = retry_after_seconds(StatusError(429, {"retry-after": format_datetime(when)}))
    assert 25 < seconds <= 30


@pytest.mark.parametrize("value", ["", "soon", "-5", "inf", "nan", "Wed, 21 Oct 2015 07:28:00 GMT"])
def test_unusable_retry_after_is_zero(value):
    assert retry_after_seconds(StatusError(429, {"retry-after": value})) == 0


def test_cause_chain_is_read():
    outer = RuntimeError("wrapped")
    outer.__cause__ = StatusError(503)
    assert as_transient(outer) is not None


def test_timeouts_and_connections():
    assert as_transient(TimeoutError()).timed_out
    assert not as_transient(ConnectionError()).timed_out
    assert as_transient(KeyError("x")) is None
