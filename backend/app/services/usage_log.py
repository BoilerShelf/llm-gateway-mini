"""The usage log, kept in memory: the last N records and totals since the start.

It belongs to one process and is empty again after a restart. Records hold no prompt and
no reply text.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal


@dataclass(frozen=True)
class UsageRecord:
    request_id: str
    created_at: datetime
    requested_model: str
    served_model: str | None
    provider: str
    status: Literal["success", "failed"]
    attempts: int
    used_fallback: bool
    usage_status: Literal["reported", "unavailable"]
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: Decimal | None  # computed when the record is made; later price changes leave it
    latency_ms: int
    error_code: str | None


@dataclass
class Totals:
    requests: int = 0
    failed_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Decimal = Decimal(0)
    # Successful requests that cost_usd does not include: no reported usage or no price.
    requests_without_cost: int = 0


class UsageLog:
    def __init__(self, size: int) -> None:
        self._records: deque[UsageRecord] = deque(maxlen=size)
        self.totals = Totals()

    def add(self, record: UsageRecord) -> None:
        self._records.append(record)
        totals = self.totals
        totals.requests += 1
        totals.input_tokens += record.input_tokens or 0
        totals.output_tokens += record.output_tokens or 0
        if record.status == "failed":
            totals.failed_requests += 1
        elif record.cost_usd is None:
            totals.requests_without_cost += 1
        else:
            totals.cost_usd += record.cost_usd

    def __len__(self) -> int:
        return len(self._records)

    def page(self, page: int, page_size: int) -> list[UsageRecord]:
        """Newest first."""
        newest = list(reversed(self._records))
        start = (page - 1) * page_size
        return newest[start : start + page_size]
