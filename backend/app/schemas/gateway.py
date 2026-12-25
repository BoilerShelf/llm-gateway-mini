"""Request and response bodies of the three routes."""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator

# Money and prices travel as plain decimal strings, never as floats or "1E-7".
Money = Annotated[Decimal, PlainSerializer(lambda value: format(value, "f"), return_type=str)]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("content")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # An id from the model list. Left out: DEFAULT_MODEL.
    model: str | None = Field(default=None, min_length=1, max_length=100)
    messages: list[Message] = Field(min_length=1, max_length=20)


class Usage(BaseModel):
    status: Literal["reported", "unavailable"]
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: Money | None


class ChatResponse(BaseModel):
    request_id: str
    content: str
    model: str
    served_model: str
    provider: str
    attempts: int
    used_fallback: bool
    usage: Usage


class ModelInfo(BaseModel):
    id: str
    provider: str
    model: str
    input_price_per_million: Money | None
    output_price_per_million: Money | None
    price_read_on: str | None
    available: bool
    is_default: bool
    is_fallback: bool


class ModelList(BaseModel):
    models: list[ModelInfo]


class UsageItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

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
    cost_usd: Money | None
    latency_ms: int
    error_code: str | None


class UsageTotals(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    requests: int
    failed_requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: Money
    requests_without_cost: int


class UsagePage(BaseModel):
    items: list[UsageItem]
    page: int
    page_size: int
    total: int
    totals: UsageTotals
    note: str
