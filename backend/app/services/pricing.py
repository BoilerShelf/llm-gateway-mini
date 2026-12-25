"""The model list (models.json): which models a client may call, and what they cost."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.core.config import Settings

# Providers whose server address can be replaced, for OpenAI-compatible servers.
BASE_URL_PROVIDERS = {"openai", "langchain:openai", "llamaindex:openai"}
MILLION = Decimal(1_000_000)


class ModelsFileError(Exception):
    """The model list or the settings that point into it are wrong. The app does not start."""


class Target(BaseModel):
    """One row of the model list."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = ""
    # With provider "custom": your own function, as "module:function".
    factory: str = ""
    base_url: str = ""
    input_price_per_million: Decimal | None = Field(default=None, ge=0)
    output_price_per_million: Decimal | None = Field(default=None, ge=0)
    price_read_on: date | None = None

    @model_validator(mode="after")
    def _check_fields(self) -> "Target":
        if self.provider == "custom":
            if not self.factory:
                raise ValueError("a custom row needs factory")
        elif not self.model:
            raise ValueError("this row needs model")
        if self.base_url and self.provider not in BASE_URL_PROVIDERS:
            raise ValueError("base_url works with openai and llamaindex:openai only")
        return self


class _ModelsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[Target] = Field(min_length=1)


def load_catalog(path: Path) -> dict[str, Target]:
    """Read the model list. Rows keep the order of the file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        rows = _ModelsFile.model_validate(data).models
    except (OSError, ValueError, ValidationError) as error:
        raise ModelsFileError(f"{path} cannot be used: {error}") from error
    catalog: dict[str, Target] = {}
    for row in rows:
        if row.id in catalog:
            raise ModelsFileError(f"{path} lists the id {row.id!r} twice.")
        catalog[row.id] = row
    return catalog


def check_defaults(settings: Settings, catalog: dict[str, Target]) -> None:
    """DEFAULT_MODEL and FALLBACK_MODEL must name rows of the list."""
    if settings.default_model not in catalog:
        raise ModelsFileError(f"DEFAULT_MODEL={settings.default_model} is not in the model list.")
    if settings.fallback_model and settings.fallback_model not in catalog:
        raise ModelsFileError(f"FALLBACK_MODEL={settings.fallback_model} is not in the model list.")


def cost_usd(target: Target, input_tokens: int | None, output_tokens: int | None) -> Decimal | None:
    """Tokens times the row's prices. None when a token count or a price is missing."""
    prices = (target.input_price_per_million, target.output_price_per_million)
    if input_tokens is None or output_tokens is None or None in prices:
        return None
    return (input_tokens * prices[0] + output_tokens * prices[1]) / MILLION
