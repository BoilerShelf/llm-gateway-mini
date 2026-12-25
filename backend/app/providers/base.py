"""What every provider is: a way to build a LangChain chat model for one row of the model list.

The gateway only knows LangChain's chat model interface. A provider's job is to hand it
one, whatever library the model really comes from.
"""

from abc import ABC, abstractmethod
from importlib.util import find_spec

from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.core.exceptions import AppError
from app.services.pricing import Target

# Provider name -> the setting and variable that hold its key.
KEY_VARIABLES = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
}


class Provider(ABC):
    """One way of getting a model. `choice` is the part of the provider name after the colon."""

    def __init__(self, choice: str) -> None:
        self.choice = choice

    @abstractmethod
    def build(self, settings: Settings, target: Target) -> BaseChatModel:
        """Return a chat model. Raise AppError (400) for a setup problem the user can fix."""

    @abstractmethod
    def is_available(self, settings: Settings, target: Target) -> bool:
        """Whether the key and the package are there. Makes no call."""


def api_key(settings: Settings, choice: str) -> str:
    """The key of this provider and no other. Empty if it is not set or the provider is unknown."""
    variable = KEY_VARIABLES.get(choice)
    return getattr(settings, variable.lower()).get_secret_value() if variable else ""


def require_key(key: str, choice: str) -> None:
    """Raise PROVIDER_KEY_MISSING, naming the variable, when a known provider has no key."""
    variable = KEY_VARIABLES.get(choice)
    if variable and not key:
        raise AppError(
            "PROVIDER_KEY_MISSING",
            f"No API key for {choice}. Set {variable} in backend/.env.",
            status_code=400,
        )


def installed(module: str) -> bool:
    try:
        return find_spec(module) is not None
    except ModuleNotFoundError:  # the parent package is missing
        return False
