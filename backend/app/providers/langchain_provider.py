"""LangChain providers by name: openai (installed by default), anthropic, google_genai, groq.

The other packages are optional extras.
"""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.core.exceptions import AppError
from app.providers.base import KEY_VARIABLES, Provider, api_key, installed, require_key
from app.services.pricing import Target

EXTRAS = {"anthropic": "anthropic", "google_genai": "google", "groq": "groq"}

# The gateway does the retrying, so each library's own retries are switched off and one
# attempt is one request. For google_genai the value that means "no retry" is 1: it counts
# attempts, and the LangChain package documents 0 as "use the default".
NO_LIBRARY_RETRIES = {"google_genai": 1}


class LangChainProvider(Provider):
    def build(self, settings: Settings, target: Target) -> BaseChatModel:
        key = api_key(settings, self.choice)
        require_key(key, self.choice)
        options: dict[str, object] = {"max_retries": NO_LIBRARY_RETRIES.get(self.choice, 0)}
        if key:
            options["api_key"] = key
        if target.base_url:
            options["base_url"] = target.base_url
        try:
            return init_chat_model(target.model, model_provider=self.choice, **options)
        except ImportError as error:
            extra = EXTRAS.get(self.choice)
            hint = (
                f"Run: uv sync --extra {extra}"
                if extra
                else f"Install the LangChain package for {self.choice}."
            )
            raise AppError(
                "PROVIDER_PACKAGE_MISSING",
                f"The package for {self.choice} is not installed. {hint}",
                status_code=400,
            ) from error
        except ValueError as error:
            raise AppError(
                "PROVIDER_UNKNOWN",
                f"{target.provider!r} (model id {target.id!r}) is not a provider that can be used.",
                status_code=400,
            ) from error

    def is_available(self, settings: Settings, target: Target) -> bool:
        if self.choice not in KEY_VARIABLES:
            return False
        return bool(api_key(settings, self.choice)) and installed(f"langchain_{self.choice}")
