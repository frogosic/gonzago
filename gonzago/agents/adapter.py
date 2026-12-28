"""Provider adapters for budgeted model calls."""

from pathlib import Path
from typing import Protocol

import httpx2
from dotenv import dotenv_values
from pydantic import JsonValue

from gonzago.agents.anthropic.client import validate_client_config as validate_anthropic_key
from gonzago.agents.anthropic.worker import anthropic_request_bound, run_anthropic_worker
from gonzago.agents.catalogue import ModelPrice
from gonzago.agents.gateway import RunGateway
from gonzago.agents.gemini.client import validate_client_config as validate_gemini_key
from gonzago.agents.gemini.worker import gemini_request_bound, run_gemini_worker
from gonzago.agents.local.client import local_base_url, validate_local_url
from gonzago.agents.local.client import validate_client_config as validate_local_config
from gonzago.agents.local.worker import local_request_bound, run_local_worker
from gonzago.agents.mistral.client import validate_client_config as validate_mistral_key
from gonzago.agents.mistral.worker import mistral_request_bound, run_mistral_worker
from gonzago.agents.openai.client import validate_client_config as validate_openai_key
from gonzago.agents.openai.worker import openai_request_bound, run_openai_worker
from gonzago.agents.pricing import CallBounds, card_bounds
from gonzago.agents.worker import WorkerContext, WorkerRun
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Task


class ModelAdapter(Protocol):
    """One provider backend: reservation bounds, credentials, and a budgeted worker run."""

    provider: str
    # Whether its worker recognises the provider's own code for a request that is too long.
    recognises_too_long: bool

    def request_settings(self) -> dict[str, JsonValue]:
        """The fixed settings sent with every request, besides its content and output limit."""
        ...

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds: ...

    def request_bound(self, context: WorkerContext) -> int: ...

    def load_key(self) -> str: ...

    def load_base_url(self) -> str | None: ...

    def run_worker(
        self,
        task: Task,
        gateway: RunGateway,
        tools: ToolLayer,
        *,
        api_key: str,
        max_output_tokens: int,
        disclose_budget: bool = False,
        transport: httpx2.MockTransport | None = None,
        base_url: str | None = None,
    ) -> WorkerRun: ...


class AnthropicAdapter:
    """Direct Anthropic Messages backend. Any complete Anthropic card is accepted."""

    provider: str = "anthropic"
    recognises_too_long: bool = False

    def request_settings(self) -> dict[str, JsonValue]:
        return {"service_tier": "standard_only"}

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
        return card_bounds(self.provider, model, max_output_tokens=max_output_tokens)

    def request_bound(self, context: WorkerContext) -> int:
        return anthropic_request_bound(context)

    def load_key(self) -> str:
        key = dotenv_values(Path(".env"), interpolate=False).get("ANTHROPIC_API_KEY") or ""
        validate_anthropic_key(key)
        return key

    def load_base_url(self) -> str | None:
        return None

    def run_worker(
        self,
        task: Task,
        gateway: RunGateway,
        tools: ToolLayer,
        *,
        api_key: str,
        max_output_tokens: int,
        disclose_budget: bool = False,
        transport: httpx2.MockTransport | None = None,
        base_url: str | None = None,
    ) -> WorkerRun:
        if base_url is not None:
            raise ValueError("this provider does not use a base URL")
        return run_anthropic_worker(
            task,
            gateway,
            tools,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            disclose_budget=disclose_budget,
            transport=transport,
        )


class OpenAIAdapter:
    """Direct OpenAI Responses backend. Any complete OpenAI card is accepted."""

    provider: str = "openai"
    recognises_too_long: bool = True

    def request_settings(self) -> dict[str, JsonValue]:
        return {
            "store": False,
            "service_tier": "default",
            "prompt_cache_options": {"mode": "explicit"},
        }

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
        return card_bounds(self.provider, model, max_output_tokens=max_output_tokens)

    def request_bound(self, context: WorkerContext) -> int:
        return openai_request_bound(context)

    def load_key(self) -> str:
        key = dotenv_values(Path(".env"), interpolate=False).get("OPENAI_API_KEY") or ""
        validate_openai_key(key)
        return key

    def load_base_url(self) -> str | None:
        return None

    def run_worker(
        self,
        task: Task,
        gateway: RunGateway,
        tools: ToolLayer,
        *,
        api_key: str,
        max_output_tokens: int,
        disclose_budget: bool = False,
        transport: httpx2.MockTransport | None = None,
        base_url: str | None = None,
    ) -> WorkerRun:
        if base_url is not None:
            raise ValueError("this provider does not use a base URL")
        return run_openai_worker(
            task,
            gateway,
            tools,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            disclose_budget=disclose_budget,
            transport=transport,
        )


class MistralAdapter:
    """Direct Mistral chat-completions backend. Any complete Mistral card is accepted."""

    provider: str = "mistral"
    recognises_too_long: bool = True

    def request_settings(self) -> dict[str, JsonValue]:
        return {"stream": False, "service_tier": "standard_only"}

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
        return card_bounds(self.provider, model, max_output_tokens=max_output_tokens)

    def request_bound(self, context: WorkerContext) -> int:
        return mistral_request_bound(context)

    def load_key(self) -> str:
        key = dotenv_values(Path(".env"), interpolate=False).get("MISTRAL_API_KEY") or ""
        validate_mistral_key(key)
        return key

    def load_base_url(self) -> str | None:
        return None

    def run_worker(
        self,
        task: Task,
        gateway: RunGateway,
        tools: ToolLayer,
        *,
        api_key: str,
        max_output_tokens: int,
        disclose_budget: bool = False,
        transport: httpx2.MockTransport | None = None,
        base_url: str | None = None,
    ) -> WorkerRun:
        if base_url is not None:
            raise ValueError("this provider does not use a base URL")
        return run_mistral_worker(
            task,
            gateway,
            tools,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            disclose_budget=disclose_budget,
            transport=transport,
        )


class GeminiAdapter:
    """Direct Gemini Interactions backend. Any complete Gemini card is accepted."""

    provider: str = "gemini"
    recognises_too_long: bool = False

    def request_settings(self) -> dict[str, JsonValue]:
        return {
            "store": False,
            "stream": False,
            "service_tier": "standard",
            "cache_control": {"mode": "off"},
        }

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
        return card_bounds(self.provider, model, max_output_tokens=max_output_tokens)

    def request_bound(self, context: WorkerContext) -> int:
        return gemini_request_bound(context)

    def load_key(self) -> str:
        key = dotenv_values(Path(".env"), interpolate=False).get("GEMINI_API_KEY") or ""
        validate_gemini_key(key)
        return key

    def load_base_url(self) -> str | None:
        return None

    def run_worker(
        self,
        task: Task,
        gateway: RunGateway,
        tools: ToolLayer,
        *,
        api_key: str,
        max_output_tokens: int,
        disclose_budget: bool = False,
        transport: httpx2.MockTransport | None = None,
        base_url: str | None = None,
    ) -> WorkerRun:
        if base_url is not None:
            raise ValueError("this provider does not use a base URL")
        return run_gemini_worker(
            task,
            gateway,
            tools,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            disclose_budget=disclose_budget,
            transport=transport,
        )


class LocalAdapter:
    """Local OpenAI-compatible backend. Any complete self-hosted local card is accepted."""

    provider: str = "local"
    recognises_too_long: bool = True

    def request_settings(self) -> dict[str, JsonValue]:
        return {"stream": False}

    def bounds(self, model: ModelPrice, *, max_output_tokens: int) -> CallBounds:
        return card_bounds(self.provider, model, max_output_tokens=max_output_tokens)

    def request_bound(self, context: WorkerContext) -> int:
        return local_request_bound(context)

    def load_key(self) -> str:
        values = dotenv_values(Path(".env"), interpolate=False)
        url = values.get("GONZAGO_LOCAL_BASE_URL") or ""
        key = values.get("GONZAGO_LOCAL_API_KEY") or ""
        validate_local_config(url, key)
        return key

    def load_base_url(self) -> str | None:
        url = dotenv_values(Path(".env"), interpolate=False).get("GONZAGO_LOCAL_BASE_URL") or ""
        validate_local_url(url)
        return str(local_base_url(url))

    def run_worker(
        self,
        task: Task,
        gateway: RunGateway,
        tools: ToolLayer,
        *,
        api_key: str,
        max_output_tokens: int,
        disclose_budget: bool = False,
        transport: httpx2.MockTransport | None = None,
        base_url: str | None = None,
    ) -> WorkerRun:
        if not base_url:
            raise ValueError("a local model base URL is required")
        return run_local_worker(
            task,
            gateway,
            tools,
            base_url=base_url,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            disclose_budget=disclose_budget,
            transport=transport,
        )


_ADAPTERS: dict[str, ModelAdapter] = {
    "anthropic": AnthropicAdapter(),
    "openai": OpenAIAdapter(),
    "mistral": MistralAdapter(),
    "gemini": GeminiAdapter(),
    "local": LocalAdapter(),
}


def adapter_for(provider: str) -> ModelAdapter:
    """Return the adapter for a known provider. Unknown names are refused.

    Preview, execution and replay all use this lookup. Production accepts only
    the registered providers.
    """
    adapter = _ADAPTERS.get(provider)
    if adapter is None:
        raise ValueError(f"unknown provider {provider}")
    return adapter
