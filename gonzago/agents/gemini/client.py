"""Private SDK transport for one budgeted Gemini Interactions attempt."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from math import isfinite

import httpx2
from google import genai
from google.genai import types
from google.genai.client import Client, DebugConfig

from gonzago.agents.transport import DeadlineTransport

_ORIGIN = "https://generativelanguage.googleapis.com"
_INTERACTIONS = httpx2.URL(f"{_ORIGIN}/v1/interactions")
_BLOCKED_ENV = (
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_VERTEX_BASE_URL",
    "GOOGLE_GENAI_API_VERSION",
    "GOOGLE_GENAI_HTTP_CLIENT",
    "GOOGLE_GENAI_CLIENT_MODE",
    "GOOGLE_GENAI_REPLAYS_DIRECTORY",
    "GOOGLE_GENAI_REPLAY_ID",
)


def validate_client_config(api_key: str) -> None:
    if not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ValueError("an explicit Gemini API key is required")
    for name in _BLOCKED_ENV:
        if os.environ.get(name):
            raise ValueError(f"{name} is not allowed by the gateway")


@contextmanager
def interactions_client(
    *, api_key: str, timeout: float, transport: httpx2.MockTransport | None = None
) -> Generator[Client]:
    """Use an explicit key and the gateway's remaining timeout, without SDK retries."""
    validate_client_config(api_key)
    if isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("expected a finite positive timeout")
    timeout_ms = round(timeout * 1000)
    if timeout_ms < 1:
        raise ValueError("expected a finite positive timeout")

    attempted = False

    def guard(request: httpx2.Request) -> None:
        nonlocal attempted
        if request.method != "POST" or request.url != _INTERACTIONS:
            raise ValueError("only the Gemini Interactions endpoint is allowed")
        if attempted:
            raise RuntimeError("only one request is allowed per reservation")
        attempted = True

    with httpx2.Client(
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
        event_hooks={"request": [guard]},
        transport=DeadlineTransport(timeout) if transport is None else transport,
    ) as http:
        client = genai.Client(
            api_key=api_key,
            enterprise=False,
            debug_config=DebugConfig(client_mode=None, replays_directory=None, replay_id=None),
            http_options=types.HttpOptions(
                base_url=_ORIGIN,
                api_version="v1",
                httpx_client=http,
                retry_options=types.HttpRetryOptions(attempts=1),
                timeout=timeout_ms,
            ),
        )
        try:
            yield client
        finally:
            client.close()
