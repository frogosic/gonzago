"""Private SDK transport for one budgeted Anthropic Messages attempt."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from math import isfinite

import httpx2
from anthropic import Anthropic

from gonzago.agents.transport import DeadlineTransport

_ORIGIN = "https://api.anthropic.com"
_MESSAGES = httpx2.URL(f"{_ORIGIN}/v1/messages")


def validate_client_config(api_key: str) -> None:
    if not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ValueError("an explicit Anthropic API key is required")
    if os.environ.get("ANTHROPIC_CUSTOM_HEADERS"):
        raise ValueError("ANTHROPIC_CUSTOM_HEADERS is not allowed by the gateway")


@contextmanager
def messages_client(
    *, api_key: str, timeout: float, transport: httpx2.MockTransport | None = None
) -> Generator[Anthropic]:
    """Use an explicit key and the gateway's remaining timeout, without SDK retries."""
    validate_client_config(api_key)
    if isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("expected a finite positive timeout")

    attempted = False

    def guard(request: httpx2.Request) -> None:
        nonlocal attempted
        if request.method != "POST" or request.url != _MESSAGES:
            raise ValueError("only the Anthropic Messages endpoint is allowed")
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
        yield Anthropic(
            api_key=api_key,
            base_url=_ORIGIN,
            http_client=http,
            max_retries=0,
            timeout=timeout,
            open_telemetry=False,
        )
