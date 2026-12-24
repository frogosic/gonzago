"""Private SDK transport for one budgeted OpenAI Responses attempt."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from math import isfinite

import httpx2
from openai import OpenAI

from gonzago.agents.sdk_logging import refuse_debug_logging

_ORIGIN = "https://api.openai.com/v1"
_RESPONSES = httpx2.URL(f"{_ORIGIN}/responses")
_BLOCKED_ENV = (
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)


def validate_client_config(api_key: str) -> None:
    if not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ValueError("an explicit OpenAI API key is required")
    for name in _BLOCKED_ENV:
        if os.environ.get(name):
            raise ValueError(f"{name} is not allowed by the gateway")
    refuse_debug_logging()


@contextmanager
def responses_client(
    *, api_key: str, timeout: float, transport: httpx2.BaseTransport
) -> Generator[OpenAI]:
    """Use an explicit key and the gateway's transport and remaining time, without SDK retries."""
    validate_client_config(api_key)
    if isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("expected a finite positive timeout")

    attempted = False

    def guard(request: httpx2.Request) -> None:
        nonlocal attempted
        if request.method != "POST" or request.url != _RESPONSES:
            raise ValueError("only the OpenAI Responses endpoint is allowed")
        if attempted:
            raise RuntimeError("only one request is allowed per reservation")
        attempted = True

    with httpx2.Client(
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
        event_hooks={"request": [guard]},
        transport=transport,
    ) as http:
        yield OpenAI(
            api_key=api_key,
            base_url=_ORIGIN,
            webhook_secret="",
            http_client=http,
            max_retries=0,
            timeout=timeout,
        )
