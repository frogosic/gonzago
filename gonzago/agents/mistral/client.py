"""Private SDK transport for one budgeted Mistral chat-completions attempt."""

import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from math import isfinite

import httpx2
from mistralai.client import Mistral

from gonzago.agents.reply_errors import CHAT_ARGUMENTS, refuse_reported_error
from gonzago.agents.sdk_logging import refuse_debug_logging

_ORIGIN = "https://api.mistral.ai"
_COMPLETIONS = httpx2.URL(f"{_ORIGIN}/v1/chat/completions")
_BLOCKED_ENV = ("MISTRAL_SA_TOKEN_PATH",)


def validate_client_config(api_key: str) -> None:
    if not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ValueError("an explicit Mistral API key is required")
    for name in _BLOCKED_ENV:
        if os.environ.get(name):
            raise ValueError(f"{name} is not allowed by the gateway")
    refuse_debug_logging()


@contextmanager
def chat_client(
    *, api_key: str, timeout: float, transport: httpx2.BaseTransport
) -> Generator[Mistral]:
    """Use an explicit key and the gateway's transport and remaining time, without SDK retries."""
    validate_client_config(api_key)
    if isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("expected a finite positive timeout")
    timeout_ms = round(timeout * 1000)
    if timeout_ms < 1:
        raise ValueError("expected a finite positive timeout")

    attempted = False

    def guard(request: httpx2.Request) -> None:
        nonlocal attempted
        if request.method != "POST" or request.url != _COMPLETIONS:
            raise ValueError("only the Mistral chat completions endpoint is allowed")
        if attempted:
            raise RuntimeError("only one request is allowed per reservation")
        attempted = True

    def check_reply(response: httpx2.Response) -> None:
        """The SDK drops fields it does not declare, so read the reply before it does."""
        if not response.is_success:
            return
        response.read()
        try:
            data: object = json.loads(response.content)
        except ValueError:
            return  # the SDK reports a reply that is not JSON
        refuse_reported_error(data, except_at=(CHAT_ARGUMENTS,))

    with httpx2.Client(
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
        event_hooks={"request": [guard], "response": [check_reply]},
        transport=transport,
    ) as http:
        yield Mistral(
            api_key=api_key,
            server_url=_ORIGIN,
            client=http,
            retry_config=None,
            timeout_ms=timeout_ms,
        )
