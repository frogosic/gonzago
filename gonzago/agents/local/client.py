"""Private SDK transport for one budgeted local chat-completions attempt."""

import ipaddress
import os
from collections.abc import Generator
from contextlib import contextmanager
from math import isfinite

import httpx2
from openai import OpenAI

from gonzago.agents.transport import DeadlineTransport

_BLOCKED_ENV = (
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)
_ALLOWED_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
)


def _address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _local_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    address = _address(host)
    if address is None:
        return False
    return any(
        address.version == network.version and address in network for network in _ALLOWED_NETWORKS
    )


def local_endpoint_host(base_url: str) -> str:
    """Return the validated local or private host. Public hosts are refused."""
    host = local_base_url(base_url).host
    if not host:
        raise ValueError("local model base URL must be localhost or a private address")
    return host


def local_base_url(base_url: str) -> httpx2.URL:
    """Return the OpenAI-compatible /v1 base. Public hosts are refused."""
    if not base_url or not base_url.isascii() or any(char.isspace() for char in base_url):
        raise ValueError("a local model base URL is required")
    try:
        parsed = httpx2.URL(base_url)
    except httpx2.InvalidURL, ValueError:
        raise ValueError("invalid local model base URL") from None
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("local model base URL must use http or https")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("local model base URL must not include credentials, a query or a fragment")
    host = parsed.host
    if not host or not _local_host(host):
        raise ValueError("local model base URL must be localhost or a private address")
    path = parsed.path.rstrip("/")
    if path not in {"", "/v1"}:
        raise ValueError("local model base URL path must be empty or /v1")
    port = parsed.port
    if ":" in host:
        netloc = f"[{host}]" if port is None else f"[{host}]:{port}"
    else:
        netloc = host if port is None else f"{host}:{port}"
    return httpx2.URL(f"{parsed.scheme}://{netloc}/v1")


def validate_local_url(base_url: str) -> None:
    local_base_url(base_url)
    for name in _BLOCKED_ENV:
        if os.environ.get(name):
            raise ValueError(f"{name} is not allowed by the gateway")


def validate_client_config(base_url: str, api_key: str) -> None:
    validate_local_url(base_url)
    if not api_key or not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise ValueError("an explicit local API key is required")


@contextmanager
def chat_client(
    *,
    base_url: str,
    timeout: float,
    api_key: str,
    transport: httpx2.MockTransport | None = None,
) -> Generator[OpenAI]:
    """Use a local base URL and the gateway's remaining timeout, without SDK retries."""
    validate_client_config(base_url, api_key)
    if isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("expected a finite positive timeout")

    origin = local_base_url(base_url)
    completions = httpx2.URL(f"{str(origin).rstrip('/')}/chat/completions")
    attempted = False

    def guard(request: httpx2.Request) -> None:
        nonlocal attempted
        if request.method != "POST" or request.url != completions:
            raise ValueError("only the local chat completions endpoint is allowed")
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
        yield OpenAI(
            api_key=api_key,
            base_url=str(origin),
            webhook_secret="",
            http_client=http,
            max_retries=0,
            timeout=timeout,
        )
