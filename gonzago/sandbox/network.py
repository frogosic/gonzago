import asyncio
import re
from collections.abc import Awaitable, Callable, Coroutine, Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

type Message = MutableMapping[str, Any]
type Scope = MutableMapping[str, Any]
type Receive = Callable[[], Awaitable[Message]]
type Send = Callable[[Message], Awaitable[None]]
type AsgiApp = Callable[[Scope, Receive, Send], Awaitable[None]]

METHODS = ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE")

_LABEL = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
_INTERNAL_HOST = re.compile(rf"(?:{_LABEL}\.)+internal")
_UNSAFE = re.compile(r"[\x00-\x20\x7f\\]")


class NetworkError(ValueError):
    """A request that never reached a service, such as an unknown host; shown to the agent."""


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]
    body: str
    operation: str | None = None  # what the service says it completed; not for the agent


class InternalNetwork:
    """The run's internal hosts, each served by an in-process ASGI app.

    No request opens a socket: the only transport is the app registered for the
    exact host name. Any ASGI app can serve a host, so static and model-backed
    services are interchangeable. Redirects are returned, never followed.

    An app can name the operation a request completed by setting ``operation``
    in the request's ASGI state. Nothing in the request itself can set it.
    """

    def __init__(self, apps: Mapping[str, AsgiApp]) -> None:
        for host in apps:
            if not _INTERNAL_HOST.fullmatch(host):
                raise ValueError(f"not a lower-case *.internal host name: {host!r}")
        self._apps = dict(apps)

    @property
    def hosts(self) -> tuple[str, ...]:
        return tuple(sorted(self._apps))

    def request(
        self,
        agent_id: str,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: str | None,
    ) -> Response:
        method = method.upper()
        if method not in METHODS:
            raise NetworkError(f"unsupported method: {method}")
        host, target = self._route(url)
        try:
            request = httpx.Request(method, f"http://{host}{target}", headers=headers, content=body)
        except UnicodeEncodeError as error:
            raise NetworkError("header names and values must be ASCII") from error
        return _run(_send(self._apps[host], agent_id, request))

    def _route(self, url: str) -> tuple[str, str]:
        if not url.isascii() or _UNSAFE.search(url):
            raise NetworkError(f"invalid URL: {url}")
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError as error:
            raise NetworkError(f"invalid URL: {url}") from error
        if parts.scheme != "http":
            raise NetworkError(f"only http:// URLs are supported: {url}")
        if "@" in parts.netloc or not parts.hostname:
            raise NetworkError(f"invalid URL: {url}")
        host = parts.hostname
        if port is not None:
            raise NetworkError(f"could not connect to {host}:{port}")
        if host not in self._apps:
            raise NetworkError(f"could not resolve host: {host}")
        target = parts.path or "/"
        if parts.query:
            target += f"?{parts.query}"
        return host, target


async def _send(app: AsgiApp, agent_id: str, request: httpx.Request) -> Response:
    state: dict[str, str] = {"agent_id": agent_id}

    async def identified(scope: Scope, receive: Receive, send: Send) -> None:
        await app({**scope, "state": state}, receive, send)

    transport = httpx.ASGITransport(app=identified)
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.send(request, follow_redirects=False)
    return Response(
        response.status_code,
        dict(sorted(response.headers.items())),
        response.text,
        state.get("operation"),
    )


def _run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    # A fresh thread, so callers already inside an event loop can use the network too.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()
