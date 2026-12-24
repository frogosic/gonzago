"""HTTP transport that ends one model call at the run's deadline.

An HTTP client's own timeout restarts with every read, so a server that keeps
sending small pieces could hold a call open past the run's time limit.
"""

import ssl
from collections.abc import Callable, Iterable
from typing import Any

import httpcore2
import httpx2

_WRITE_BYTES = 16_384


class NotSent(httpcore2.ConnectTimeout):
    """The deadline passed before any of the request was sent."""


class Deadline:
    """One call's view of the run's timer. Every check reads the time left now.

    The timer counts whole milliseconds, so a call can end up to 1 ms early. Some
    provider SDKs refuse a timeout below 1 ms.
    """

    def __init__(self, remaining_ms: Callable[[], int]) -> None:
        self._remaining_ms = remaining_ms
        self._sending = False
        self.reply_status: int | None = None  # set once a response has started to arrive

    def left(
        self,
        timeout: float | None = None,
        expired: type[httpcore2.TimeoutException] = httpcore2.ReadTimeout,
    ) -> float:
        """Seconds left, or the usual timeout if that is shorter."""
        left = self._remaining_ms() / 1000
        if left <= 0:
            raise (expired if self._sending else NotSent)("the run reached its deadline")
        return left if timeout is None else min(timeout, left)

    def before_write(self, timeout: float | None) -> float:
        left = self.left(timeout, httpcore2.WriteTimeout)
        self._sending = True
        return left


class _Stream(httpcore2.NetworkStream):
    def __init__(self, inner: httpcore2.NetworkStream, deadline: Deadline) -> None:
        self._inner = inner
        self._deadline = deadline

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, self._deadline.left(timeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        for start in range(0, len(buffer), _WRITE_BYTES):
            left = self._deadline.before_write(timeout)
            self._inner.write(buffer[start : start + _WRITE_BYTES], left)

    def close(self) -> None:
        self._inner.close()

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore2.NetworkStream:
        left = self._deadline.left(timeout)
        return _Stream(
            self._inner.start_tls(ssl_context, server_hostname, left),
            self._deadline,
        )

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _Backend(httpcore2.SyncBackend):
    def __init__(self, deadline: Deadline) -> None:
        self._deadline = deadline

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore2.SOCKET_OPTION] | None = None,
    ) -> httpcore2.NetworkStream:
        left = self._deadline.left(timeout)
        stream = super().connect_tcp(host, port, left, local_address, socket_options)
        return _Stream(stream, self._deadline)


class DeadlineTransport(httpx2.HTTPTransport):
    """Direct connections only, without a proxy."""

    def __init__(self, deadline: Deadline) -> None:
        # The parent only builds a pool, and offers no way to choose its network backend.
        self._pool = httpcore2.ConnectionPool(
            ssl_context=httpx2.create_ssl_context(trust_env=False),
            network_backend=_Backend(deadline),
        )


class _Answering(httpx2.BaseTransport):
    def __init__(self, inner: httpx2.BaseTransport, deadline: Deadline) -> None:
        self._inner = inner
        self._deadline = deadline

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        response = self._inner.handle_request(request)
        self._deadline.reply_status = response.status_code
        return response

    def close(self) -> None:
        self._inner.close()


def call_transport(
    deadline: Deadline, mock: httpx2.MockTransport | None = None
) -> httpx2.BaseTransport:
    """The transport for one call, or a test's mock. Both note the status of a response."""
    return _Answering(mock or DeadlineTransport(deadline), deadline)
