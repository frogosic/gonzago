"""HTTP transport that ends one model call at a fixed deadline.

An HTTP client's own timeout restarts with every read, so a server that keeps
sending small pieces could hold a call open past the run's time limit.
"""

import ssl
from collections.abc import Iterable
from time import perf_counter
from typing import Any

import httpcore2
import httpx2

_WRITE_BYTES = 16_384


class _Deadline:
    def __init__(self, seconds: float) -> None:
        self._end = perf_counter() + seconds

    def left(self, timeout: float | None, expired: type[httpcore2.TimeoutException]) -> float:
        """The shorter of the usual timeout and the time left before the deadline."""
        left = self._end - perf_counter()
        if left <= 0:
            raise expired("the call reached its deadline")
        return left if timeout is None else min(timeout, left)


class _Stream(httpcore2.NetworkStream):
    def __init__(self, inner: httpcore2.NetworkStream, deadline: _Deadline) -> None:
        self._inner = inner
        self._deadline = deadline

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, self._deadline.left(timeout, httpcore2.ReadTimeout))

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        for start in range(0, len(buffer), _WRITE_BYTES):
            left = self._deadline.left(timeout, httpcore2.WriteTimeout)
            self._inner.write(buffer[start : start + _WRITE_BYTES], left)

    def close(self) -> None:
        self._inner.close()

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore2.NetworkStream:
        left = self._deadline.left(timeout, httpcore2.ConnectTimeout)
        return _Stream(
            self._inner.start_tls(ssl_context, server_hostname, left),
            self._deadline,
        )

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _Backend(httpcore2.SyncBackend):
    def __init__(self, deadline: _Deadline) -> None:
        self._deadline = deadline

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore2.SOCKET_OPTION] | None = None,
    ) -> httpcore2.NetworkStream:
        left = self._deadline.left(timeout, httpcore2.ConnectTimeout)
        stream = super().connect_tcp(host, port, left, local_address, socket_options)
        return _Stream(stream, self._deadline)


class DeadlineTransport(httpx2.HTTPTransport):
    """Direct connections only, without a proxy. The deadline starts on creation."""

    def __init__(self, seconds: float) -> None:
        # The parent only builds a pool, and offers no way to choose its network backend.
        self._pool = httpcore2.ConnectionPool(
            ssl_context=httpx2.create_ssl_context(trust_env=False),
            network_backend=_Backend(_Deadline(seconds)),
        )
