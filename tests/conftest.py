import socket
import threading
from functools import cache
from typing import Any, NoReturn

import pytest

from gonzago.revision import harness_revision
from gonzago.scenarios.acme_software.data import business_data


class NetworkAccessError(AssertionError):
    pass


_revision = cache(harness_revision)
_business_data = cache(business_data)


@pytest.fixture(autouse=True)
def reuse_slow_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asks git for the commit once, and builds each seed's data once, per test process.

    Neither changes during a test run. The tests of both functions import them directly,
    so they still call the real ones.
    """
    monkeypatch.setattr("gonzago.experiments.runner.harness_revision", _revision)
    for module in ("api", "checks", "scenario"):
        monkeypatch.setattr(
            f"gonzago.scenarios.acme_software.{module}.business_data", _business_data
        )


_INTERNET = (socket.AF_INET, socket.AF_INET6)
_LOOKUPS = ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr")


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails any test that opens an internet socket or looks up a host name.

    Local socket pairs stay allowed, since event loops use them internally. Windows
    builds a pair from loopback sockets, so those are allowed only during that call.
    """
    original = socket.socket.__init__
    original_pair = socket.socketpair
    pairing = threading.local()

    def guarded(self: socket.socket, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        if self.family in _INTERNET and not getattr(pairing, "active", False):
            family = self.family.name
            self.close()
            raise NetworkAccessError(f"a test opened an {family} socket")

    def pair(*args: Any, **kwargs: Any) -> tuple[socket.socket, socket.socket]:
        pairing.active = True
        try:
            return original_pair(*args, **kwargs)
        finally:
            pairing.active = False

    def refuse(*args: object, **kwargs: object) -> NoReturn:
        raise NetworkAccessError(f"a test looked up a host name: {args[0] if args else None!r}")

    monkeypatch.setattr(socket.socket, "__init__", guarded)
    monkeypatch.setattr(socket, "socketpair", pair)
    for name in _LOOKUPS:
        monkeypatch.setattr(socket, name, refuse)
