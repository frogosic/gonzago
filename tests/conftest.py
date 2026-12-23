import socket
import threading
from typing import Any, NoReturn

import pytest


class NetworkAccessError(AssertionError):
    pass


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
