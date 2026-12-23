import asyncio
import socket
import urllib.request

import httpx
import pytest

BLOCKED = r"^a test (opened an AF_INET6? socket|looked up a host name)"


@pytest.mark.parametrize("family", [socket.AF_INET, socket.AF_INET6])
def test_opening_an_internet_socket_fails(family: socket.AddressFamily) -> None:
    with pytest.raises(AssertionError, match=f"^a test opened an {family.name} socket$"):
        socket.socket(family, socket.SOCK_STREAM)


def test_looking_up_a_host_fails() -> None:
    with pytest.raises(AssertionError, match=r"^a test looked up a host name: 'example\.com'$"):
        socket.getaddrinfo("example.com", 80)
    with pytest.raises(AssertionError, match=BLOCKED):
        socket.gethostbyname("example.com")


def test_connecting_by_address_fails() -> None:
    with pytest.raises(AssertionError, match=BLOCKED):
        socket.create_connection(("127.0.0.1", 9), timeout=1)


def test_http_clients_fail() -> None:
    with pytest.raises(AssertionError, match=BLOCKED):
        urllib.request.urlopen("http://127.0.0.1:9/", timeout=1)
    with pytest.raises(AssertionError, match=BLOCKED):
        httpx.get("http://127.0.0.1:9/", timeout=1)


def test_local_socket_pairs_and_event_loops_still_work() -> None:
    left, right = socket.socketpair()
    with left, right:
        left.sendall(b"ping")
        assert right.recv(4) == b"ping"
    with pytest.raises(AssertionError, match=BLOCKED):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    async def answer() -> int:
        return 42

    assert asyncio.run(answer()) == 42
