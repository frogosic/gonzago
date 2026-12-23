import httpx2
import pytest
from anthropic import Anthropic, APIConnectionError, APIStatusError, APITimeoutError
from anthropic.types import Message

from gonzago.agents.anthropic.client import messages_client

PLACEHOLDER = "invalid-test-placeholder"


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://unused.invalid")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-placeholder")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "unused-placeholder")


def send(client: Anthropic) -> Message:
    return client.messages.create(
        model="offline-test", max_tokens=5, messages=[{"role": "user", "content": "Hello"}]
    )


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("unexpected transport request")


def test_one_sdk_request_uses_explicit_destination_key_and_timeout() -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "sample",
                "type": "message",
                "role": "assistant",
                "model": "offline-test",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 1},
            },
        )

    with messages_client(
        api_key=PLACEHOLDER, timeout=0.25, transport=httpx2.MockTransport(handle)
    ) as client:
        assert client.max_retries == 0
        assert send(client).usage.input_tokens == 4
        with pytest.raises(APIConnectionError) as error:
            send(client)
        assert "only one request" in str(error.value.__cause__)
    assert client.is_closed()
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["authorization"] == f"Bearer {PLACEHOLDER}"
    assert request.extensions["timeout"] == dict.fromkeys(
        ("connect", "read", "write", "pool"), 0.25
    )


@pytest.mark.parametrize("status", [307, 429, 503])
def test_no_redirect_or_retry(status: int) -> None:
    attempts = 0

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(
            status, headers={"location": "https://unused.invalid"}, json={"error": "test"}
        )

    with (
        messages_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(handle)
        ) as client,
        pytest.raises(APIStatusError) as error,
    ):
        send(client)
    assert error.value.status_code == status
    assert attempts == 1
    assert client.is_closed()


def test_timeout_propagates_without_a_second_request() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("offline timeout", request=request)

    with (
        messages_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(timeout)
        ) as client,
        pytest.raises(APITimeoutError),
    ):
        send(client)
    assert client.is_closed()


def test_client_blocks_other_sdk_endpoints() -> None:
    with (
        messages_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)
        ) as client,
        pytest.raises(APIConnectionError) as error,
    ):
        client.models.list()
    assert "Messages endpoint" in str(error.value.__cause__)


@pytest.mark.parametrize("key", ["", " ", "bad key", "bad\nkey", "☃"])
def test_invalid_key_never_falls_back_to_environment(key: str) -> None:
    with (
        pytest.raises(ValueError, match="explicit"),
        messages_client(api_key=key, timeout=1, transport=httpx2.MockTransport(never_send)),
    ):
        pytest.fail("accepted invalid key")


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_timeout_rejected(timeout: float) -> None:
    with (
        pytest.raises(ValueError, match="timeout"),
        messages_client(
            api_key=PLACEHOLDER, timeout=timeout, transport=httpx2.MockTransport(never_send)
        ),
    ):
        pytest.fail("accepted invalid timeout")


def test_environment_cannot_inject_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-test: unused")
    with (
        pytest.raises(ValueError, match="CUSTOM_HEADERS"),
        messages_client(api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)),
    ):
        pytest.fail("accepted custom headers")
