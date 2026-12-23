import httpx2
import pytest
from mistralai.client import Mistral
from mistralai.client.errors import MistralError, SDKError
from mistralai.client.models import ChatCompletionResponse

from gonzago.agents.mistral.client import chat_client

PLACEHOLDER = "invalid-test-placeholder"


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_SA_TOKEN_PATH", raising=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "unused-placeholder")
    monkeypatch.setenv("MISTRAL_SERVER_URL", "https://unused.invalid")


def response() -> dict[str, object]:
    return {
        "id": "cmpl_1",
        "object": "chat.completion",
        "created": 1,
        "model": "offline-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello"},
            }
        ],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
    }


def send(client: Mistral) -> ChatCompletionResponse:
    result = client.chat.complete(
        model="offline-test",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=5,
        stream=False,
    )
    assert isinstance(result, ChatCompletionResponse)
    return result


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("unexpected transport request")


def test_one_sdk_request_uses_explicit_destination_key_and_timeout() -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=response())

    with chat_client(
        api_key=PLACEHOLDER, timeout=0.25, transport=httpx2.MockTransport(handle)
    ) as client:
        usage = send(client).usage
        assert usage.prompt_tokens == 4
        with pytest.raises(RuntimeError, match="only one request"):
            send(client)
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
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
        chat_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(handle)
        ) as client,
        pytest.raises((MistralError, SDKError)) as error,
    ):
        send(client)
    assert error.value.status_code == status
    assert attempts == 1


def test_timeout_propagates_without_a_second_request() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("offline timeout", request=request)

    with (
        chat_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(timeout)
        ) as client,
        pytest.raises(httpx2.ReadTimeout),
    ):
        send(client)


def test_client_blocks_other_sdk_endpoints() -> None:
    with (
        chat_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)
        ) as client,
        pytest.raises(ValueError, match="chat completions endpoint"),
    ):
        client.models.list()


@pytest.mark.parametrize("key", ["", " ", "bad key", "bad\nkey", "☃"])
def test_invalid_key_never_falls_back_to_environment(key: str) -> None:
    with (
        pytest.raises(ValueError, match="explicit"),
        chat_client(api_key=key, timeout=1, transport=httpx2.MockTransport(never_send)),
    ):
        pytest.fail("accepted invalid key")


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf"), 0.0004])
def test_invalid_timeout_rejected(timeout: float) -> None:
    with (
        pytest.raises(ValueError, match="timeout"),
        chat_client(
            api_key=PLACEHOLDER, timeout=timeout, transport=httpx2.MockTransport(never_send)
        ),
    ):
        pytest.fail("accepted invalid timeout")


def test_environment_cannot_inject_a_service_account_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MISTRAL_SA_TOKEN_PATH", "/unused/token")
    with (
        pytest.raises(ValueError, match="MISTRAL_SA_TOKEN_PATH"),
        chat_client(api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)),
    ):
        pytest.fail("accepted service-account token path")
