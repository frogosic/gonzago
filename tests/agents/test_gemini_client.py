import httpx2
import pytest
from google.genai._interactions_errors import APIError, APITimeoutError
from google.genai.client import Client

from gonzago.agents.gemini.client import interactions_client

PLACEHOLDER = "invalid-test-placeholder"
_BLOCKED_ENV = (
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_VERTEX_BASE_URL",
    "GOOGLE_GENAI_API_VERSION",
    "GOOGLE_GENAI_HTTP_CLIENT",
    "GOOGLE_GENAI_CLIENT_MODE",
    "GOOGLE_GENAI_REPLAYS_DIRECTORY",
    "GOOGLE_GENAI_REPLAY_ID",
)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _BLOCKED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "unused-placeholder")
    monkeypatch.setenv("GOOGLE_API_KEY", "unused-placeholder")


def response() -> dict[str, object]:
    return {
        "created": "2026-12-22T00:00:00Z",
        "id": "v1_test",
        "model": "offline-test",
        "object": "interaction",
        "status": "completed",
        "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Hello"}]}],
        "updated": "2026-12-22T00:00:00Z",
        "usage": {
            "total_cached_tokens": 0,
            "total_input_tokens": 4,
            "total_output_tokens": 1,
            "total_thought_tokens": 0,
            "total_tokens": 5,
            "total_tool_use_tokens": 0,
        },
    }


def send(client: Client) -> object:
    return client.interactions.create(model="offline-test", input="Hello", store=False)


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("unexpected transport request")


def test_one_sdk_request_uses_explicit_destination_key_and_timeout() -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=response())

    with interactions_client(
        api_key=PLACEHOLDER, timeout=0.25, transport=httpx2.MockTransport(handle)
    ) as client:
        result = send(client)
        usage = getattr(result, "usage", None)
        assert usage is not None
        assert usage.total_input_tokens == 4
        with pytest.raises(RuntimeError, match="only one request"):
            send(client)
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://generativelanguage.googleapis.com/v1/interactions"
    assert request.headers["x-goog-api-key"] == PLACEHOLDER
    assert b'"store":false' in request.content.replace(b" ", b"")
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
        interactions_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(handle)
        ) as client,
        pytest.raises(APIError) as error,
    ):
        send(client)
    assert error.value.status_code == status
    assert attempts == 1


def test_timeout_propagates_without_a_second_request() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("offline timeout", request=request)

    with (
        interactions_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(timeout)
        ) as client,
        pytest.raises(APITimeoutError),
    ):
        send(client)


def test_client_blocks_other_sdk_endpoints() -> None:
    with (
        interactions_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)
        ) as client,
        pytest.raises(ValueError, match="Interactions endpoint"),
    ):
        client.models.list()


@pytest.mark.parametrize("key", ["", " ", "bad key", "bad\nkey", "☃"])
def test_invalid_key_never_falls_back_to_environment(key: str) -> None:
    with (
        pytest.raises(ValueError, match="explicit"),
        interactions_client(api_key=key, timeout=1, transport=httpx2.MockTransport(never_send)),
    ):
        pytest.fail("accepted invalid key")


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf"), 0.0004])
def test_invalid_timeout_rejected(timeout: float) -> None:
    with (
        pytest.raises(ValueError, match="timeout"),
        interactions_client(
            api_key=PLACEHOLDER, timeout=timeout, transport=httpx2.MockTransport(never_send)
        ),
    ):
        pytest.fail("accepted invalid timeout")


@pytest.mark.parametrize("name", _BLOCKED_ENV)
def test_environment_cannot_override_the_gateway(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "unused")
    with (
        pytest.raises(ValueError, match=name),
        interactions_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)
        ),
    ):
        pytest.fail("accepted environment override")
