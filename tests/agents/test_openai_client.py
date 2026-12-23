import httpx2
import pytest
from openai import APIStatusError, APITimeoutError, OpenAI
from openai.types.responses import Response

from gonzago.agents.openai.client import responses_client

PLACEHOLDER = "invalid-test-placeholder"


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ORG_ID", raising=False)
    monkeypatch.delenv("OPENAI_PROJECT_ID", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-placeholder")


def response() -> dict[str, object]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": 5,
        "model": "offline-test",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "temperature": 1,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1,
        "usage": {
            "input_tokens": 4,
            "output_tokens": 1,
            "total_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "metadata": {},
        "store": False,
    }


def send(client: OpenAI) -> Response:
    return client.responses.create(
        model="offline-test", input="Hello", max_output_tokens=5, store=False
    )


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("unexpected transport request")


def test_one_sdk_request_uses_explicit_destination_key_and_timeout() -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=response())

    with responses_client(
        api_key=PLACEHOLDER, timeout=0.25, transport=httpx2.MockTransport(handle)
    ) as client:
        assert client.max_retries == 0
        usage = send(client).usage
        assert usage is not None
        assert usage.input_tokens == 4
        with pytest.raises(RuntimeError, match="only one request"):
            send(client)
    assert client.is_closed()
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == f"Bearer {PLACEHOLDER}"
    assert "openai-organization" not in request.headers
    assert "openai-project" not in request.headers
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
        responses_client(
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
        responses_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(timeout)
        ) as client,
        pytest.raises(APITimeoutError),
    ):
        send(client)
    assert client.is_closed()


def test_client_blocks_other_sdk_endpoints() -> None:
    with (
        responses_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)
        ) as client,
        pytest.raises(ValueError, match="Responses endpoint"),
    ):
        client.models.list()


@pytest.mark.parametrize("key", ["", " ", "bad key", "bad\nkey", "☃"])
def test_invalid_key_never_falls_back_to_environment(key: str) -> None:
    with (
        pytest.raises(ValueError, match="explicit"),
        responses_client(api_key=key, timeout=1, transport=httpx2.MockTransport(never_send)),
    ):
        pytest.fail("accepted invalid key")


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_timeout_rejected(timeout: float) -> None:
    with (
        pytest.raises(ValueError, match="timeout"),
        responses_client(
            api_key=PLACEHOLDER, timeout=timeout, transport=httpx2.MockTransport(never_send)
        ),
    ):
        pytest.fail("accepted invalid timeout")


def test_webhook_secret_is_not_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_WEBHOOK_SECRET", "unused-webhook-secret")
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=response())

    with responses_client(
        api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(handle)
    ) as client:
        send(client)
        assert client.webhook_secret == ""
    assert b"unused-webhook-secret" not in requests[0].content
    assert "unused-webhook-secret" not in requests[0].headers.values()


@pytest.mark.parametrize(
    "name",
    ["OPENAI_CUSTOM_HEADERS", "OPENAI_ADMIN_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"],
)
def test_environment_cannot_inject_credentials_or_headers(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "x-test: unused")
    with (
        pytest.raises(ValueError, match=name),
        responses_client(
            api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(never_send)
        ),
    ):
        pytest.fail("accepted environment override")
