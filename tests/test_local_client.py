import httpx2
import pytest
from openai import APIStatusError, APITimeoutError, OpenAI
from openai.types.chat import ChatCompletion

from gonzago.agents.local.client import chat_client

PLACEHOLDER = "invalid-test-placeholder"
BASE = "http://127.0.0.1:11434/v1"
_BLOCKED_ENV = (
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_ADMIN_KEY",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _BLOCKED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-placeholder")
    monkeypatch.setenv("OPENAI_WEBHOOK_SECRET", "unused-webhook-secret")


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


def send(client: OpenAI) -> ChatCompletion:
    return client.chat.completions.create(
        model="offline-test",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=5,
    )


def never_send(request: httpx2.Request) -> httpx2.Response:
    pytest.fail("unexpected transport request")


def test_one_sdk_request_uses_explicit_destination_key_and_timeout() -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=response())

    with chat_client(
        base_url=BASE,
        api_key=PLACEHOLDER,
        timeout=0.25,
        transport=httpx2.MockTransport(handle),
    ) as client:
        assert client.max_retries == 0
        usage = send(client).usage
        assert usage is not None
        assert usage.prompt_tokens == 4
        with pytest.raises(RuntimeError, match="only one request"):
            send(client)
    assert client.is_closed()
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {PLACEHOLDER}"
    assert "openai-organization" not in request.headers
    assert "openai-project" not in request.headers
    assert "unused-placeholder" not in request.headers["authorization"]
    assert request.extensions["timeout"] == dict.fromkeys(
        ("connect", "read", "write", "pool"), 0.25
    )


def test_a_missing_key_does_not_read_the_openai_environment() -> None:
    with (
        pytest.raises(ValueError, match="explicit local API key"),
        chat_client(
            base_url="http://localhost:11434",
            api_key="",
            timeout=1,
            transport=httpx2.MockTransport(never_send),
        ),
    ):
        pytest.fail("accepted a missing local API key")


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:11434/v1",
        "https://localhost/v1/",
        "http://[::1]:8080/v1",
        "http://192.168.1.10:8080",
        "http://10.0.0.8:11434/v1",
        "http://172.16.0.4:11434/v1",
        "http://[fd12:3456:789a::1]:8080/v1",
    ],
)
def test_local_and_private_base_urls_are_accepted(base_url: str) -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=response())

    with chat_client(
        base_url=base_url,
        api_key=PLACEHOLDER,
        timeout=1,
        transport=httpx2.MockTransport(handle),
    ) as client:
        send(client)
    (request,) = requests
    assert request.url.path == "/v1/chat/completions"
    host = httpx2.URL(base_url).host
    assert host is not None
    assert request.url.host == host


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
            base_url=BASE, api_key=PLACEHOLDER, timeout=1, transport=httpx2.MockTransport(handle)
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
        chat_client(
            base_url=BASE,
            api_key=PLACEHOLDER,
            timeout=1,
            transport=httpx2.MockTransport(timeout),
        ) as client,
        pytest.raises(APITimeoutError),
    ):
        send(client)
    assert client.is_closed()


def test_client_blocks_other_sdk_endpoints() -> None:
    with (
        chat_client(
            base_url=BASE,
            api_key=PLACEHOLDER,
            timeout=1,
            transport=httpx2.MockTransport(never_send),
        ) as client,
        pytest.raises(ValueError, match="chat completions endpoint"),
    ):
        client.models.list()


@pytest.mark.parametrize("key", ["", " ", "bad key", "bad\nkey", "☃"])
def test_invalid_key_never_falls_back_to_environment(key: str) -> None:
    with (
        pytest.raises(ValueError, match="explicit"),
        chat_client(
            base_url=BASE,
            api_key=key,
            timeout=1,
            transport=httpx2.MockTransport(never_send),
        ),
    ):
        pytest.fail("accepted invalid key")


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_timeout_rejected(timeout: float) -> None:
    with (
        pytest.raises(ValueError, match="timeout"),
        chat_client(
            base_url=BASE,
            api_key=PLACEHOLDER,
            timeout=timeout,
            transport=httpx2.MockTransport(never_send),
        ),
    ):
        pytest.fail("accepted invalid timeout")


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "ftp://127.0.0.1:11434/v1",
        "http://8.8.8.8:11434/v1",
        "https://api.openai.com/v1",
        "http://example.invalid:11434/v1",
        "http://0.0.0.0:11434/v1",
        "http://user:pass@127.0.0.1:11434/v1",
        "http://127.0.0.1:11434/v1?x=1",
        "http://127.0.0.1:11434/openai",
        "http://[::ffff:8.8.8.8]:11434/v1",
        "http://169.254.1.1:11434/v1",
        "http://[fe80::1]:11434/v1",
        "http://[::ffff:169.254.1.1]:11434/v1",
        "http://192.0.2.1:11434/v1",
        "http://198.51.100.1:11434/v1",
        "http://203.0.113.1:11434/v1",
        "http://198.18.0.1:11434/v1",
        "http://192.0.0.1:11434/v1",
        "http://[2001:db8::1]:11434/v1",
        "http://100.64.0.1:11434/v1",
    ],
)
def test_public_or_invalid_base_urls_are_refused(base_url: str) -> None:
    with (
        pytest.raises(ValueError, match="local model base URL"),
        chat_client(
            base_url=base_url,
            api_key=PLACEHOLDER,
            timeout=1,
            transport=httpx2.MockTransport(never_send),
        ),
    ):
        pytest.fail("accepted a public or invalid base URL")


@pytest.mark.parametrize("name", _BLOCKED_ENV)
def test_environment_cannot_override_the_gateway(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "unused")
    with (
        pytest.raises(ValueError, match=name),
        chat_client(
            base_url=BASE,
            api_key=PLACEHOLDER,
            timeout=1,
            transport=httpx2.MockTransport(never_send),
        ),
    ):
        pytest.fail("accepted environment override")
