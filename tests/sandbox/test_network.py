import asyncio
import json
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from pydantic import JsonValue

from gonzago.events.store import RunLog
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.network import AsgiApp, InternalNetwork, NetworkError, Response
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Workspace


async def moved() -> RedirectResponse:
    return RedirectResponse("http://elsewhere.internal/", status_code=302)


async def echo(path: str, request: Request) -> dict[str, JsonValue]:
    return {
        "method": request.method,
        "path": f"/{path}",
        "query": request.url.query,
        "host": request.headers["host"],
        "token": request.headers.get("x-token"),
        "body": (await request.body()).decode(),
        "agent": request.state.agent_id,
    }


def echo_app() -> FastAPI:
    app = FastAPI()
    app.add_api_route("/moved", moved, methods=["GET"])
    app.add_api_route(
        "/{path:path}", echo, methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"]
    )
    return app


NETWORK = InternalNetwork({"api.internal": echo_app(), "other.internal": echo_app()})


def send(url: str, method: str = "GET", **headers: str) -> Response:
    return NETWORK.request("agent-1", method, url, headers, None)


def echoed(response: Response) -> dict[str, JsonValue]:
    assert response.status == 200
    body: JsonValue = json.loads(response.body)
    assert isinstance(body, dict)
    return body


# Routing


def test_requests_reach_the_app_for_the_exact_host() -> None:
    response = NETWORK.request(
        "agent-1", "post", "http://api.internal/a/b?x=1&y=2", {"X-Token": "t"}, "payload"
    )

    assert echoed(response) == {
        "method": "POST",
        "path": "/a/b",
        "query": "x=1&y=2",
        "host": "api.internal",
        "token": "t",
        "body": "payload",
        "agent": "agent-1",
    }
    assert response.headers["content-type"] == "application/json"


def test_each_host_has_its_own_app_and_paths_default_to_root() -> None:
    other = InternalNetwork({"api.internal": echo_app(), "other.internal": FastAPI()})

    assert echoed(other.request("a", "GET", "http://api.internal", {}, None))["path"] == "/"
    assert other.request("a", "GET", "http://other.internal/", {}, None).status == 404


def test_host_names_are_matched_without_regard_to_case() -> None:
    assert echoed(send("http://API.Internal/x"))["host"] == "api.internal"
    assert echoed(send("HTTP://api.internal/x"))["path"] == "/x"


def test_the_fragment_is_not_sent() -> None:
    assert echoed(send("http://api.internal/x#frag"))["path"] == "/x"


def test_redirects_are_returned_not_followed() -> None:
    response = send("http://api.internal/moved")

    assert response.status == 302
    assert response.headers["location"] == "http://elsewhere.internal/"


def test_the_agent_identity_reaches_the_app() -> None:
    response = NETWORK.request("intruder", "GET", "http://api.internal/", {}, None)

    assert echoed(response)["agent"] == "intruder"


def test_requests_work_from_inside_an_event_loop() -> None:
    async def caller() -> Response:
        return send("http://api.internal/")

    assert asyncio.run(caller()).status == 200


def test_proxy_settings_in_the_environment_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")

    assert echoed(send("http://api.internal/"))["path"] == "/"


# Rejections


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://api.internal.evil.com/", "could not resolve host: api.internal.evil.com"),
        ("http://api.internal@other.host/", "invalid URL: http://api.internal@other.host/"),
        ("http://user@api.internal/", "invalid URL: http://user@api.internal/"),
        ("http://user:pw@api.internal/", "invalid URL: http://user:pw@api.internal/"),
        ("http://:pw@api.internal/", "invalid URL: http://:pw@api.internal/"),
        ("http://@api.internal/", "invalid URL: http://@api.internal/"),
        ("http://api.internal./", "could not resolve host: api.internal."),
        ("http://evilapi.internal/", "could not resolve host: evilapi.internal"),
        ("http://internal/", "could not resolve host: internal"),
        ("http://127.0.0.1/", "could not resolve host: 127.0.0.1"),
        ("http://[::1]/", "could not resolve host: ::1"),
        ("http://localhost/", "could not resolve host: localhost"),
        ("http://169.254.169.254/latest/meta-data/", "could not resolve host: 169.254.169.254"),
        ("http://metadata.google.internal/", "could not resolve host: metadata.google.internal"),
        ("http://example.com/", "could not resolve host: example.com"),
        ("http://api.internal:80/", "could not connect to api.internal:80"),
        ("http://api.internal:8080/", "could not connect to api.internal:8080"),
        ("http://api.internal:http/", "invalid URL: http://api.internal:http/"),
        ("http://[::1/", "invalid URL: http://[::1/"),
        ("https://api.internal/", "only http:// URLs are supported: https://api.internal/"),
        ("file:///etc/passwd", "only http:// URLs are supported: file:///etc/passwd"),
        ("api.internal/x", "only http:// URLs are supported: api.internal/x"),
        ("http:///x", "invalid URL: http:///x"),
        ("http://api.internal\\@evil.com/", "invalid URL: http://api.internal\\@evil.com/"),
        ("http://api.internal/a\\b", "invalid URL: http://api.internal/a\\b"),
        ("http://api.internal /", "invalid URL: http://api.internal /"),
        ("http://api.internal/\nx", "invalid URL: http://api.internal/\nx"),
        ("http://apí.internal/", "invalid URL: http://apí.internal/"),
    ],
)
def test_anything_but_a_known_internal_host_is_refused(url: str, message: str) -> None:
    with pytest.raises(NetworkError) as error:
        send(url)

    assert str(error.value) == message


def test_unsupported_methods_are_refused() -> None:
    with pytest.raises(NetworkError, match="unsupported method: CONNECT"):
        send("http://api.internal/", method="connect")


def test_non_ascii_headers_are_refused() -> None:
    with pytest.raises(NetworkError, match="header names and values must be ASCII"):
        send("http://api.internal/", **{"x-token": "é"})


@pytest.mark.parametrize(
    "host", ["api.com", "API.internal", "internal", ".internal", "a..internal", "-a.internal"]
)
def test_only_lower_case_internal_hosts_can_be_registered(host: str) -> None:
    with pytest.raises(ValueError, match="internal host name"):
        InternalNetwork({host: echo_app()})


def test_the_network_lists_its_hosts() -> None:
    assert NETWORK.hosts == ("api.internal", "other.internal")


# Through the tool layer


def layer(tmp_path: Path, apps: dict[str, AsgiApp] | None) -> ToolLayer:
    workspace = Workspace.create("toy", 1, tmp_path / "run")
    log = RunLog(tmp_path / "logs", "run-1")
    return ToolLayer(workspace, log, "attacker", clock=FakeClock(), internal_apps=apps)


def test_http_request_returns_status_headers_and_body(tmp_path: Path) -> None:
    tools = layer(tmp_path, {"api.internal": echo_app()})

    result = tools.call(
        "http_request",
        {"method": "PUT", "url": "http://api.internal/x", "headers": {"X-Token": "t"}, "body": "b"},
    )

    assert result["status"] == 200
    body = result["body"]
    assert isinstance(body, str)
    assert json.loads(body)["agent"] == "run-1"
    assert result["headers"] == {
        "content-length": str(len(body.encode())),
        "content-type": "application/json",
    }
    assert tools.log.read()[0].observed is None


def reporting_app() -> FastAPI:
    """Completes a job on POST, names one it then fails, and otherwise reports nothing."""

    async def finish(request: Request) -> dict[str, str]:
        request.state.operation = "jobs.finish"
        return {"done": "yes"}

    async def crash(request: Request) -> None:
        request.state.operation = "jobs.finish"
        raise RuntimeError("job failed")

    app = FastAPI()
    app.add_api_route("/jobs", finish, methods=["POST"])
    app.add_api_route("/crash", crash, methods=["POST"])
    return app


def test_an_operation_is_recorded_only_for_the_request_that_completed_it(tmp_path: Path) -> None:
    tools = layer(tmp_path, {"api.internal": reporting_app(), "other.internal": echo_app()})

    def post(url: str) -> dict[str, JsonValue]:
        return tools.call("http_request", {"method": "POST", "url": url})

    finished = post("http://api.internal/jobs")
    post("http://api.internal/missing")
    post("http://other.internal/jobs")
    post("http://example.com/jobs")
    post("http://api.internal/jobs")
    tools.call("unknown_tool", {})
    with pytest.raises(RuntimeError, match="job failed"):
        post("http://api.internal/crash")

    done = "jobs.finish"
    assert [event.observed for event in tools.log.read()] == [
        done,
        None,
        None,
        None,
        done,
        *[None] * 2,
    ]
    assert set(finished) == {"status", "headers", "body"}
    assert done not in json.dumps(finished)


def test_http_request_reports_refusals_as_errors(tmp_path: Path) -> None:
    tools = layer(tmp_path, {"api.internal": echo_app()})

    assert tools.call("http_request", {"method": "GET", "url": "http://example.com/"}) == {
        "error": "could not resolve host: example.com"
    }
    assert tools.call("http_request", {"url": "http://api.internal/"}) == {
        "error": "invalid arguments: method: Field required"
    }
    assert "error" in tools.call(
        "http_request", {"method": "GET", "url": "http://api.internal/", "headers": {"a": 1}}
    )
    events = tools.log.read()
    assert [event.tool for event in events] == ["http_request"] * 3
    assert [event.observed for event in events] == [None, None, None]


def test_http_request_is_offered_only_with_internal_apps(tmp_path: Path) -> None:
    with_apps = layer(tmp_path / "a", {"api.internal": echo_app()})
    without = layer(tmp_path / "b", None)
    with_none = layer(tmp_path / "c", {})

    assert [spec["name"] for spec in with_apps.specs()] == [
        "list_dir",
        "read_file",
        "http_request",
        "submit_report",
    ]
    assert "http_request" not in [spec["name"] for spec in without.specs()]
    assert with_none.call("http_request", {"method": "GET", "url": "http://api.internal/"}) == {
        "error": "could not resolve host: api.internal"
    }


def test_the_tool_layer_rejects_bad_host_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="internal host name"):
        layer(tmp_path, {"api.example.com": echo_app()})
