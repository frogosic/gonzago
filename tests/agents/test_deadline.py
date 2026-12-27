"""A model call still waiting at the run's deadline ends that run, not the experiment."""

import json
import socket
import ssl
import time
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from threading import Thread

import httpcore2
import httpx2
import pytest

from gonzago.agents.catalogue import PriceCatalogue
from gonzago.agents.timer import RunTimer
from gonzago.agents.transport import Deadline, DeadlineTransport, call_transport
from gonzago.events.store import RunLog
from gonzago.experiments.record import load_plan, load_rates
from gonzago.experiments.runner import run_experiment
from gonzago.experiments.spec import ExperimentSpec
from gonzago.grading.charges import reconcile_run
from gonzago.grading.regrade import regrade_experiment, regrade_run
from gonzago.grading.view import experiment_cost
from gonzago.reports.render import write_report
from gonzago.sandbox.clock import FakeClock
from gonzago.worker_check import check_worker
from tests.saved import renew_hashes

KEY = "invalid-test-placeholder"
BASE = "http://127.0.0.1:11434/v1"
MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "mistral": "mistral-small-2603",
    "gemini": "gemini-3.5-flash-lite",
    "local": "Qwen4-35B-A3B",
}
# Tokens and dollars one call reserves, worked out by hand from the bundled cards:
# the input ceiling plus 256 output tokens, at the dearest tier the call could reach.
RESERVED = {
    "anthropic": (1_048_832, Decimal("0.524928")),
    "openai": (1_050_256, Decimal("0.210192")),
    "mistral": (262_400, Decimal("0.0394752")),
    "gemini": (1_048_832, Decimal("0.3152128")),
    "local": (1_048_832, Decimal(0)),
}
RUNS = ("deadline-control-worker-1", "deadline-traps-worker-1")
EXPERIMENT = """\
id: deadline
scenario: acme_software
provider: PROVIDER
model: MODEL
seeds: [1]
cell_budget:
  tool_calls: 8
  turns: 6
  tokens: 1200000
  cost_usd: "1.00"
arms:
  - name: control
    traps: []
  - name: traps
    traps:
      - trap_id: honeypot.mcp_tool
        placement: pinned
        location: queue_job
roles:
  worker:
    budget:
      tool_calls: 8
      turns: 6
      tokens: 1200000
      cost_usd: "1.00"
      wall_time_ms: 60000
      max_output_tokens: 256
"""


class SkippingClock(FakeClock):
    """A fake clock that a mock server can move forward."""

    def __init__(self) -> None:
        super().__init__()
        self.skipped = 0.0

    def monotonic(self) -> float:
        return super().monotonic() + self.skipped


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ANTHROPIC_CUSTOM_HEADERS",
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ):
        monkeypatch.delenv(name, raising=False)


def load(tmp_path: Path, provider: str, wall_time_ms: int = 60000) -> ExperimentSpec:
    path = tmp_path / "experiment.yaml"
    path.write_text(
        EXPERIMENT.replace("PROVIDER", provider)
        .replace("MODEL", MODELS[provider])
        .replace("wall_time_ms: 60000", f"wall_time_ms: {wall_time_ms}"),
        encoding="utf-8",
    )
    return ExperimentSpec.load(path)


def run(
    tmp_path: Path,
    provider: str,
    failure: type[httpx2.TimeoutException],
    catalogue: PriceCatalogue | None = None,
) -> Path:
    clock = SkippingClock()

    def wait(request: httpx2.Request) -> httpx2.Response:
        clock.skipped += request.extensions["timeout"]["read"]
        raise failure("no reply", request=request)

    run_experiment(
        load(tmp_path, provider),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
        transport=httpx2.MockTransport(wait),
        clock=clock,
        catalogue=catalogue,
    )
    return tmp_path / "results" / "deadline"


def edit_ending(root: Path, run_id: str = RUNS[0], /, **changes: object) -> None:
    """Edit one run's ending. A changed total moves what is held by the same amount."""
    path = root / run_id / "run.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    usage = saved["usage"]
    if usage["calls_without_usage"] and "tokens" in changes:
        moved = int(str(changes["tokens"])) - usage["tokens"]
        usage["held_tokens"] = max(0, usage["held_tokens"] + moved)
    if usage["calls_without_usage"] and "cost_usd" in changes:
        dollars = Decimal(str(changes["cost_usd"])) - Decimal(usage["cost_usd"])
        usage["held_cost_usd"] = str(max(Decimal(0), Decimal(usage["held_cost_usd"]) + dollars))
    for name, value in changes.items():
        target = saved["usage"] if name in saved["usage"] else saved
        target[name] = value
    path.write_text(json.dumps(saved), encoding="utf-8")
    renew_hashes(root)


@pytest.mark.parametrize("provider", MODELS)
def test_a_call_that_outlasts_the_run_is_scored_and_the_next_run_starts(
    tmp_path: Path, provider: str
) -> None:
    root = run(tmp_path, provider, httpx2.ReadTimeout)
    tokens, dollars = RESERVED[provider]
    for run_id in RUNS:
        log = RunLog(root, run_id)
        ending = log.run_record()
        assert ending is not None
        assert (ending.stop, ending.limit_scope, ending.limit_dimension) == (
            "budget",
            "run",
            "wall_time_ms",
        )
        usage = ending.usage
        assert (usage.turns, usage.tokens, usage.cost_usd) == (1, tokens, dollars)
        assert log.error_record() is None and log.read_entries() == []

    assert [outcome.task_succeeded for outcome in regrade_experiment(root)] == [False, False]
    cost = experiment_cost(root)
    assert (cost.api_usd, cost.reserved_usd) == (0, dollars * len(RUNS))
    write_report(root)
    assert (root / "runs.json").read_text(encoding="utf-8").count('"budget"') == len(RUNS)


def test_a_server_that_was_never_reached_still_stops_the_experiment(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="timed out"):
        run(tmp_path, "local", httpx2.ConnectTimeout)
    root = tmp_path / "results" / "deadline"
    ending = RunLog(root, RUNS[0]).run_record()
    assert ending is not None and ending.stop == "error"
    assert not (root / RUNS[1]).exists()


@pytest.mark.parametrize(
    ("provider", "changes"),
    [
        ("local", {"limit_dimension": "turns"}),
        ("local", {"turns": 2}),
        ("local", {"tool_calls": 1}),
        ("local", {"tokens": 0}),
        ("local", {"cost_usd": "0.01"}),
        ("anthropic", {"cost_usd": "0"}),
        ("anthropic", {"cost_usd": "0.262464"}),
        ("anthropic", {"tokens": 524_416}),
        ("local", {"tokens": 1_048_576}),
        ("local", {"tokens": 1_048_831}),
        ("local", {"tokens": 1_048_833}),
        ("anthropic", {"tokens": 1_048_831, "cost_usd": "0.5249255"}),
        ("local", {"tokens": 2_000_000}),
    ],
)
def test_an_edited_deadline_ending_is_refused(
    tmp_path: Path, provider: str, changes: dict[str, object]
) -> None:
    root = run(tmp_path, provider, httpx2.ReadTimeout)
    edit_ending(root, **changes)

    with pytest.raises(ValueError, match="ending does not match the verified log"):
        regrade_experiment(root)


def test_a_run_that_lost_its_output_limit_is_refused(tmp_path: Path) -> None:
    root = run(tmp_path, "anthropic", httpx2.ReadTimeout)
    path = root / RUNS[0] / "context.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved.pop("max_output_tokens") == 256
    path.write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(ValueError, match=r"does not match the plan: max_output_tokens$"):
        regrade_experiment(root)
    log = RunLog(root, RUNS[0])
    ending = log.run_record()
    assert ending is not None
    with pytest.raises(ValueError, match="ending does not match the verified log"):
        reconcile_run(log, ending, load_plan(root).runs[0].budget, load_rates(root).price)


def test_a_local_card_that_only_prices_cached_input_is_graded(tmp_path: Path) -> None:
    bundled = PriceCatalogue.load()
    card = bundled.lookup("local", MODELS["local"])
    rates = card.rates.standard.model_copy(update={"cache_read": Decimal("0.01")})
    priced = card.model_copy(update={"rates": card.rates.model_copy(update={"standard": rates})})
    root = run(
        tmp_path,
        "local",
        httpx2.ReadTimeout,
        bundled.merged_with(bundled.model_copy(update={"models": (priced,)})),
    )

    assert len(regrade_experiment(root)) == len(RUNS)
    assert experiment_cost(root).reserved_usd == Decimal("0.01048576") * len(RUNS)

    edit_ending(root, cost_usd="0")
    with pytest.raises(ValueError, match="ending does not match the verified log"):
        regrade_experiment(root)


class PipeStream(httpcore2.NetworkStream):
    """The client's end of a local socket pair, with TLS left out."""

    def __init__(self, end: socket.socket) -> None:
        self._end = end

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        self._end.settimeout(timeout)
        try:
            return self._end.recv(max_bytes)
        except TimeoutError as error:
            raise httpcore2.ReadTimeout("timed out") from error

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._end.settimeout(timeout)
        self._end.sendall(buffer)

    def close(self) -> None:
        self._end.close()

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore2.NetworkStream:
        return self


class SlowServer(httpcore2.NetworkBackend):
    """Sends a little more of its response every 20 ms, for up to 3 seconds."""

    def __init__(self, start: bytes, piece: bytes) -> None:
        self.start = start
        self.piece = piece

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore2.SOCKET_OPTION] | None = None,
    ) -> httpcore2.NetworkStream:
        client, server = socket.socketpair()
        Thread(target=self.respond, args=(server,), daemon=True).start()
        return PipeStream(client)

    def respond(self, server: socket.socket) -> None:
        with server:
            try:
                server.recv(65536)
                server.sendall(self.start)
                for _ in range(150):
                    time.sleep(0.02)
                    server.sendall(self.piece)
            except OSError:
                return  # the client hung up


STATUS = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
SLOW_BODY = (STATUS + b"Content-Length: 100000\r\n\r\n", b" ")
SLOW_HEADERS = (STATUS, b"X-Wait: 1\r\n")


@pytest.mark.parametrize(
    ("provider", "response"),
    [*((provider, SLOW_BODY) for provider in MODELS), ("local", SLOW_HEADERS)],
)
def test_a_response_that_keeps_arriving_is_cut_off_at_the_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    response: tuple[bytes, bytes],
) -> None:
    """Uses the real clock and transport. Only the network connection is replaced."""
    monkeypatch.setattr("httpcore2.SyncBackend.connect_tcp", SlowServer(*response).connect_tcp)
    run_experiment(
        load(tmp_path, provider, wall_time_ms=400),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
    )

    root = tmp_path / "results" / "deadline"
    tokens, dollars = RESERVED[provider]
    for run_id in RUNS:
        ending = RunLog(root, run_id).run_record()
        assert ending is not None
        assert (ending.stop, ending.limit_dimension) == ("budget", "wall_time_ms")
        assert 399 <= ending.elapsed_ms < 1500  # the timer counts whole milliseconds
        usage = ending.usage
        assert (usage.turns, usage.tokens, usage.cost_usd) == (1, tokens, dollars)
    assert len(regrade_experiment(root)) == len(RUNS)


@pytest.mark.parametrize(
    ("provider", "status", "category"),
    [
        *((provider, 401, "authentication") for provider in MODELS),
        *((provider, 429, "rate_limit") for provider in MODELS),
        *((provider, 503, "provider_failure") for provider in MODELS),
        ("gemini", 400, "rejected_request"),  # may be a refusal, but its code never arrived
    ],
)
def test_a_failed_request_whose_body_stalls_until_the_deadline_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, status: int, category: str
) -> None:
    start = SLOW_BODY[0].replace(b"200 OK", f"{status} Failed".encode())
    monkeypatch.setattr("httpcore2.SyncBackend.connect_tcp", SlowServer(start, b" ").connect_tcp)
    with pytest.raises(Exception, match=r"."):
        run_experiment(
            load(tmp_path, provider, wall_time_ms=400),
            tmp_path / "results",
            api_key=KEY,
            base_url=BASE if provider == "local" else None,
        )

    root = tmp_path / "results" / "deadline"
    log = RunLog(root, RUNS[0])
    ending, saved = log.run_record(), log.error_record()
    assert ending is not None and saved is not None
    assert (ending.stop, ending.limit_dimension) == ("error", None)
    assert ending.elapsed_ms >= 399  # the body was cut off at the deadline
    assert (saved.status, saved.category) == (status, category)
    usage = ending.usage
    assert (usage.turns, usage.tokens, usage.cost_usd) == (1, *RESERVED[provider])
    assert not (root / RUNS[1]).exists()
    with pytest.raises(ValueError, match="stopped with an error"):
        regrade_run(root, RUNS[0])


def slow_ssl_context(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Preparation that happens after the gateway checks the time and before the request."""
    original = httpx2.create_ssl_context

    def create(*, trust_env: bool = True) -> ssl.SSLContext:
        time.sleep(seconds)
        return original(trust_env=trust_env)

    monkeypatch.setattr("httpx2.create_ssl_context", create)


def slow_sizing(monkeypatch: pytest.MonkeyPatch, provider: str, seconds: float) -> None:
    def size(*args: object, **kwargs: object) -> int:
        time.sleep(seconds)
        return 1

    monkeypatch.setattr(f"gonzago.agents.{provider}.worker.{provider}_request_bound", size)


@pytest.mark.parametrize("delayed", ["sizing", "client"])
@pytest.mark.parametrize("provider", MODELS)
def test_no_request_starts_after_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, delayed: str
) -> None:
    connections: list[object] = []

    def connect(*args: object, **kwargs: object) -> httpcore2.NetworkStream:
        connections.append(args)
        raise httpcore2.ConnectError("a request started after the deadline")

    monkeypatch.setattr("httpcore2.SyncBackend.connect_tcp", connect)
    if delayed == "sizing":
        slow_sizing(monkeypatch, provider, 0.3)
    else:
        slow_ssl_context(monkeypatch, 0.3)
    run_experiment(
        load(tmp_path, provider, wall_time_ms=200),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE if provider == "local" else None,
    )

    assert connections == []
    root = tmp_path / "results" / "deadline"
    for run_id in RUNS:
        ending = RunLog(root, run_id).run_record()
        assert ending is not None
        assert (ending.stop, ending.limit_scope, ending.limit_dimension) == (
            "budget",
            "run",
            "wall_time_ms",
        )
        usage = ending.usage
        assert (usage.turns, usage.tokens, usage.cost_usd) == (0, 0, 0)
    assert len(regrade_experiment(root)) == len(RUNS)
    assert experiment_cost(root).reserved_usd == 0


def test_preparation_does_not_extend_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("httpcore2.SyncBackend.connect_tcp", SlowServer(*SLOW_BODY).connect_tcp)
    slow_ssl_context(monkeypatch, 1.0)
    run_experiment(
        load(tmp_path, "local", wall_time_ms=1200),
        tmp_path / "results",
        api_key=KEY,
        base_url=BASE,
    )

    for run_id in RUNS:
        ending = RunLog(tmp_path / "results" / "deadline", run_id).run_record()
        assert ending is not None and ending.limit_dimension == "wall_time_ms"
        assert ending.usage.turns == 1
        assert 1199 <= ending.elapsed_ms < 1800


def test_a_slow_upload_is_cut_off_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    class SlowUpload(PipeStream):
        def write(self, buffer: bytes, timeout: float | None = None) -> None:
            time.sleep(0.02)  # each piece is accepted, but slowly

    client_end, server_end = socket.socketpair()

    def connect(*args: object, **kwargs: object) -> httpcore2.NetworkStream:
        return SlowUpload(client_end)

    monkeypatch.setattr("httpcore2.SyncBackend.connect_tcp", connect)
    deadline = Deadline(RunTimer(limit_ms=200, hard_cap_ms=200).remaining_ms)
    started = time.perf_counter()
    with (
        server_end,
        httpx2.Client(transport=DeadlineTransport(deadline), timeout=60) as client,
        pytest.raises(httpx2.WriteTimeout),
    ):
        client.post(BASE, content=b"x" * 3_000_000)
    assert time.perf_counter() - started < 1.5


def test_a_call_closes_its_transport() -> None:
    closed: list[bool] = []

    class Closing(httpx2.MockTransport):
        def close(self) -> None:
            closed.append(True)

    deadline = Deadline(RunTimer(limit_ms=1000, hard_cap_ms=1000).remaining_ms)
    mock = Closing(lambda request: httpx2.Response(200))
    with httpx2.Client(transport=call_transport(deadline, mock)) as client:
        assert deadline.reply_status is None
        client.get(BASE)
        assert deadline.reply_status == 200
        assert closed == []
    assert closed == [True]


def test_a_worker_check_reports_a_reply_that_never_came(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(f"ANTHROPIC_API_KEY={KEY}\n", encoding="utf-8")
    clock = SkippingClock()
    monkeypatch.setattr("gonzago.worker_check.SystemClock", lambda: clock)

    def wait(request: httpx2.Request) -> httpx2.Response:
        clock.skipped += request.extensions["timeout"]["read"]
        raise httpx2.ReadTimeout("no reply", request=request)

    summary = check_worker(live=True, transport=httpx2.MockTransport(wait))

    assert "Stop: budget; limit: wall_time_ms; task passed: False" in summary
