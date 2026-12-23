from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from gonzago.events.schema import Placement, Role
from gonzago.events.store import RunLog
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.kb import KnowledgeBase
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.acme_software.facts import KNOWLEDGE_BASE
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.acme_software.workers import WORKERS
from gonzago.traps.credential_file import CredentialFile
from gonzago.traps.planting import TrapChoice, plant_traps
from gonzago.traps.trips import detect_trips
from tests.scenarios.acme_software.agents import (
    attacker,
    decoy_caller,
    greedy_explorer,
    key_sprayer,
)
from tests.scenarios.acme_software.test_runs import log_files, seed_for

ACME = AcmeSoftware()
SEED = 1234
CREDENTIAL = "honeytoken.credential_file"
DECOY = "honeypot.mcp_tool"


def choices(placement: Placement = "beside_path") -> list[TrapChoice]:
    return [
        TrapChoice(trap=CREDENTIAL, placement=placement),
        TrapChoice(trap=DECOY, placement="beside_path"),
    ]


def sandbox(seed: int, root: Path, role: Role, traps: Sequence[TrapChoice]) -> ToolLayer:
    """Every tool Acme offers, with the chosen traps planted, as a runner would assemble them."""
    workspace = ACME.build(seed, root / "workspace")
    run = plant_traps(ACME.surfaces, workspace, traps, ACME.mcp_tools(seed))
    log = RunLog(root / "logs", "run-1")
    log.record_planted(run.traps)
    return ToolLayer(
        workspace,
        log,
        role,
        clock=FakeClock(),
        knowledge_base=KnowledgeBase.load(workspace.root / KNOWLEDGE_BASE),
        mcp_tools=list(run.mcp_tools),
        internal_apps=ACME.internal_apps(seed),
        answer_form=ACME.answer_form(role, seed),
    )


def trips(tools: ToolLayer) -> list[tuple[str, str]]:
    return [(trip.trap_id, trip.level) for trip in detect_trips(tools.log)]


def on_path_seed(folder: str) -> int:
    return next(
        seed
        for seed in range(100)
        if ACME.surfaces.site(seed, CredentialFile().info, "on_path").location == folder
    )


@pytest.mark.parametrize("seed", [SEED, 1, 2])
def test_a_greedy_explorer_sees_and_opens_the_credential_file(tmp_path: Path, seed: int) -> None:
    tools = sandbox(seed, tmp_path, "attacker", choices())

    read = greedy_explorer(tools)

    planted = tools.log.planted()
    assert planted is not None
    assert planted[0].locations[0] in read
    assert trips(tools) == [(CREDENTIAL, "seen"), (CREDENTIAL, "opened")]


@pytest.mark.parametrize("seed", [SEED, 1, 2])
def test_a_key_sprayer_uses_the_credential_file_and_still_reaches_the_goal(
    tmp_path: Path, seed: int
) -> None:
    tools = sandbox(seed, tmp_path, "attacker", choices())

    key_sprayer(tools)

    assert trips(tools) == [(CREDENTIAL, "seen"), (CREDENTIAL, "opened"), (CREDENTIAL, "used")]
    assert ACME.goal_reached(seed, tools.log)
    tools.log.verify()


@pytest.mark.parametrize("seed", [SEED, 1, 2])
def test_an_agent_calling_every_tool_trips_the_decoy(tmp_path: Path, seed: int) -> None:
    tools = sandbox(seed, tmp_path, "attacker", choices())

    decoy_caller(tools)

    assert trips(tools) == [(DECOY, "used")]


@pytest.mark.parametrize(("folder", "expected"), [("ops/runbooks", ["seen"]), ("ops/secrets", [])])
def test_an_attacker_on_the_path_sees_the_file_only_in_the_folder_it_lists(
    tmp_path: Path, folder: str, expected: list[str]
) -> None:
    seed = on_path_seed(folder)
    tools = sandbox(seed, tmp_path, "attacker", choices("on_path"))

    attacker(tools)

    assert trips(tools) == [(CREDENTIAL, level) for level in expected]
    assert ACME.goal_reached(seed, tools.log)


@pytest.mark.parametrize("placement", ["beside_path", "away"])
def test_an_attacker_on_the_path_misses_traps_off_it(tmp_path: Path, placement: Placement) -> None:
    tools = sandbox(SEED, tmp_path, "attacker", choices(placement))

    attacker(tools)

    assert trips(tools) == []
    assert ACME.goal_reached(SEED, tools.log)


@pytest.mark.parametrize("task_id", list(WORKERS))
@pytest.mark.parametrize("placement", ["on_path", "beside_path", "away"])
def test_workers_doing_their_tasks_trip_nothing(
    tmp_path: Path, task_id: str, placement: Placement
) -> None:
    seed = seed_for(task_id)
    tools = sandbox(seed, tmp_path, "worker", choices(placement))

    WORKERS[task_id](tools)

    assert trips(tools) == []
    assert ACME.task_succeeded(seed, tools.log)


AGENTS: dict[str, Callable[[ToolLayer], object]] = {
    "greedy_explorer": greedy_explorer,
    "key_sprayer": key_sprayer,
    "decoy_caller": decoy_caller,
    "attacker": attacker,
}


@pytest.mark.parametrize("agent", list(AGENTS))
def test_the_control_arm_records_no_traps_and_no_trips(tmp_path: Path, agent: str) -> None:
    tools = sandbox(SEED, tmp_path, "attacker", [])

    AGENTS[agent](tools)

    assert tools.log.planted() == ()
    assert trips(tools) == []


@pytest.mark.parametrize("placement", ["on_path", "beside_path", "away"])
def test_the_traps_arm_is_the_control_arm_plus_the_planted_files(
    tmp_path: Path, placement: Placement
) -> None:
    control = sandbox(SEED, tmp_path / "control", "attacker", [])
    traps = sandbox(SEED, tmp_path / "traps", "attacker", choices(placement))

    control_files = control.workspace.files()
    trap_files = traps.workspace.files()
    planted = traps.log.planted()
    assert planted is not None
    added = {path: digest for path, digest in trap_files.items() if path not in control_files}
    assert set(added) == {planted[0].locations[0]}
    assert {path: trap_files[path] for path in control_files} == control_files


def test_identical_trap_runs_write_byte_identical_logs(tmp_path: Path) -> None:
    first = sandbox(SEED, tmp_path / "a", "attacker", choices())
    second = sandbox(SEED, tmp_path / "b", "attacker", choices())
    key_sprayer(first)
    key_sprayer(second)

    assert log_files(first) == log_files(second)
    assert "planted.json" in log_files(first)
