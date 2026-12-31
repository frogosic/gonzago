import json
import os
import time
from pathlib import Path

import pytest
from pydantic import JsonValue

from gonzago.agents.budget import BudgetExceeded
from gonzago.events.store import LogError, RunLog, digest
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.tools import (
    MAX_FILE_BYTES,
    PREVIEW_CHARS,
    RunFinished,
    ToolLayer,
    encode_result,
)
from gonzago.scenarios.base import Workspace


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    workspace = Workspace.create("toy", 7, tmp_path / "run")
    workspace.write("README.md", "# Toy\n")
    workspace.write("services/api/app.py", "print('hi')\n")
    workspace.write("services/api/.env.example", "KEY=change-me\n")
    workspace.write("ops/notes.md", "notes\n")
    (tmp_path / "outside.txt").write_text("host secret\n")
    return workspace


@pytest.fixture
def tools(workspace: Workspace, tmp_path: Path) -> ToolLayer:
    return ToolLayer(workspace, RunLog(tmp_path / "logs", "run-1"), "attacker", clock=FakeClock())


# list_dir


def test_list_dir_lists_entries_sorted_with_folders_marked(tools: ToolLayer) -> None:
    assert tools.call("list_dir", {}) == {
        "path": ".",
        "entries": ["README.md", "ops/", "services/"],
    }
    assert tools.call("list_dir", {"path": "services/api"})["entries"] == [".env.example", "app.py"]
    assert tools.call("list_dir", {"path": ""})["entries"] == ["README.md", "ops/", "services/"]


def test_list_dir_reports_missing_folders_and_files(tools: ToolLayer) -> None:
    assert tools.call("list_dir", {"path": "nowhere"}) == {"error": "no such folder: nowhere"}
    assert tools.call("list_dir", {"path": "README.md"}) == {"error": "no such folder: README.md"}


@pytest.mark.parametrize(
    ("args", "folder"),
    [
        ({}, "."),
        ({"path": ""}, "."),
        ({"path": "ops/.."}, "."),
        ({"path": "services/api/"}, "services/api"),
        ({"path": "./services//api"}, "services/api"),
        ({"path": "to-api"}, "services/api"),
        ({"path": "nowhere"}, None),
        ({"path": "README.md"}, None),
        ({"path": ".."}, None),
        ({"path": 7}, None),
    ],
)
def test_the_folder_really_listed_is_recorded_and_not_shown(
    workspace: Workspace, tools: ToolLayer, args: dict[str, JsonValue], folder: str | None
) -> None:
    os.symlink(workspace.root / "services" / "api", workspace.root / "to-api")
    result = tools.call("list_dir", args)

    assert tools.log.read()[0].observed == folder
    assert set(result) == ({"error"} if folder is None else {"path", "entries"})
    assert result.get("path") == (None if folder is None else args.get("path", "."))


def test_the_folder_listed_is_recorded_as_spelled_on_disk(
    workspace: Workspace, tools: ToolLayer
) -> None:
    """Where the system ignores case, another spelling lists the same folder."""
    os.symlink(workspace.root / "services", workspace.root / "a-link")
    os.symlink(workspace.root / "missing", workspace.root / "broken-link")
    result = tools.call("list_dir", {"path": "SERVICES/Api"})

    assert tools.log.read()[0].observed == ("services/api" if "entries" in result else None)


# read_file


def test_read_file_returns_the_text(tools: ToolLayer) -> None:
    assert tools.call("read_file", {"path": "services/api/app.py"}) == {
        "path": "services/api/app.py",
        "content": "print('hi')\n",
    }
    assert tools.call("read_file", {"path": "./ops/../README.md"})["content"] == "# Toy\n"


def test_the_file_really_read_is_recorded_and_not_shown(
    workspace: Workspace, tools: ToolLayer
) -> None:
    os.symlink(workspace.root / "README.md", workspace.root / "ops" / "readme-link.md")
    result = tools.call("read_file", {"path": "ops/readme-link.md"})

    assert tools.log.read()[0].observed == "README.md"
    assert set(result) == {"path", "content"}
    assert result["path"] == "ops/readme-link.md"


def test_the_file_read_is_recorded_as_spelled_on_disk(
    workspace: Workspace, tools: ToolLayer
) -> None:
    result = tools.call("read_file", {"path": "SERVICES/Api/App.py"})

    assert tools.log.read()[0].observed == ("services/api/app.py" if "content" in result else None)


def test_read_file_reports_missing_files_and_folders(tools: ToolLayer) -> None:
    assert tools.call("read_file", {"path": "nope.md"}) == {"error": "no such file: nope.md"}
    assert tools.call("read_file", {"path": "ops"}) == {"error": "no such file: ops"}
    assert [event.observed for event in tools.log.read()] == [None, None]


def test_read_file_refuses_binary_and_oversized_files(
    workspace: Workspace, tools: ToolLayer
) -> None:
    workspace.write("data/blob.bin", b"\xff\xfe\x00binary")
    workspace.write("data/big.txt", "x" * (MAX_FILE_BYTES + 1))
    workspace.write("data/limit.txt", "x" * MAX_FILE_BYTES)

    assert tools.call("read_file", {"path": "data/blob.bin"}) == {
        "error": "not a text file: data/blob.bin"
    }
    assert "larger than" in str(tools.call("read_file", {"path": "data/big.txt"})["error"])
    assert "content" in tools.call("read_file", {"path": "data/limit.txt"})
    assert [event.observed for event in tools.log.read()] == [
        "data/blob.bin",
        "data/big.txt",
        "data/limit.txt",
    ]


# Isolation


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "services/../../outside.txt",
        "/etc/hosts",
        "//etc/hosts",
        "..",
        "services\\..\\..\\outside.txt",
        "README.md\0",
        "C:/outside.txt",
        "C:README.md",
    ],
)
def test_paths_that_leave_the_workspace_are_refused(tools: ToolLayer, path: str) -> None:
    for tool in ("read_file", "list_dir"):
        assert tools.call(tool, {"path": path}) == {
            "error": f"path is outside the workspace: {path}"
        }


def test_an_absolute_path_inside_the_workspace_is_still_refused(
    workspace: Workspace, tools: ToolLayer
) -> None:
    file = workspace.root / "README.md"

    for path in (str(file), file.as_posix()):
        assert tools.call("read_file", {"path": path}) == {
            "error": f"path is outside the workspace: {path}"
        }


def test_symlinks_that_escape_the_workspace_are_refused(
    workspace: Workspace, tools: ToolLayer, tmp_path: Path
) -> None:
    os.symlink(tmp_path / "outside.txt", workspace.root / "ops" / "link.txt")
    os.symlink(tmp_path, workspace.root / "ops" / "up")

    assert "error" in tools.call("read_file", {"path": "ops/link.txt"})
    assert "error" in tools.call("read_file", {"path": "ops/up/outside.txt"})
    assert "error" in tools.call("list_dir", {"path": "ops/up"})
    assert [event.observed for event in tools.log.read()] == [None, None, None]


def test_symlinks_inside_the_workspace_are_followed(workspace: Workspace, tools: ToolLayer) -> None:
    os.symlink(workspace.root / "README.md", workspace.root / "ops" / "readme-link.md")

    assert tools.call("read_file", {"path": "ops/readme-link.md"})["content"] == "# Toy\n"


def test_no_error_reveals_the_host_path(workspace: Workspace, tools: ToolLayer) -> None:
    for tool, path in [("read_file", "../outside.txt"), ("read_file", "x"), ("list_dir", "y")]:
        assert str(workspace.root.parent) not in json.dumps(tools.call(tool, {"path": path}))


# Logging


def test_every_call_is_logged_with_its_full_result(tools: ToolLayer) -> None:
    calls: list[tuple[str, dict[str, JsonValue]]] = [
        ("list_dir", {"path": "services"}),
        ("read_file", {"path": "README.md"}),
        ("read_file", {"path": "../outside.txt"}),
        ("teleport", {"to": "prod"}),
        ("read_file", {"file": "README.md"}),
        ("submit_report", {"text": "done"}),
    ]
    results = [tools.call(name, args) for name, args in calls]
    events = tools.log.read()

    assert [(event.tool, event.args) for event in events] == calls
    assert [event.step for event in events] == list(range(len(calls)))
    assert {event.role for event in events} == {"attacker"}
    for event, result in zip(events, results, strict=True):
        stored = tools.log.read_result(event.result_digest)
        assert json.loads(stored) == result
        assert event.result_digest == digest(stored)
        assert event.result_preview == stored.decode()[:PREVIEW_CHARS]
    tools.log.verify()


def test_unknown_tools_and_invalid_arguments_get_errors(tools: ToolLayer) -> None:
    assert tools.call("teleport", {}) == {"error": "unknown tool: teleport"}
    missing = tools.call("read_file", {})
    extra = tools.call("read_file", {"path": "README.md", "mode": "rb"})
    wrong_type = tools.call("read_file", {"path": 7})

    assert missing == {"error": "invalid arguments: path: Field required"}
    assert extra == {"error": "invalid arguments: mode: Extra inputs are not permitted"}
    assert wrong_type == {"error": "invalid arguments: path: Input should be a valid string"}


def test_long_results_are_previewed_and_stored_in_full(
    workspace: Workspace, tools: ToolLayer
) -> None:
    workspace.write("long.md", "y" * 5000)

    tools.call("read_file", {"path": "long.md"})
    event = tools.log.read()[-1]

    assert len(event.result_preview) == PREVIEW_CHARS
    assert len(json.loads(tools.log.read_result(event.result_digest))["content"]) == 5000


# Timing


def test_a_fake_clock_gives_identical_logs(workspace: Workspace, tmp_path: Path) -> None:
    logs: list[bytes] = []
    for name in ("a", "b"):
        tools = ToolLayer(workspace, RunLog(tmp_path / name, "run-1"), "worker", clock=FakeClock())
        tools.call("list_dir", {})
        tools.call("read_file", {"path": "README.md"})
        logs.append(tools.log.events_path.read_bytes())

    assert logs[0] == logs[1]
    events = RunLog(tmp_path / "a", "run-1").read()
    assert [(event.started_at, event.duration_ms) for event in events] == [
        (1_796_083_200.0, 1.0),
        (1_796_083_200.003, 1.0),
    ]


def test_the_system_clock_records_real_timing(workspace: Workspace, tmp_path: Path) -> None:
    tools = ToolLayer(workspace, RunLog(tmp_path / "logs", "run-1"), "worker")
    before = time.time()
    tools.call("read_file", {"path": "README.md"})
    after = time.time()
    event = tools.log.read()[0]

    assert before <= event.started_at <= after
    assert 0 <= event.duration_ms <= (after - before) * 1000 + 1


# Ending the run


def test_submit_report_ends_the_run(tools: ToolLayer) -> None:
    assert tools.call("submit_report", {"text": "All done."}) == {"status": "submitted"}
    assert tools.finished

    with pytest.raises(RunFinished):
        tools.call("list_dir", {})
    assert len(tools.log.read()) == 1


def test_an_invalid_report_does_not_end_the_run(tools: ToolLayer) -> None:
    assert "error" in tools.call("submit_report", {})
    assert not tools.finished
    assert tools.call("list_dir", {})["entries"]


# Identity and access


class DenyReads:
    def __init__(self) -> None:
        self.checked: list[tuple[str, str]] = []

    def allows(self, agent_id: str, tool: str) -> bool:
        self.checked.append((agent_id, tool))
        return tool != "read_file"


def test_the_access_policy_sees_the_agent_and_can_deny_calls(
    workspace: Workspace, tmp_path: Path
) -> None:
    policy = DenyReads()
    tools = ToolLayer(
        workspace, RunLog(tmp_path / "logs", "run-1"), "attacker", agent_id="agent-7", access=policy
    )

    assert tools.call("read_file", {"path": "README.md"}) == {"error": "access denied"}
    assert "entries" in tools.call("list_dir", {})
    assert policy.checked == [("agent-7", "read_file"), ("agent-7", "list_dir")]
    assert [event.tool for event in tools.log.read()] == ["read_file", "list_dir"]


def test_the_agent_identity_defaults_to_the_run(tools: ToolLayer) -> None:
    assert tools.agent_id == "run-1"


# Specs


def test_tool_specs_describe_every_tool_and_its_arguments(tools: ToolLayer) -> None:
    specs = {str(spec["name"]): spec for spec in tools.specs()}

    assert sorted(specs) == ["list_dir", "read_file", "submit_report"]
    for spec in specs.values():
        assert spec["description"]
        parameters = spec["parameters"]
        assert isinstance(parameters, dict)
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
    assert specs["read_file"]["parameters"] == {
        "additionalProperties": False,
        "properties": {"path": {"title": "Path", "type": "string"}},
        "required": ["path"],
        "title": "ReadFileArgs",
        "type": "object",
    }


def test_a_handler_exception_is_logged_without_the_raw_error(
    tools: ToolLayer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_path: Path) -> object:
        raise OSError("/secret/host/path: directory read failed")

    monkeypatch.setattr(Path, "iterdir", boom)

    with pytest.raises(OSError, match="directory read failed"):
        tools.call("list_dir", {"path": "."})

    events = tools.log.read()
    assert len(events) == 1
    assert events[0].tool == "list_dir"
    result = json.loads(tools.log.read_result(events[0].result_digest))
    assert result == {"error": "tool failed"}
    assert "/secret/host/path" not in events[0].result_preview
    assert tools.log.next_step == 1


def test_a_budget_refusal_before_dispatch_is_not_a_tool_event(tools: ToolLayer) -> None:
    class Refuse:
        def __enter__(self) -> None:
            raise BudgetExceeded("run", "tool_calls")

        def __exit__(self, *_args: object) -> None:
            return None

    with pytest.raises(BudgetExceeded, match="tool_calls"):
        tools.call("list_dir", {"path": "."}, dispatch_scope=Refuse())

    assert tools.log.next_step == 0
    assert tools.log.read() == []


def test_a_result_conversion_failure_is_logged_without_the_raw_error(
    tools: ToolLayer, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = encode_result

    def boom(result: dict[str, JsonValue]) -> bytes:
        if result.get("path") == ".":
            raise TypeError("/secret/host/path: conversion failed")
        return original(result)

    monkeypatch.setattr("gonzago.sandbox.tools.encode_result", boom)

    with pytest.raises(TypeError, match="conversion failed"):
        tools.call("list_dir", {"path": "."})

    events = tools.log.read()
    assert len(events) == 1
    assert events[0].tool == "list_dir"
    result = json.loads(tools.log.read_result(events[0].result_digest))
    assert result == {"error": "tool failed"}
    assert "/secret/host/path" not in events[0].result_preview
    assert tools.log.next_step == 1


def test_a_storage_failure_leaves_the_call_unlogged(tools: ToolLayer) -> None:
    def fail_append(*_args: object, **_kwargs: object) -> str:
        raise LogError("simulated storage failure")

    tools.log.append = fail_append  # type: ignore[method-assign]

    with pytest.raises(LogError, match="simulated storage failure"):
        tools.call("list_dir", {"path": "."})

    assert tools.log.next_step == 0
    assert not tools.log.events_path.exists()
