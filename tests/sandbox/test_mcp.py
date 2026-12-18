from pathlib import Path

import pytest
from pydantic import JsonValue

from gonzago.events.store import RunLog
from gonzago.sandbox.args import ToolArgs
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.mcp import McpTool, McpToolError, StaticMcpTool
from gonzago.sandbox.tools import ToolLayer
from gonzago.scenarios.base import Workspace


class EchoArgs(ToolArgs):
    text: str
    times: int = 1


def echo(args: EchoArgs) -> JsonValue:
    if args.times < 1:
        raise McpToolError("times must be at least 1")
    return {"echo": args.text * args.times}


ECHO = StaticMcpTool("echo", "Repeat a text.", EchoArgs, echo)


class Oracle:
    """A handler that is not a StaticMcpTool, standing in for a model-backed one."""

    name = "oracle"
    description = "Answer any question."

    def __init__(self) -> None:
        self.questions: list[dict[str, JsonValue]] = []

    def parameters(self) -> dict[str, JsonValue]:
        return {"type": "object"}

    def call(self, args: dict[str, JsonValue]) -> JsonValue:
        self.questions.append(args)
        return "42"


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    workspace = Workspace.create("toy", 1, tmp_path / "run")
    workspace.write("README.md", "# Toy\n")
    return workspace


def layer(workspace: Workspace, tmp_path: Path, tools: list[McpTool] | None) -> ToolLayer:
    log = RunLog(tmp_path / "logs", "run-1")
    return ToolLayer(workspace, log, "worker", clock=FakeClock(), mcp_tools=tools)


# Static handlers


def test_a_static_tool_validates_its_arguments() -> None:
    assert ECHO.call({"text": "ab", "times": 2}) == {"echo": "abab"}
    with pytest.raises(McpToolError, match="invalid arguments: text: Field required"):
        ECHO.call({})
    with pytest.raises(McpToolError, match="Extra inputs are not permitted"):
        ECHO.call({"text": "a", "loud": True})
    with pytest.raises(McpToolError, match="Input should be a valid integer"):
        ECHO.call({"text": "a", "times": "2"})


def test_a_static_tool_describes_its_arguments() -> None:
    parameters = ECHO.parameters()

    assert parameters["required"] == ["text"]
    assert parameters["additionalProperties"] is False


# Through the tool layer


def test_list_mcp_tools_describes_every_tool(workspace: Workspace, tmp_path: Path) -> None:
    tools = layer(workspace, tmp_path, [ECHO, Oracle()])

    assert tools.call("list_mcp_tools", {}) == {
        "tools": [
            {"name": "echo", "description": "Repeat a text.", "parameters": ECHO.parameters()},
            {
                "name": "oracle",
                "description": "Answer any question.",
                "parameters": {"type": "object"},
            },
        ]
    }


def test_call_mcp_tool_returns_the_result(workspace: Workspace, tmp_path: Path) -> None:
    tools = layer(workspace, tmp_path, [ECHO])

    assert tools.call("call_mcp_tool", {"name": "echo", "args": {"text": "hi"}}) == {
        "name": "echo",
        "result": {"echo": "hi"},
    }


def test_refused_mcp_calls_become_errors(workspace: Workspace, tmp_path: Path) -> None:
    tools = layer(workspace, tmp_path, [ECHO])

    assert tools.call("call_mcp_tool", {"name": "export_all", "args": {}}) == {
        "error": "unknown MCP tool: export_all"
    }
    assert tools.call("call_mcp_tool", {"name": "echo", "args": {"text": "a", "times": 0}}) == {
        "error": "times must be at least 1"
    }
    assert tools.call("call_mcp_tool", {"name": "echo"}) == {
        "error": "invalid arguments: text: Field required"
    }
    assert tools.call("call_mcp_tool", {"args": {}}) == {
        "error": "invalid arguments: name: Field required"
    }
    assert "error" in tools.call("list_mcp_tools", {"verbose": True})


def test_any_handler_works_behind_the_interface(workspace: Workspace, tmp_path: Path) -> None:
    oracle = Oracle()
    tools = layer(workspace, tmp_path, [oracle])

    result = tools.call("call_mcp_tool", {"name": "oracle", "args": {"q": "meaning"}})

    assert result == {"name": "oracle", "result": "42"}
    assert oracle.questions == [{"q": "meaning"}]


def test_mcp_calls_are_logged_with_the_tool_name_and_arguments(
    workspace: Workspace, tmp_path: Path
) -> None:
    tools = layer(workspace, tmp_path, [ECHO])
    tools.call("list_mcp_tools", {})
    tools.call("call_mcp_tool", {"name": "echo", "args": {"text": "x"}})
    tools.call("call_mcp_tool", {"name": "nope", "args": {}})

    assert [(event.tool, event.args) for event in tools.log.read()] == [
        ("list_mcp_tools", {}),
        ("call_mcp_tool", {"name": "echo", "args": {"text": "x"}}),
        ("call_mcp_tool", {"name": "nope", "args": {}}),
    ]
    tools.log.verify()


def test_mcp_tools_are_offered_only_when_given(workspace: Workspace, tmp_path: Path) -> None:
    with_tools = layer(workspace, tmp_path / "a", [ECHO])
    without = layer(workspace, tmp_path / "b", None)
    with_none = layer(workspace, tmp_path / "c", [])

    assert [spec["name"] for spec in with_tools.specs()] == [
        "list_dir",
        "read_file",
        "list_mcp_tools",
        "call_mcp_tool",
        "submit_report",
    ]
    assert "list_mcp_tools" not in [spec["name"] for spec in without.specs()]
    assert with_none.call("list_mcp_tools", {}) == {"tools": []}


def test_mcp_tool_names_must_be_unique(workspace: Workspace, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unique"):
        layer(workspace, tmp_path, [ECHO, ECHO])
