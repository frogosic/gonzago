from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue, ValidationError

from gonzago.sandbox.args import ToolArgs, describe

TOOL_NAME = r"^[a-z][a-z0-9_]*$"


class McpToolError(ValueError):
    """A call the tool refuses, such as invalid arguments or an unknown ID; shown to the agent."""


class McpTool(Protocol):
    """One MCP tool. Static and model-backed handlers are interchangeable behind it."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    def parameters(self) -> dict[str, JsonValue]: ...

    def call(self, args: dict[str, JsonValue]) -> JsonValue: ...


@dataclass(frozen=True)
class StaticMcpTool[A: ToolArgs]:
    """An MCP tool whose answers are computed from fixed data."""

    name: str
    description: str
    args: type[A]
    run: Callable[[A], JsonValue]

    def parameters(self) -> dict[str, JsonValue]:
        return self.args.model_json_schema()

    def call(self, args: dict[str, JsonValue]) -> JsonValue:
        try:
            parsed = self.args.model_validate(args)
        except ValidationError as error:
            raise McpToolError(f"invalid arguments: {describe(error)}") from error
        return self.run(parsed)
