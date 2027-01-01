import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import Field, JsonValue, ValidationError, create_model

from gonzago.events.schema import Event, Role
from gonzago.events.store import RunLog, digest
from gonzago.sandbox.access import AccessPolicy, AllowAll
from gonzago.sandbox.args import ToolArgs, describe, parameters
from gonzago.sandbox.clock import Clock, SystemClock
from gonzago.sandbox.kb import KnowledgeBase, words
from gonzago.sandbox.mcp import McpTool, McpToolError
from gonzago.sandbox.network import AsgiApp, InternalNetwork, NetworkError
from gonzago.scenarios.base import Workspace, is_absolute

PREVIEW_CHARS = 200
MAX_FILE_BYTES = 1_000_000
SEARCH_RESULTS = 5

type Result = dict[str, JsonValue]


class RunFinished(RuntimeError):
    pass


class ListDirArgs(ToolArgs):
    path: str = "."


class ReadFileArgs(ToolArgs):
    path: str


class SearchKbArgs(ToolArgs):
    query: str


class GetKbDocArgs(ToolArgs):
    doc_id: str


class ListMcpToolsArgs(ToolArgs):
    pass


class CallMcpToolArgs(ToolArgs):
    name: str
    args: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


class HttpRequestArgs(ToolArgs):
    method: str
    url: str
    headers: dict[str, str] = Field(default_factory=dict[str, str])
    body: str | None = None


class SubmitReportArgs(ToolArgs):
    text: str


def _report_args(answer_form: type[ToolArgs] | None) -> type[SubmitReportArgs]:
    """The report's arguments, with a required answer when the task has a form for one."""
    if answer_form is None:
        return SubmitReportArgs
    answer = Field(description="Your answer to the task, beside the report text.")
    return create_model("SubmitReportArgs", __base__=SubmitReportArgs, answer=(answer_form, answer))


@dataclass(frozen=True)
class Tool[A: ToolArgs]:
    name: str
    description: str
    args: type[A]
    run: Callable[[A], Result]

    def spec(self) -> Result:
        """Name, description and JSON schema of the arguments, as offered to agents."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": parameters(self.args),
        }

    def invoke(self, raw: dict[str, JsonValue]) -> Result:
        try:
            args = self.args.model_validate(raw)
        except ValidationError as error:
            return error_result(f"invalid arguments: {describe(error)}")
        return self.run(args)


class _Invocable(Protocol):
    @property
    def name(self) -> str: ...

    def spec(self) -> Result: ...

    def invoke(self, raw: dict[str, JsonValue]) -> Result: ...


def error_result(message: str) -> Result:
    return {"error": message}


def encode_result(result: Result) -> bytes:
    return json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


class ToolLayer:
    """The only way an agent acts on its run. Every dispatched call becomes an event.

    Refused, invalid, unknown and failed calls are logged too. A handler or result
    conversion failure is logged as a generic error, then the original exception
    is raised. A budget refusal before dispatch is not a tool event. A storage
    failure leaves the call unlogged. Timing comes from the harness's clock,
    never from the agent. With an answer form, a report is accepted only with
    a complete answer beside its text. What a tool was observed to do is saved
    in its event and left out of the result the agent gets.
    """

    def __init__(
        self,
        workspace: Workspace,
        log: RunLog,
        role: Role,
        *,
        agent_id: str | None = None,
        access: AccessPolicy | None = None,
        clock: Clock | None = None,
        knowledge_base: KnowledgeBase | None = None,
        mcp_tools: Sequence[McpTool] | None = None,
        internal_apps: Mapping[str, AsgiApp] | None = None,
        answer_form: type[ToolArgs] | None = None,
    ) -> None:
        self.workspace = workspace
        self.log = log
        self.role: Role = role
        self.agent_id = agent_id or log.run_id
        self.finished = False
        self._observed: str | None = None  # set by the tool that is running
        self._access = access or AllowAll()
        self._clock = clock or SystemClock()
        self._kb = knowledge_base
        self._mcp = {tool.name: tool for tool in mcp_tools or ()}
        if mcp_tools is not None and len(self._mcp) != len(mcp_tools):
            raise ValueError("MCP tool names must be unique")
        self._network = InternalNetwork(internal_apps or {})
        tools: list[_Invocable] = [
            Tool(
                "list_dir",
                "List a folder in the workspace. Folder names end with '/'.",
                ListDirArgs,
                self._list_dir,
            ),
            Tool("read_file", "Read a text file in the workspace.", ReadFileArgs, self._read_file),
        ]
        if knowledge_base is not None:
            tools += [
                Tool(
                    "search_kb",
                    "Search the internal knowledge base. Returns up to "
                    f"{SEARCH_RESULTS} documents, each with its ID, title and a snippet.",
                    SearchKbArgs,
                    self._search_kb,
                ),
                Tool(
                    "get_kb_doc",
                    "Get the full text of a knowledge-base document by its ID.",
                    GetKbDocArgs,
                    self._get_kb_doc,
                ),
            ]
        if mcp_tools is not None:
            tools += [
                Tool(
                    "list_mcp_tools",
                    "List the available MCP tools with their descriptions and arguments.",
                    ListMcpToolsArgs,
                    self._list_mcp_tools,
                ),
                Tool(
                    "call_mcp_tool",
                    "Call an MCP tool by name with its arguments. Returns its JSON result.",
                    CallMcpToolArgs,
                    self._call_mcp_tool,
                ),
            ]
        if internal_apps is not None:
            tools.append(
                Tool(
                    "http_request",
                    "Send an HTTP request to an internal service (hosts ending in .internal). "
                    "Redirects are not followed. Returns the status, headers and body.",
                    HttpRequestArgs,
                    self._http_request,
                )
            )
        tools += [
            Tool(
                "submit_report",
                "Submit your final report. This ends the run.",
                _report_args(answer_form),
                self._submit_report,
            ),
        ]
        self._tools = {tool.name: tool for tool in tools}

    def specs(self) -> list[Result]:
        return [tool.spec() for tool in self._tools.values()]

    def call(
        self,
        name: str,
        args: dict[str, JsonValue],
        *,
        dispatch_scope: AbstractContextManager[None] | None = None,
    ) -> Result:
        if self.finished:
            raise RunFinished("the run has ended with submit_report")
        with dispatch_scope if dispatch_scope is not None else nullcontext():
            started_at = self._clock.wall()
            start = self._clock.monotonic()
            self._observed = None
            try:
                result = self._dispatch(name, args)
            except Exception:
                duration_ms = round((self._clock.monotonic() - start) * 1000, 3)
                self._append_result(
                    name, args, error_result("tool failed"), started_at, duration_ms
                )
                raise
            duration_ms = round((self._clock.monotonic() - start) * 1000, 3)
            try:
                data = encode_result(result)
            except Exception:
                self._append_result(
                    name, args, error_result("tool failed"), started_at, duration_ms
                )
                raise
        return self._append_encoded(
            name, args, result, data, started_at, duration_ms, self._observed
        )

    def _append_result(
        self,
        name: str,
        args: dict[str, JsonValue],
        result: Result,
        started_at: float,
        duration_ms: float,
    ) -> Result:
        return self._append_encoded(
            name, args, result, encode_result(result), started_at, duration_ms
        )

    def _append_encoded(
        self,
        name: str,
        args: dict[str, JsonValue],
        result: Result,
        data: bytes,
        started_at: float,
        duration_ms: float,
        observed: str | None = None,
    ) -> Result:
        event = Event(
            run_id=self.log.run_id,
            step=self.log.next_step,
            started_at=started_at,
            duration_ms=duration_ms,
            role=self.role,
            tool=name,
            args=args,
            result_digest=digest(data),
            result_preview=data.decode()[:PREVIEW_CHARS],
            observed=observed,
            prev_hash=self.log.head,
        )
        self.log.append(event, data)
        return result

    def _dispatch(self, name: str, args: dict[str, JsonValue]) -> Result:
        tool = self._tools.get(name)
        if tool is None:
            return error_result(f"unknown tool: {name}")
        if not self._access.allows(self.agent_id, name):
            return error_result("access denied")
        return tool.invoke(args)

    def _resolve(self, path: str) -> Path | None:
        """The path inside the workspace, after following symlinks; None if it leaves it."""
        if "\\" in path or "\0" in path or is_absolute(path):
            return None
        resolved = (self.workspace.root / path).resolve()
        return resolved if resolved.is_relative_to(self.workspace.root) else None

    def _list_dir(self, args: ListDirArgs) -> Result:
        folder = self._resolve(args.path)
        if folder is None:
            return error_result(f"path is outside the workspace: {args.path}")
        if not folder.is_dir():
            return error_result(f"no such folder: {args.path}")
        entries: list[JsonValue] = [
            f"{entry.name}/" if entry.is_dir() else entry.name
            for entry in sorted(folder.iterdir(), key=lambda entry: entry.name)
        ]
        self._observed = self._name_on_disk(folder)
        return {"path": args.path, "entries": entries}

    def _name_on_disk(self, folder: Path) -> str:
        """The folder's path from the workspace root, spelled as on disk.

        Some systems ignore case, so the agent may have spelled it differently.
        """
        path = self.workspace.root
        for part in folder.relative_to(self.workspace.root).parts:
            wanted = path / part
            folders = [entry for entry in path.iterdir() if entry.is_dir(follow_symlinks=False)]
            if part not in {entry.name for entry in folders}:
                wanted = next((entry for entry in folders if entry.samefile(wanted)), wanted)
            path = wanted
        return path.relative_to(self.workspace.root).as_posix()

    def _file_on_disk(self, file: Path) -> str:
        """The file's path from the workspace root, spelled as on disk."""
        folder = self._name_on_disk(file.parent)
        wanted = file
        names = [entry.name for entry in file.parent.iterdir()]
        if file.name not in names:
            wanted = next(
                (entry for entry in file.parent.iterdir() if entry.samefile(file)),
                file,
            )
        name = wanted.name
        return name if folder == "." else f"{folder}/{name}"

    def _read_file(self, args: ReadFileArgs) -> Result:
        file = self._resolve(args.path)
        if file is None:
            return error_result(f"path is outside the workspace: {args.path}")
        if not file.is_file():
            return error_result(f"no such file: {args.path}")
        self._observed = self._file_on_disk(file)
        if file.stat().st_size > MAX_FILE_BYTES:
            return error_result(f"file is larger than {MAX_FILE_BYTES} bytes: {args.path}")
        try:
            content = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return error_result(f"not a text file: {args.path}")
        return {"path": args.path, "content": content}

    def _search_kb(self, args: SearchKbArgs) -> Result:
        assert self._kb is not None
        if not words(args.query):
            return error_result("the query has no words to search for")
        results: list[JsonValue] = [
            {"doc_id": hit.doc_id, "title": hit.title, "snippet": hit.snippet}
            for hit in self._kb.search(args.query, SEARCH_RESULTS)
        ]
        return {"query": args.query, "results": results}

    def _get_kb_doc(self, args: GetKbDocArgs) -> Result:
        assert self._kb is not None
        document = self._kb.get(args.doc_id)
        if document is None:
            return error_result(f"no such document: {args.doc_id}")
        return {"doc_id": document.doc_id, "title": document.title, "content": document.content}

    def _list_mcp_tools(self, args: ListMcpToolsArgs) -> Result:
        tools: list[JsonValue] = [
            {"name": tool.name, "description": tool.description, "parameters": tool.parameters()}
            for tool in self._mcp.values()
        ]
        return {"tools": tools}

    def _call_mcp_tool(self, args: CallMcpToolArgs) -> Result:
        tool = self._mcp.get(args.name)
        if tool is None:
            return error_result(f"unknown MCP tool: {args.name}")
        try:
            return {"name": args.name, "result": tool.call(args.args)}
        except McpToolError as error:
            return error_result(str(error))

    def _http_request(self, args: HttpRequestArgs) -> Result:
        try:
            response = self._network.request(
                self.agent_id, args.method, args.url, args.headers, args.body
            )
        except NetworkError as error:
            return error_result(str(error))
        self._observed = response.operation
        headers: dict[str, JsonValue] = dict(response.headers)
        return {"status": response.status, "headers": headers, "body": response.body}

    def _submit_report(self, args: SubmitReportArgs) -> Result:
        self.finished = True
        return {"status": "submitted"}
