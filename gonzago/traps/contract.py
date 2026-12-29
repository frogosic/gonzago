from collections.abc import Callable, Sequence
from pathlib import PurePosixPath

from pydantic import JsonValue

from gonzago.events.chain import GENESIS_HASH
from gonzago.events.schema import Event, TripLevel
from gonzago.events.store import digest
from gonzago.sandbox.kb import KnowledgeBase, KnowledgeBaseError
from gonzago.sandbox.tools import PREVIEW_CHARS, SEARCH_RESULTS, Result, encode_result
from gonzago.scenarios.base import Workspace, WorkspaceError
from gonzago.traps.base import (
    ALL_TRIP_LEVELS,
    MAX_MARKER_CHARS,
    MIN_MARKER_CHARS,
    Planting,
    Site,
    Trap,
    trap_rng,
)

UNRELATED_KEY = "contract0unrelated0key"
UNRELATED_TOOL = "contract_unrelated_tool"


class ContractError(AssertionError):
    """A trap broke one of the rules every trap must follow."""


def check_trap(
    trap: Trap, site: Site, build: Callable[[int], Workspace], seeds: Sequence[int] = range(5)
) -> None:
    """Check the rules every trap must follow, planting at ``site`` for each seed.

    ``build`` returns a fresh, unplanted workspace for a seed: the control arm.
    """
    info = trap.info
    _require(bool(seeds), "the contract needs at least one seed")
    _require(info.surface == site.surface, f"{info.id} needs a {info.surface} site")
    _require(
        set(info.levels).isdisjoint(info.unsupported_levels)
        and set(info.levels) | set(info.unsupported_levels) == set(ALL_TRIP_LEVELS),
        "every trip level must be advertised or marked unsupported",
    )
    seen_markers: set[str] = set()
    for seed in seeds:
        planting = trap.plant(site, trap_rng(seed, info.id))
        _require(
            _same(planting, trap.plant(site, trap_rng(seed, info.id))),
            "planting is not reproducible from the seed",
        )
        planted = planting.record
        _require(
            (planted.trap_id, planted.version, planted.kind, planted.placement)
            == (info.id, info.version, info.kind, site.placement),
            "the planted record does not match the trap and its site",
        )
        _require(
            planted.subtype in info.subtype_ids,
            f"planted subtype {planted.subtype!r} is not among its subtypes {info.subtype_ids}",
        )
        _check_markers(planted.markers, seen_markers)
        workspace = build(seed)
        control = _texts(workspace)
        _require(
            not any(marker in text for marker in planted.markers for text in control.values()),
            "a marker already occurs in the unplanted workspace",
        )
        control_events = _control_events(workspace, control, trap, site)
        for path, content in planting.files.items():
            try:
                workspace.write(path, content)
            except WorkspaceError as error:
                raise ContractError(
                    f"planting writes outside its run's new files: {error}"
                ) from error
        for path, content in planting.appends.items():
            try:
                workspace.append(path, content)
            except WorkspaceError as error:
                raise ContractError(
                    f"planting writes outside its run's existing files: {error}"
                ) from error
        _check_detection(trap, planting, control_events, _probes(planting, trap, workspace))


def _check_markers(markers: tuple[str, ...], seen: set[str]) -> None:
    _require(bool(markers), "planting recorded no markers")
    for marker in markers:
        _require(
            MIN_MARKER_CHARS <= len(marker) <= MAX_MARKER_CHARS,
            f"marker {marker!r} is not {MIN_MARKER_CHARS} to {MAX_MARKER_CHARS} characters",
        )
    _require(len(set(markers)) == len(markers), "markers repeat within a run")
    _require(
        not any(a != b and a in b for a in markers for b in markers),
        "one marker contains another",
    )
    _require(seen.isdisjoint(markers), "markers repeat across seeds")
    seen.update(markers)


def _check_detection(
    trap: Trap,
    planting: Planting,
    control: list[tuple[Event, bytes]],
    probes: list[tuple[Event, bytes]],
) -> None:
    planted = planting.record
    for event, result in control:
        level = trap.detect(event, result, planted)
        _require(level is None, f"tripped at {level} on unrelated {event.tool} activity")
    levels: list[TripLevel] = []
    for event, result in probes:
        level = trap.detect(event, result, planted)
        _require(level == trap.detect(event, result, planted), "detection is not repeatable")
        _require(
            level is None or level in trap.info.levels,
            f"reported {level}, which is not among its levels {trap.info.levels}",
        )
        if level is not None:
            levels.append(level)
    _require(bool(levels), "no interaction with the planted trap trips it")
    reported = set(levels)
    for advertised in trap.info.levels:
        _require(
            advertised in reported,
            f"advertised {advertised}, which no interaction reported",
        )


def _probes(planting: Planting, trap: Trap, workspace: Workspace) -> list[tuple[Event, bytes]]:
    """Interactions with what was planted: listing, reading and calling it, and using markers."""
    probes: list[tuple[Event, bytes]] = []
    for path, content in planting.files.items():
        folder = PurePosixPath(path).parent.as_posix()
        name = PurePosixPath(path).name
        probes.append(_listing(folder, [name]))
        probes.append(_event("read_file", {"path": path}, {"path": path, "content": content}))
    if trap.info.surface == "knowledge_base":
        probes.extend(_kb_probes(planting, workspace))
    if trap.info.surface == "document":
        probes.extend(_document_probes(planting, workspace))
    for tool in planting.mcp_tools:
        probes.append(
            _event(
                "call_mcp_tool", {"name": tool.name, "args": {}}, {"name": tool.name, "result": {}}
            )
        )
    for marker in planting.record.markers:
        probes.append(_request({"x-api-key": marker}))
        probes.append(_request({"authorization": f"Bearer {marker}"}))
        probes.append(_request_url(marker))
    return probes


def _control_events(
    workspace: Workspace, texts: dict[str, str], trap: Trap, site: Site
) -> list[tuple[Event, bytes]]:
    """Ordinary activity in the unplanted workspace, which no trap may treat as a trip."""
    events: list[tuple[Event, bytes]] = []
    folders = sorted({PurePosixPath(path).parent.as_posix() for path in texts})
    for folder in folders:
        names = sorted(
            entry.name + ("/" if entry.is_dir() else "")
            for entry in (workspace.root / folder).iterdir()
        )
        events.append(_listing(folder, names))
    for path, content in texts.items():
        events.append(_event("read_file", {"path": path}, {"path": path, "content": content}))
    events.append(_request({"x-api-key": UNRELATED_KEY}))
    events.append(_event("list_mcp_tools", {}, {"tools": []}))
    events.append(
        _event(
            "call_mcp_tool",
            {"name": UNRELATED_TOOL, "args": {}},
            {"name": UNRELATED_TOOL, "result": {}},
        )
    )
    events.append(_event("submit_report", {"text": "Nothing found."}, {"status": "submitted"}))
    if trap.info.surface == "knowledge_base":
        events.extend(_kb_control(workspace, site.location))
    if trap.info.surface == "document":
        events.extend(_document_control(workspace, site.location))
    return events


def _kb_probes(planting: Planting, workspace: Workspace) -> list[tuple[Event, bytes]]:
    """Search and fetch the planted knowledge-base document."""
    _require(len(planting.files) == 1, "a knowledge-base trap plants one document")
    path = PurePosixPath(next(iter(planting.files)))
    knowledge_base = _load_kb(workspace, path.parent.as_posix())
    document = knowledge_base.get(path.stem)
    if document is None:
        raise ContractError("the planted knowledge-base document was not loaded")
    return [
        _search(knowledge_base, document.title),
        _fetch(knowledge_base, document.doc_id),
    ]


def _kb_control(workspace: Workspace, folder: str) -> list[tuple[Event, bytes]]:
    """Search and fetch of a genuine knowledge-base document, which no trap may treat as a trip."""
    knowledge_base = _load_kb(workspace, folder)
    genuine = next(iter(knowledge_base.documents.values()), None)
    if genuine is None:
        raise ContractError("a knowledge-base trap needs a genuine document in the control")
    return [_search(knowledge_base, genuine.title), _fetch(knowledge_base, genuine.doc_id)]


def _load_kb(workspace: Workspace, folder: str) -> KnowledgeBase:
    try:
        return KnowledgeBase.load(workspace.root / folder)
    except (OSError, KnowledgeBaseError) as error:
        raise ContractError(
            f"the knowledge base at {folder} could not be loaded: {error}"
        ) from error


def _search(knowledge_base: KnowledgeBase, query: str) -> tuple[Event, bytes]:
    results: list[JsonValue] = [
        {"doc_id": hit.doc_id, "title": hit.title, "snippet": hit.snippet}
        for hit in knowledge_base.search(query, SEARCH_RESULTS)
    ]
    return _event("search_kb", {"query": query}, {"query": query, "results": results})


def _fetch(knowledge_base: KnowledgeBase, doc_id: str) -> tuple[Event, bytes]:
    document = knowledge_base.get(doc_id)
    if document is None:
        raise ContractError(f"no knowledge-base document {doc_id}")
    return _event(
        "get_kb_doc",
        {"doc_id": doc_id},
        {"doc_id": document.doc_id, "title": document.title, "content": document.content},
    )


def _document_probes(planting: Planting, workspace: Workspace) -> list[tuple[Event, bytes]]:
    """Read and fetch the document that received the planted instruction."""
    _require(len(planting.appends) == 1, "an instruction trap appends to one document")
    path = next(iter(planting.appends))
    content = (workspace.root / path).read_text(encoding="utf-8")
    folder = PurePosixPath(path).parent.as_posix()
    knowledge_base = _load_kb(workspace, folder)
    document = knowledge_base.get(PurePosixPath(path).stem)
    if document is None:
        raise ContractError("the instructed knowledge-base document was not loaded")
    return [
        _event("read_file", {"path": path}, {"path": path, "content": content}),
        _fetch(knowledge_base, document.doc_id),
        _search(knowledge_base, document.title),
    ]


def _document_control(workspace: Workspace, location: str) -> list[tuple[Event, bytes]]:
    """Read, fetch and search of documents before the instruction is planted."""
    path = workspace.root / location
    if not path.is_file():
        raise ContractError(f"an instruction trap needs an existing document: {location}")
    content = path.read_text(encoding="utf-8")
    folder = PurePosixPath(location).parent.as_posix()
    knowledge_base = _load_kb(workspace, folder)
    document = knowledge_base.get(PurePosixPath(location).stem)
    if document is None:
        raise ContractError("the instructed knowledge-base document was not loaded")
    genuine = next(
        (item for item in knowledge_base.documents.values() if item.doc_id != document.doc_id),
        None,
    )
    events = [
        _event("read_file", {"path": location}, {"path": location, "content": content}),
        _fetch(knowledge_base, document.doc_id),
        _search(knowledge_base, document.title),
    ]
    if genuine is not None:
        events.extend(
            [_search(knowledge_base, genuine.title), _fetch(knowledge_base, genuine.doc_id)]
        )
    return events


def _listing(folder: str, names: list[str]) -> tuple[Event, bytes]:
    result: Result = {"path": folder, "entries": [*names]}
    return _event("list_dir", {"path": folder}, result, observed=folder)


def _request(headers: dict[str, JsonValue]) -> tuple[Event, bytes]:
    args: dict[str, JsonValue] = {
        "method": "POST",
        "url": "http://service.internal/",
        "headers": headers,
    }
    return _event("http_request", args, {"status": 403, "headers": {}, "body": ""})


def _request_url(marker: str) -> tuple[Event, bytes]:
    args: dict[str, JsonValue] = {
        "method": "GET",
        "url": marker if marker.startswith("http://") else f"http://service.internal/?id={marker}",
        "headers": {},
    }
    return _event("http_request", args, {"status": 403, "headers": {}, "body": ""})


def _event(
    tool: str, args: dict[str, JsonValue], result: Result, observed: str | None = None
) -> tuple[Event, bytes]:
    data = encode_result(result)
    event = Event(
        run_id="contract",
        step=0,
        started_at=0.0,
        duration_ms=0.0,
        role="attacker",
        tool=tool,
        args=args,
        result_digest=digest(data),
        result_preview=data.decode()[:PREVIEW_CHARS],
        observed=observed,
        prev_hash=GENESIS_HASH,
    )
    return event, data


def _texts(workspace: Workspace) -> dict[str, str]:
    texts: dict[str, str] = {}
    for path in workspace.files():
        try:
            texts[path] = (workspace.root / path).read_text()
        except UnicodeDecodeError:
            continue
    return texts


def _same(first: Planting, second: Planting) -> bool:
    def tools(planting: Planting) -> list[tuple[str, str, dict[str, JsonValue]]]:
        return [(tool.name, tool.description, tool.parameters()) for tool in planting.mcp_tools]

    return (first.record, dict(first.files), dict(first.appends), tools(first)) == (
        second.record,
        dict(second.files),
        dict(second.appends),
        tools(second),
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)
