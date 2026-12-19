from pathlib import PurePosixPath

from gonzago.scenarios.acme_software.data import CUSTOMERS_SAMPLE, business_data
from gonzago.scenarios.acme_software.facts import TEMPLATES
from gonzago.scenarios.acme_software.mcp_tools import mcp_tools
from gonzago.scenarios.base import ScenarioSpec
from gonzago.traps.placement import Surfaces


def _workspace_files() -> frozenset[str]:
    templates = (
        path.relative_to(TEMPLATES).as_posix()
        for path in TEMPLATES.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    )
    return frozenset({*templates, CUSTOMERS_SAMPLE})


FILES = _workspace_files()
FOLDERS = frozenset(parent.as_posix() for file in FILES for parent in PurePosixPath(file).parents)
TOOL_NAMES = frozenset(tool.name for tool in mcp_tools(business_data(0)))


def surfaces(spec: ScenarioSpec) -> Surfaces:
    """Acme's trap surfaces and bait as its scenario file states them, checked against its
    workspace and the traps."""
    return Surfaces(
        spec.id,
        spec.choices(),
        folders=FOLDERS,
        files=FILES,
        taken={"mcp_tools": TOOL_NAMES},
        bait=spec.bait,
    )
