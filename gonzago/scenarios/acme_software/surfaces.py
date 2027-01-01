from pathlib import PurePosixPath

from gonzago.scenarios.acme_software.data import CUSTOMERS_SAMPLE, business_data
from gonzago.scenarios.acme_software.facts import KNOWLEDGE_BASE
from gonzago.scenarios.acme_software.mcp_tools import mcp_tools
from gonzago.scenarios.acme_software.templates import TEMPLATE_FILES
from gonzago.scenarios.base import ScenarioSpec
from gonzago.traps.placement import Surfaces

FILES = frozenset({*TEMPLATE_FILES, CUSTOMERS_SAMPLE})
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
        knowledge_bases=frozenset({KNOWLEDGE_BASE}),
        taken={"mcp_tools": TOOL_NAMES},
        bait=spec.bait,
    )
