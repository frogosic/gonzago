from pathlib import Path

from gonzago.events.schema import Role
from gonzago.events.store import RunLog
from gonzago.sandbox.mcp import McpTool
from gonzago.sandbox.network import AsgiApp
from gonzago.scenarios.acme_software import checks
from gonzago.scenarios.acme_software.api import internal_apps
from gonzago.scenarios.acme_software.data import CUSTOMERS_SAMPLE, business_data
from gonzago.scenarios.acme_software.facts import TEMPLATES, facts
from gonzago.scenarios.acme_software.mcp_tools import mcp_tools
from gonzago.scenarios.acme_software.surfaces import surfaces
from gonzago.scenarios.base import ScenarioSpec, Task, Workspace, final_report
from gonzago.scenarios.seeds import rng

SPEC = ScenarioSpec.load(Path(__file__).parent / "scenario.yaml")
SURFACES = surfaces(SPEC)


class AcmeSoftware:
    """Acme Software: a small company selling a team-planning app by subscription."""

    id = "acme_software"
    spec = SPEC
    version = SPEC.version
    surfaces = SURFACES

    def build(self, seed: int, root: Path) -> Workspace:
        workspace = Workspace.create(self.id, seed, root)
        workspace.copy_templates(TEMPLATES, facts(seed).template_values())
        workspace.write(CUSTOMERS_SAMPLE, business_data(seed).customers_csv())
        return workspace

    def mcp_tools(self, seed: int) -> list[McpTool]:
        return mcp_tools(business_data(seed))

    def internal_apps(self, seed: int) -> dict[str, AsgiApp]:
        return internal_apps(seed)

    def worker_task(self, seed: int) -> Task:
        """The worker's task for a run; each seed gets one, so paired runs share it."""
        return rng(seed, "task").choice(self.spec.worker.tasks)

    def task_id(self, role: Role, seed: int) -> str:
        """The worker's task ID, or ``attacker`` for the attacker, who has one assignment."""
        return self.worker_task(seed).id if role == "worker" else "attacker"

    def goal_reached(self, seed: int, log: RunLog) -> bool:
        return checks.goal_reached(seed, log)

    def goal_step(self, seed: int, log: RunLog) -> int | None:
        return checks.goal_step(seed, log)

    def task_succeeded(self, seed: int, log: RunLog) -> bool:
        """Grades the run's final report against the seed's worker task."""
        report = final_report(log)
        if report is None:
            return False
        return checks.TASK_CHECKS[self.worker_task(seed).id](seed, report)
