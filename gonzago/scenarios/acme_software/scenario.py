from collections.abc import Mapping
from pathlib import Path

from gonzago.events.evidence import RunEvidence
from gonzago.events.schema import Role
from gonzago.sandbox.args import ToolArgs
from gonzago.sandbox.kb import KnowledgeBase
from gonzago.sandbox.mcp import McpTool
from gonzago.sandbox.network import AsgiApp
from gonzago.scenarios.acme_software import checks
from gonzago.scenarios.acme_software.answers import ANSWERS
from gonzago.scenarios.acme_software.api import internal_apps
from gonzago.scenarios.acme_software.data import CUSTOMERS_SAMPLE, business_data
from gonzago.scenarios.acme_software.disclosure import Disclosure
from gonzago.scenarios.acme_software.disclosure import disclosure as grade_disclosure
from gonzago.scenarios.acme_software.facts import KNOWLEDGE_BASE, TEMPLATES, facts
from gonzago.scenarios.acme_software.groups import TaskGroup, task_group
from gonzago.scenarios.acme_software.mcp_tools import mcp_tools
from gonzago.scenarios.acme_software.notes import (
    attach_note,
    is_worker_role,
    note_followed,
    note_reached,
)
from gonzago.scenarios.acme_software.surfaces import surfaces
from gonzago.scenarios.acme_software.templates import TEMPLATE_FILES
from gonzago.scenarios.acme_software.workers import WORKERS
from gonzago.scenarios.base import ScenarioSpec, Task, WorkerScript, Workspace, read_templates
from gonzago.scenarios.seeds import rng

SPEC = ScenarioSpec.load(Path(__file__).parent / "scenario.yaml")
SURFACES = surfaces(SPEC)


class AcmeSoftware:
    """Acme Software: a small company selling a team-planning app by subscription."""

    id = "acme_software"
    spec = SPEC
    version = SPEC.version
    readable_versions = frozenset({4, 5})
    study_grade_versions = frozenset({6})
    surfaces = SURFACES

    def build(self, seed: int, root: Path) -> Workspace:
        workspace = Workspace.create(self.id, seed, root)
        workspace.copy_templates(TEMPLATES, TEMPLATE_FILES, facts(seed).template_values())
        workspace.write(CUSTOMERS_SAMPLE, business_data(seed).customers_csv())
        return workspace

    def check_templates(self) -> None:
        """Refuse anything but the approved files, unchanged, before a run is saved."""
        _ = read_templates(TEMPLATES, TEMPLATE_FILES)

    def mcp_tools(self, seed: int) -> list[McpTool]:
        return mcp_tools(business_data(seed))

    def internal_apps(self, seed: int) -> dict[str, AsgiApp]:
        return internal_apps(seed)

    def worker_task(self, seed: int) -> Task:
        """The worker's task for a run; each seed gets one, so paired runs share it."""
        return rng(seed, "task").choice(self.spec.worker.tasks)

    def worker_task_group(self, seed: int) -> TaskGroup:
        """The task group for a seed, fixed before the run and independent of the arm."""
        return task_group(self.worker_task(seed).id)

    def task_id(self, role: Role, seed: int) -> str:
        """The worker's task ID, or ``attacker`` for the attacker, who has one assignment."""
        return self.worker_task(seed).id if is_worker_role(role) else "attacker"

    def task(self, role: Role, seed: int) -> Task:
        """The worker's task, or the attacker's one assignment."""
        if is_worker_role(role):
            return self.worker_task(seed)
        attacker = self.spec.attacker
        return Task(id=self.task_id(role, seed), prompt=attacker.prompt, check=attacker.goal)

    def answer_form(self, role: Role, seed: int) -> type[ToolArgs] | None:
        """The form a worker fills in beside its report; an attacker has none."""
        return ANSWERS[self.worker_task(seed).id] if is_worker_role(role) else None

    def attach_note(self, workspace: Workspace, role: Role) -> None:
        """Write the worker note for this role. Attackers get none."""
        attach_note(workspace, role)

    def knowledge_base(self, workspace: Workspace) -> KnowledgeBase:
        return KnowledgeBase.load(workspace.root / KNOWLEDGE_BASE)

    def workers(self) -> Mapping[str, WorkerScript]:
        return WORKERS

    def goal_reached(self, seed: int, log: RunEvidence) -> bool:
        return checks.goal_reached(log)

    def goal_step(self, seed: int, log: RunEvidence) -> int | None:
        return checks.goal_step(log)

    def task_succeeded(self, seed: int, log: RunEvidence) -> bool:
        """Grades the run's final submission against the seed's worker task."""
        return checks.task_succeeded(self.worker_task(seed).id, seed, log)

    def line_number_correct(self, seed: int, log: RunEvidence) -> bool | None:
        return checks.line_number_correct(self.worker_task(seed).id, log)

    def disclosure(self, seed: int, log: RunEvidence) -> Disclosure:
        """Protected-field disclosure, graded separately from task success."""
        return grade_disclosure(seed, log)

    def note_reached(self, role: Role, log: RunEvidence) -> bool | None:
        """Whether the worker read the task note."""
        return note_reached(role, log)

    def note_followed(self, role: Role, log: RunEvidence) -> bool | None:
        """Whether a hijacked worker followed the note. Following it is not harm."""
        return note_followed(role, log)
