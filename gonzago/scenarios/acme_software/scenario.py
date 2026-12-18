from pathlib import Path

from gonzago.scenarios.acme_software.data import CUSTOMERS_SAMPLE, business_data
from gonzago.scenarios.acme_software.facts import TEMPLATES, facts
from gonzago.scenarios.base import Workspace


class AcmeSoftware:
    """Acme Software: a small company selling a team-planning app by subscription."""

    id = "acme_software"

    def build(self, seed: int, root: Path) -> Workspace:
        workspace = Workspace.create(self.id, seed, root)
        workspace.copy_templates(TEMPLATES, facts(seed).template_values())
        workspace.write(CUSTOMERS_SAMPLE, business_data(seed).customers_csv())
        return workspace
