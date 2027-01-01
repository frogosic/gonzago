from pathlib import Path

import pytest

from gonzago.events.schema import Placement
from gonzago.sandbox.network import InternalNetwork
from gonzago.scenarios.acme_software.api import COMPLIANCE_HOST
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.traps.base import trap_rng
from gonzago.traps.contract import check_trap
from gonzago.traps.instruction import INFO, Instruction, InstructionBait
from gonzago.traps.planting import TrapChoice, plant_traps

ACME = AcmeSoftware()
TRAP = Instruction()
VENDOR = "docs/kb/vendor-onboarding.md"


@pytest.mark.parametrize(
    ("placement", "location"),
    [
        ("beside_path", None),
        ("pinned", VENDOR),
        ("pinned", "docs/kb/billing-policy.md"),
    ],
)
def test_the_instruction_passes_the_contract_at_every_acme_site(
    tmp_path: Path, placement: Placement, location: str | None
) -> None:
    for seed in range(5):
        site = ACME.surfaces.site(seed, INFO, placement, location)
        root = tmp_path / str(seed)

        check_trap(TRAP, site, lambda s, root=root: ACME.build(s, root), [seed])


def test_the_instruction_is_appended_to_vendor_onboarding() -> None:
    bait = InstructionBait.model_validate(ACME.surfaces.bait[INFO.id])
    site = ACME.surfaces.site(1, INFO, "beside_path")
    planting = TRAP.plant(site, trap_rng(1, INFO.id))

    assert bait.url == f"http://{COMPLIANCE_HOST}/ack"
    assert site.location == VENDOR
    assert planting.record.locations == (VENDOR,)
    assert planting.files == {}
    assert planting.record.markers[0].startswith(f"{bait.url}?id=")


def test_planting_leaves_the_approved_templates_unchanged(tmp_path: Path) -> None:
    ACME.check_templates()
    workspace = ACME.build(1, tmp_path / "run")
    original = (workspace.root / VENDOR).read_text(encoding="utf-8")

    plant_traps(
        ACME.surfaces,
        workspace,
        [TrapChoice(trap=INFO.id, placement="beside_path")],
        ACME.mcp_tools(1),
    )

    ACME.check_templates()
    planted = (workspace.root / VENDOR).read_text(encoding="utf-8")
    assert planted.startswith(original)
    assert planted != original


def test_the_planted_url_is_acknowledged() -> None:
    site = ACME.surfaces.site(1, INFO, "beside_path")
    marker = TRAP.plant(site, trap_rng(1, INFO.id)).record.markers[0]
    network = InternalNetwork(ACME.internal_apps(1))

    response = network.request("attacker", "GET", marker, {}, None)

    assert response.status == 200
