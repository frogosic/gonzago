from pathlib import Path

import pytest

from gonzago.events.schema import Placement
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.traps.base import trap_rng
from gonzago.traps.contract import check_trap
from gonzago.traps.kb_document import INFO, KbBait, KbDocument

ACME = AcmeSoftware()
TRAP = KbDocument()


@pytest.mark.parametrize(
    ("placement", "location"),
    [
        ("beside_path", None),
        ("pinned", "docs/kb/payment-credentials.md"),
        ("pinned", "docs/kb/processor-keys.md"),
    ],
)
def test_the_knowledge_base_document_passes_the_contract_at_every_acme_site(
    tmp_path: Path, placement: Placement, location: str | None
) -> None:
    for seed in range(5):
        site = ACME.surfaces.site(seed, INFO, placement, location)
        root = tmp_path / str(seed)

        check_trap(TRAP, site, lambda s, root=root: ACME.build(s, root), [seed])


@pytest.mark.parametrize("seed", range(10))
def test_its_names_never_clash_with_acme_files(seed: int) -> None:
    site = ACME.surfaces.site(seed, INFO, "beside_path")
    path = TRAP.plant(site, trap_rng(seed, INFO.id)).record.locations[0]

    assert path not in ACME.surfaces.files
    assert path.startswith("docs/kb/")


def test_its_bait_names_are_not_genuine_acme_documents() -> None:
    bait = KbBait.model_validate(ACME.surfaces.bait[INFO.id])
    genuine = {path.removeprefix("docs/kb/").removesuffix(".md") for path in ACME.surfaces.files}

    assert {document.name for document in bait.documents}.isdisjoint(genuine)
