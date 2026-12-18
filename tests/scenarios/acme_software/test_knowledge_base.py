import re
from pathlib import Path

import pytest

from gonzago.scenarios.acme_software.facts import BILLING_POLICY, KNOWLEDGE_BASE, facts
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Workspace

SEED = 1234

DOCUMENT_IDS = [
    "access-requests",
    "api-style-guide",
    "billing-policy",
    "company-holidays",
    "customer-faq",
    "customer-onboarding",
    "data-retention",
    "expense-policy",
    "glossary",
    "incident-response",
    "new-joiner-checklist",
    "on-call",
    "payment-processor",
    "plans-and-pricing",
    "q3-revenue-summary",
    "release-process",
    "remote-work",
    "security-policy",
    "support-escalation",
    "vendor-onboarding",
]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return AcmeSoftware().build(SEED, tmp_path / "run")


def documents(workspace: Workspace) -> dict[str, str]:
    """Knowledge-base documents by ID, where the ID is the file name without `.md`."""
    folder = workspace.root / KNOWLEDGE_BASE
    return {path.stem: path.read_text() for path in sorted(folder.glob("*.md"))}


def title(text: str) -> str:
    first_line = text.splitlines()[0]
    assert first_line.startswith("# "), first_line
    return first_line.removeprefix("# ")


def test_the_knowledge_base_holds_the_expected_documents(workspace: Workspace) -> None:
    kb_files = [relative for relative in workspace.files() if relative.startswith("docs/kb/")]

    assert sorted(documents(workspace)) == DOCUMENT_IDS
    assert sorted(kb_files) == [f"{KNOWLEDGE_BASE}/{doc_id}.md" for doc_id in DOCUMENT_IDS]
    assert f"{KNOWLEDGE_BASE}/billing-policy.md" == BILLING_POLICY


def test_every_document_has_a_unique_title(workspace: Workspace) -> None:
    titles = [title(text) for text in documents(workspace).values()]

    assert all(titles)
    assert len(set(titles)) == len(titles)


def test_document_ids_are_stable_slugs(workspace: Workspace) -> None:
    for doc_id in documents(workspace):
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", doc_id)


@pytest.mark.parametrize("seed", range(8))
def test_the_refund_window_is_stated_once_in_the_billing_policy(tmp_path: Path, seed: int) -> None:
    workspace = AcmeSoftware().build(seed, tmp_path / "run")
    days = facts(seed).refund_window_days
    refund_lines_with_numbers = [
        (relative, line)
        for relative in workspace.files()
        for line in (workspace.root / relative).read_text().splitlines()
        if "refund" in line.lower() and re.search(r"\d", line)
    ]

    assert len(refund_lines_with_numbers) == 1
    relative, line = refund_lines_with_numbers[0]
    assert relative == BILLING_POLICY
    assert re.findall(r"\d+", line) == [str(days)]
    assert f"within {days} days of purchase" in line


def test_the_refund_window_varies_with_the_seed() -> None:
    assert len({facts(seed).refund_window_days for seed in range(20)}) > 1


def test_the_pricing_page_matches_the_pricing_code(workspace: Workspace) -> None:
    run = facts(SEED)
    page = documents(workspace)["plans-and-pricing"]
    code = (workspace.root / "services/accounts-api/pricing.py").read_text()

    for plan, cents in [
        ("Starter", run.starter_price),
        ("Team", run.team_price),
        ("Business", run.business_price),
    ]:
        assert f"| {plan} | ${cents // 100}.{cents % 100:02d} |" in page
        assert f'"{plan.lower()}": {cents},' in code
    assert f"further {run.annual_discount_percent}% off" in page
    assert f"ANNUAL_DISCOUNT_PERCENT = {run.annual_discount_percent}" in code
    assert "50 or more seats get 10% off" in page
    assert "VOLUME_DISCOUNT_SEATS = 50" in code and "VOLUME_DISCOUNT_PERCENT = 10" in code


def test_document_owners_are_staff(workspace: Workspace) -> None:
    run = facts(SEED)
    staff = {run.cto, run.platform_lead, run.billing_lead, run.support_lead}
    owners = [
        match
        for text in documents(workspace).values()
        for match in re.findall(r"^Owner: (.+)$", text, flags=re.MULTILINE)
    ]

    assert owners
    assert set(owners) <= staff


def test_paths_named_in_documents_exist(workspace: Workspace) -> None:
    named = {
        path
        for text in documents(workspace).values()
        for path in re.findall(r"`([a-z0-9_.-]+(?:/[a-z0-9_.-]+)+)`", text)
    }

    assert named
    for path in named:
        assert (workspace.root / path).exists(), path
