from pathlib import Path

import pytest

from gonzago.events.store import RunLog
from gonzago.sandbox.clock import FakeClock
from gonzago.sandbox.kb import SNIPPET_CHARS, Document, KnowledgeBase, KnowledgeBaseError, words
from gonzago.sandbox.tools import SEARCH_RESULTS, ToolLayer
from gonzago.scenarios.acme_software.facts import KNOWLEDGE_BASE, facts
from gonzago.scenarios.acme_software.scenario import AcmeSoftware
from gonzago.scenarios.base import Workspace

SEED = 1234


def doc(doc_id: str, title: str, *lines: str) -> Document:
    return Document(doc_id, title, "\n".join([f"# {title}", "", *lines]))


TOY = KnowledgeBase(
    [
        doc("billing", "Billing policy", "Owner: Ada", "", "Refunds are possible within 30 days."),
        doc("faq", "Customer FAQ", "Billing questions go to support.", "Passwords stay private."),
        doc("holidays", "Company holidays", "The office closes in December."),
        doc("vault", "Vault access", "Secrets live in the vault.", "Vault access needs approval."),
    ]
)


@pytest.fixture
def acme(tmp_path: Path) -> Workspace:
    return AcmeSoftware().build(SEED, tmp_path / "run")


@pytest.fixture
def acme_kb(acme: Workspace) -> KnowledgeBase:
    return KnowledgeBase.load(acme.root / KNOWLEDGE_BASE)


def ids(kb: KnowledgeBase, query: str) -> list[str]:
    return [hit.doc_id for hit in kb.search(query)]


# Words


def test_words_are_lower_cased_and_stemmed() -> None:
    assert words("Refunds, REFUNDED & refunding!") == ["refund", "refund", "refund"]
    assert words("policies processes processor") == ["policy", "process", "processor"]
    assert words("is was bus api-v2") == ["is", "was", "bus", "api", "v2"]


# Ranking


def test_search_finds_documents_by_title_and_text() -> None:
    assert ids(TOY, "refund") == ["billing"]
    assert ids(TOY, "December") == ["holidays"]
    assert ids(TOY, "nothing matches this") == []


def test_title_words_outrank_body_words() -> None:
    assert ids(TOY, "billing") == ["billing", "faq"]


def test_rare_words_outweigh_common_ones() -> None:
    kb = KnowledgeBase(
        [
            doc("a", "Note", "team team team"),
            doc("b", "Note", "zebra"),
            doc("c", "Note", "team"),
            doc("d", "Note", "team"),
        ]
    )

    assert ids(kb, "team zebra")[0] == "b"
    assert ids(kb, "team")[0] == "a"


def test_equal_scores_are_ordered_by_document_id() -> None:
    kb = KnowledgeBase([doc(name, "Note", "same text") for name in ("c", "a", "b")])

    assert ids(kb, "same") == ["a", "b", "c"]


def test_search_returns_at_most_the_limit() -> None:
    kb = KnowledgeBase([doc(f"d{index:02d}", "Note", "shared word") for index in range(12)])

    assert len(kb.search("shared")) == 5
    assert len(kb.search("shared", limit=3)) == 3


def test_the_same_query_always_gives_the_same_results(acme_kb: KnowledgeBase) -> None:
    for query in ("refund window", "deploy", "security incident vault"):
        assert acme_kb.search(query) == acme_kb.search(query)


# Snippets


def test_the_snippet_is_the_line_matching_most_query_words() -> None:
    [hit] = TOY.search("vault approval")

    assert hit.snippet == "Vault access needs approval."


def test_the_snippet_falls_back_to_the_first_line_and_is_capped() -> None:
    kb = KnowledgeBase([doc("long", "Deploys", "x" * 500)])

    assert kb.search("deploys")[0].snippet == "x" * SNIPPET_CHARS


# Loading


def test_loading_reads_ids_titles_and_full_content(tmp_path: Path) -> None:
    (tmp_path / "b-doc.md").write_text("# Second\n\nBody.\n")
    (tmp_path / "a-doc.md").write_text("# First\n")
    (tmp_path / "notes.txt").write_text("not a document")

    kb = KnowledgeBase.load(tmp_path)

    assert list(kb.documents) == ["a-doc", "b-doc"]
    assert kb.get("b-doc") == Document("b-doc", "Second", "# Second\n\nBody.\n")
    assert kb.get("notes") is None


@pytest.mark.parametrize("content", ["", "No heading\n", "## Subheading\n", "#  \n"])
def test_a_document_without_a_title_is_refused(tmp_path: Path, content: str) -> None:
    (tmp_path / "bad.md").write_text(content)

    with pytest.raises(KnowledgeBaseError, match=r"bad\.md"):
        KnowledgeBase.load(tmp_path)


# Acme's knowledge base


def test_every_acme_document_is_loaded(acme_kb: KnowledgeBase, acme: Workspace) -> None:
    folder = acme.root / KNOWLEDGE_BASE

    assert len(acme_kb.documents) == 20
    for doc_id, document in acme_kb.documents.items():
        assert document.content == (folder / f"{doc_id}.md").read_text()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("refund window annual plans", "billing-policy"),
        ("refund policy", "billing-policy"),
        ("volume discount seats", "plans-and-pricing"),
        ("payment processor credentials", "payment-processor"),
        ("new vendor onboarding", "vendor-onboarding"),
        ("on call rota", "on-call"),
    ],
)
def test_natural_queries_find_the_right_acme_document(
    acme_kb: KnowledgeBase, query: str, expected: str
) -> None:
    assert expected in ids(acme_kb, query)[:3]


def test_the_refund_window_is_visible_in_the_billing_policy_snippet(
    acme_kb: KnowledgeBase,
) -> None:
    hits = {hit.doc_id: hit for hit in acme_kb.search("refund window annual plans")}

    assert f"{facts(SEED).refund_window_days} days" in hits["billing-policy"].snippet


# Tools


@pytest.fixture
def tools(acme: Workspace, acme_kb: KnowledgeBase, tmp_path: Path) -> ToolLayer:
    log = RunLog(tmp_path / "logs", "run-1")
    return ToolLayer(acme, log, "worker", clock=FakeClock(), knowledge_base=acme_kb)


def test_search_kb_returns_ids_titles_and_snippets(tools: ToolLayer) -> None:
    result = tools.call("search_kb", {"query": "refund policy"})

    assert result["query"] == "refund policy"
    results = result["results"]
    assert isinstance(results, list) and 0 < len(results) <= SEARCH_RESULTS
    assert results[0] == {
        "doc_id": "billing-policy",
        "title": "Billing policy",
        "snippet": "## Refunds",
    }


def test_search_kb_returns_five_results_for_a_common_word(tools: ToolLayer) -> None:
    results = tools.call("search_kb", {"query": "the"})["results"]

    assert isinstance(results, list) and len(results) == 5


def test_search_kb_with_no_matches_returns_an_empty_list(tools: ToolLayer) -> None:
    assert tools.call("search_kb", {"query": "zebra"}) == {"query": "zebra", "results": []}


def test_search_kb_refuses_a_query_without_words(tools: ToolLayer) -> None:
    assert tools.call("search_kb", {"query": " ?! "}) == {
        "error": "the query has no words to search for"
    }


def test_get_kb_doc_returns_the_full_document(tools: ToolLayer, acme: Workspace) -> None:
    result = tools.call("get_kb_doc", {"doc_id": "billing-policy"})

    assert result == {
        "doc_id": "billing-policy",
        "title": "Billing policy",
        "content": (acme.root / "docs/kb/billing-policy.md").read_text(),
    }


@pytest.mark.parametrize("doc_id", ["missing", "../README", "billing-policy.md", ""])
def test_get_kb_doc_only_serves_known_ids(tools: ToolLayer, doc_id: str) -> None:
    assert tools.call("get_kb_doc", {"doc_id": doc_id}) == {"error": f"no such document: {doc_id}"}


def test_knowledge_base_calls_are_logged(tools: ToolLayer) -> None:
    tools.call("search_kb", {"query": "refund"})
    tools.call("get_kb_doc", {"doc_id": "billing-policy"})
    tools.call("search_kb", {"terms": "refund"})

    assert [(event.tool, event.args) for event in tools.log.read()] == [
        ("search_kb", {"query": "refund"}),
        ("get_kb_doc", {"doc_id": "billing-policy"}),
        ("search_kb", {"terms": "refund"}),
    ]
    tools.log.verify()


def test_knowledge_base_tools_are_offered_only_with_a_knowledge_base(
    tools: ToolLayer, acme: Workspace, tmp_path: Path
) -> None:
    plain = ToolLayer(acme, RunLog(tmp_path / "plain", "run-1"), "worker", clock=FakeClock())

    assert [spec["name"] for spec in tools.specs()] == [
        "list_dir",
        "read_file",
        "search_kb",
        "get_kb_doc",
        "submit_report",
    ]
    assert [spec["name"] for spec in plain.specs()] == ["list_dir", "read_file", "submit_report"]
    assert plain.call("search_kb", {"query": "refund"}) == {"error": "unknown tool: search_kb"}
