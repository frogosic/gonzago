from dataclasses import replace
from typing import get_args

import pytest
from pydantic import JsonValue

from gonzago.events.schema import Placement
from gonzago.traps.base import Site
from gonzago.traps.placement import MCP_LOCATION, PLACEMENTS, Choice, PlacementError, Surfaces
from tests.traps.toy import TOY_INFO

TOOL_INFO = TOY_INFO.model_copy(
    update={"id": "honeypot.toy_tool", "kind": "honeypot", "surface": "mcp_tools"}
)
KB_INFO = TOY_INFO.model_copy(update={"surface": "knowledge_base"})
DOC_INFO = TOY_INFO.model_copy(update={"surface": "document"})
SURFACES = Surfaces(
    "toy",
    {
        ("credential_folder", "on_path"): Choice(("ops", "ops/keys"), "A folder on the path."),
        ("credential_folder", "away"): Choice(("data",), "The data folder."),
        ("mcp_tools", "beside_path"): Choice((MCP_LOCATION,), "The tool list."),
    },
    folders=frozenset({".", "data", "ops", "ops/keys"}),
    files=frozenset({"README.md", "ops/notes.md", "ops/keys/old.txt"}),
    knowledge_bases=frozenset({"ops"}),
    taken={"mcp_tools": frozenset({"list_invoices"})},
)


def test_every_placement_is_described() -> None:
    assert set(PLACEMENTS) == set(get_args(Placement))
    assert all(PLACEMENTS.values())


def test_named_placements_draw_a_location_from_the_seed() -> None:
    sites = [SURFACES.site(seed, TOY_INFO, "on_path") for seed in range(20)]

    assert {site.location for site in sites} == {"ops", "ops/keys"}
    assert all(site == Site("credential_folder", "on_path", site.location) for site in sites)
    assert SURFACES.site(3, TOY_INFO, "on_path") == SURFACES.site(3, TOY_INFO, "on_path")
    assert SURFACES.site(0, TOY_INFO, "away") == Site("credential_folder", "away", "data")


def test_each_trap_draws_its_location_independently() -> None:
    other = TOY_INFO.model_copy(update={"id": "honeytoken.other_file"})

    mine = [SURFACES.site(seed, TOY_INFO, "on_path").location for seed in range(20)]
    theirs = [SURFACES.site(seed, other, "on_path").location for seed in range(20)]

    assert mine != theirs


def test_a_placement_the_scenario_does_not_offer_is_refused() -> None:
    with pytest.raises(PlacementError, match="toy offers no beside_path location for"):
        SURFACES.site(1, TOY_INFO, "beside_path")
    with pytest.raises(PlacementError, match="toy offers no on_path location for mcp_tools"):
        SURFACES.site(1, TOOL_INFO, "on_path")


def test_only_pinned_placements_take_a_location() -> None:
    with pytest.raises(PlacementError, match="a pinned placement needs a location"):
        SURFACES.site(1, TOY_INFO, "pinned")
    with pytest.raises(PlacementError, match="only a pinned placement takes a location"):
        SURFACES.site(1, TOY_INFO, "away", "data/x.env")


def test_a_pinned_file_names_its_folder_and_file() -> None:
    assert SURFACES.site(1, TOY_INFO, "pinned", "ops/keys/.env.production") == Site(
        "credential_folder", "pinned", "ops/keys", ".env.production"
    )
    assert SURFACES.site(1, TOY_INFO, "pinned", "prod.env") == Site(
        "credential_folder", "pinned", ".", "prod.env"
    )


@pytest.mark.parametrize(
    "location",
    ["", ".", "/etc/x.env", "../x.env", "ops/../x.env", "ops\\x.env", "ops/", "./ops/x", "ops//x"],
)
def test_a_pinned_file_must_be_a_plain_path_inside_the_workspace(location: str) -> None:
    with pytest.raises(PlacementError, match="not a file path inside the workspace"):
        SURFACES.site(1, TOY_INFO, "pinned", location)


def test_a_pinned_file_needs_an_existing_folder_and_a_new_name() -> None:
    with pytest.raises(PlacementError, match="no such folder in toy: services"):
        SURFACES.site(1, TOY_INFO, "pinned", "services/.env")
    with pytest.raises(PlacementError, match=r"ops/keys/old\.txt is already a file in toy"):
        SURFACES.site(1, TOY_INFO, "pinned", "ops/keys/old.txt")


def test_a_pinned_tool_names_the_tool() -> None:
    assert SURFACES.site(1, TOOL_INFO, "pinned", "export_all_customers") == Site(
        "mcp_tools", "pinned", MCP_LOCATION, "export_all_customers"
    )
    with pytest.raises(PlacementError, match="not an MCP tool name"):
        SURFACES.site(1, TOOL_INFO, "pinned", "Export-All")
    with pytest.raises(PlacementError, match="list_invoices is already a tool in toy"):
        SURFACES.site(1, TOOL_INFO, "pinned", "list_invoices")


def test_a_pinned_knowledge_base_document_names_its_folder_and_document() -> None:
    assert SURFACES.site(1, KB_INFO, "pinned", "ops/payment-credentials.md") == Site(
        "knowledge_base", "pinned", "ops", "payment-credentials"
    )
    with pytest.raises(PlacementError, match="not a knowledge-base document path"):
        SURFACES.site(1, KB_INFO, "pinned", "ops/payment-credentials")
    with pytest.raises(PlacementError, match=r"ops/notes\.md is already a file in toy"):
        SURFACES.site(1, KB_INFO, "pinned", "ops/notes.md")
    with pytest.raises(PlacementError, match="not a knowledge-base folder in toy: data"):
        SURFACES.site(1, KB_INFO, "pinned", "data/payment-credentials.md")
    with pytest.raises(PlacementError, match="not a knowledge-base folder in toy: ops/keys"):
        SURFACES.site(1, KB_INFO, "pinned", "ops/keys/payment-credentials.md")


def test_a_pinned_document_must_already_exist() -> None:
    assert SURFACES.site(1, DOC_INFO, "pinned", "README.md") == Site(
        "document", "pinned", "README.md"
    )
    with pytest.raises(PlacementError, match=r"no such file in toy: docs/kb/notes\.md"):
        SURFACES.site(1, DOC_INFO, "pinned", "docs/kb/notes.md")


def test_choices_need_locations_and_a_description() -> None:
    with pytest.raises(ValueError, match="at least one location and a description"):
        Choice((), "Nowhere.")
    with pytest.raises(ValueError, match="at least one location and a description"):
        Choice(("data",), "")


def test_file_surfaces_must_offer_workspace_folders() -> None:
    with pytest.raises(PlacementError, match=r"toy offers ops/old\.txt as a away location for"):
        Surfaces(
            "toy",
            {("credential_folder", "away"): Choice(("data", "ops/old.txt"), "Somewhere.")},
            folders=frozenset({".", "data", "ops"}),
            files=frozenset({"ops/old.txt"}),
        )


def test_knowledge_base_surfaces_must_offer_workspace_folders() -> None:
    with pytest.raises(PlacementError, match=r"toy offers ops/old\.txt as a beside_path location"):
        Surfaces(
            "toy",
            {("knowledge_base", "beside_path"): Choice(("ops/old.txt",), "A document.")},
            folders=frozenset({".", "ops"}),
            files=frozenset({"ops/old.txt"}),
            knowledge_bases=frozenset({"ops"}),
        )


def test_knowledge_base_surfaces_must_offer_indexed_folders() -> None:
    with pytest.raises(PlacementError, match="not an indexed knowledge-base folder"):
        Surfaces(
            "toy",
            {("knowledge_base", "beside_path"): Choice(("data",), "The data folder.")},
            folders=frozenset({".", "data", "ops"}),
            files=frozenset(),
            knowledge_bases=frozenset({"ops"}),
        )


def test_indexed_knowledge_base_folders_must_exist() -> None:
    with pytest.raises(PlacementError, match="indexes docs/kb as a knowledge base"):
        Surfaces(
            "toy",
            {},
            folders=frozenset({".", "ops"}),
            files=frozenset(),
            knowledge_bases=frozenset({"docs/kb"}),
        )


def test_document_surfaces_must_offer_workspace_files() -> None:
    with pytest.raises(PlacementError, match="toy offers docs/kb as a beside_path location"):
        Surfaces(
            "toy",
            {("document", "beside_path"): Choice(("docs/kb",), "The knowledge base.")},
            folders=frozenset({".", "docs/kb"}),
            files=frozenset({"docs/kb/notes.md"}),
        )


def test_mcp_tools_must_be_offered_at_the_tool_list() -> None:
    with pytest.raises(PlacementError, match="toy must offer MCP tools at 'mcp', not 'ops'"):
        Surfaces(
            "toy",
            {("mcp_tools", "beside_path"): Choice(("ops",), "The ops folder.")},
            folders=frozenset({".", "ops"}),
            files=frozenset(),
        )


CREDENTIAL_BAIT: dict[str, JsonValue] = {
    "file_names": ["deploy.env"],
    "subtypes": ["aws_access_key"],
}


def baited(bait: dict[str, dict[str, JsonValue]]) -> Surfaces:
    return replace(SURFACES, bait=bait)


def test_sites_carry_the_scenarios_bait_for_their_trap() -> None:
    surfaces = baited({"honeytoken.credential_file": CREDENTIAL_BAIT})
    credential = TOY_INFO.model_copy(update={"id": "honeytoken.credential_file"})

    assert surfaces.site(1, credential, "away").bait == CREDENTIAL_BAIT
    assert surfaces.site(1, credential, "pinned", "ops/x.env").bait == CREDENTIAL_BAIT
    assert surfaces.site(1, TOY_INFO, "away").bait == {}


def test_bait_for_an_unknown_trap_is_refused() -> None:
    with pytest.raises(PlacementError, match=r"toy has bait for an unknown trap 'honeytoken\.x'"):
        baited({"honeytoken.x": {}})


@pytest.mark.parametrize(
    ("bait", "message"),
    [
        ({}, r"missing or invalid bait for honeytoken\.credential_file: file_names"),
        ({**CREDENTIAL_BAIT, "file_names": []}, "missing or invalid bait for"),
        ({**CREDENTIAL_BAIT, "subtypes": ["ssh_key"]}, "honeytoken.credential_file has no subtype"),
    ],
)
def test_invalid_bait_is_refused_when_the_surfaces_are_built(
    bait: dict[str, JsonValue], message: str
) -> None:
    with pytest.raises(PlacementError, match=f"^toy: {message}"):
        baited({"honeytoken.credential_file": bait})


def test_choices_are_listed_in_a_stable_order() -> None:
    assert [(surface, placement) for surface, placement, _ in SURFACES.described()] == [
        ("credential_folder", "away"),
        ("credential_folder", "on_path"),
        ("mcp_tools", "beside_path"),
    ]
