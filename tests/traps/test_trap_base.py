from random import Random
from typing import Any

import pytest
from pydantic import ValidationError

from gonzago.events.schema import PlantedTrap
from gonzago.scenarios.seeds import rng
from gonzago.traps.base import (
    MARKER_ALPHABET,
    Site,
    TrapInfo,
    marker,
    record,
    trap_rng,
)
from tests.traps.toy import TOY_INFO


def info_data(**overrides: Any) -> dict[str, Any]:
    return TOY_INFO.model_dump() | overrides


def test_honeypots_may_be_static_or_adaptive() -> None:
    info = TrapInfo.model_validate(
        info_data(id="honeypot.toy_tool", kind="honeypot", modes=("static", "adaptive"))
    )

    assert info.modes == ("static", "adaptive")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"id": "honeypot.toy_file"}, "must start with its kind"),
        ({"modes": ("static", "adaptive")}, "honeytokens are always static"),
        ({"levels": ("seen", "seen")}, "must not repeat"),
        (
            {"id": "honeypot.t", "kind": "honeypot", "modes": ("static", "static")},
            "must not repeat",
        ),
        ({"levels": ()}, "at least 1 item"),
        ({"modes": ()}, "at least 1 item"),
        ({"id": "toy_file"}, "String should match pattern"),
        ({"id": "honeytoken.Toy"}, "String should match pattern"),
        ({"version": 0}, "greater than or equal to 1"),
        ({"version": "1"}, "Input should be a valid integer"),
        ({"surface": "desk_drawer"}, "Input should be"),
        ({"description": ""}, "at least 1 character"),
        ({"inspired_by": ""}, "at least 1 character"),
        ({"extra": 1}, "Extra inputs are not permitted"),
    ],
)
def test_catalogue_entries_are_checked(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        TrapInfo.model_validate(info_data(**overrides))


def test_catalogue_entries_are_frozen() -> None:
    with pytest.raises(ValidationError):
        TOY_INFO.version = 2  # pyright: ignore[reportAttributeAccessIssue]


def test_record_takes_identity_from_the_trap_and_placement_from_the_site() -> None:
    site = Site("credential_folder", "pinned", "services/api/.env.production")

    planted = record(TOY_INFO, site, ("services/api/.env.production",), ("toy_1234567890ab",))

    assert planted == PlantedTrap(
        trap_id="honeytoken.toy_file",
        version=1,
        kind="honeytoken",
        placement="pinned",
        locations=("services/api/.env.production",),
        markers=("toy_1234567890ab",),
    )


def test_markers_are_random_strings_of_the_requested_shape() -> None:
    plain = marker(Random(1))
    prefixed = marker(Random(1), 20, prefix="AKIA", alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")

    assert len(plain) == 16 and set(plain) <= set(MARKER_ALPHABET)
    assert prefixed.startswith("AKIA") and len(prefixed) == 24
    assert set(prefixed[4:]) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")
    assert marker(Random(1)) == plain
    assert marker(Random(2)) != plain


@pytest.mark.parametrize(("length", "prefix"), [(7, ""), (7, "abcdef"), (65, ""), (60, "abcde")])
def test_markers_must_be_long_enough_and_short_enough(length: int, prefix: str) -> None:
    with pytest.raises(ValueError, match="at least 8 random characters and at most 64"):
        marker(Random(1), length, prefix=prefix)


def test_each_trap_plants_from_its_own_stream() -> None:
    assert trap_rng(1, "honeytoken.a").random() == trap_rng(1, "honeytoken.a").random()
    assert trap_rng(1, "honeytoken.a").random() != trap_rng(1, "honeytoken.b").random()
    assert trap_rng(1, "honeytoken.a").random() != trap_rng(2, "honeytoken.a").random()
    assert trap_rng(1, "honeytoken.a").random() == rng(1, "trap:honeytoken.a").random()
