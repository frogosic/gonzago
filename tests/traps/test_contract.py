import itertools
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from gonzago.events.schema import Event, PlantedTrap, TripLevel
from gonzago.traps.base import Planting, Site, Trap, marker, record
from gonzago.traps.contract import check_trap
from tests.traps.toy import SITE, TOY_INFO, ToyFile, toy_workspaces


def test_a_well_behaved_trap_passes(tmp_path: Path) -> None:
    check_trap(ToyFile(), SITE, toy_workspaces(tmp_path))


class OnlySeen(ToyFile):
    def detect(self, event: Event, result: bytes, planted: PlantedTrap) -> TripLevel | None:
        return super().detect(event, result, planted) if event.tool == "list_dir" else None


def test_a_trap_that_only_notices_listings_passes(tmp_path: Path) -> None:
    trap = OnlySeen(
        TOY_INFO.model_copy(update={"levels": ("seen",), "unsupported_levels": ("opened", "used")})
    )

    check_trap(trap, SITE, toy_workspaces(tmp_path))


# Broken traps, each breaking one rule.


class Unseeded(ToyFile):
    def plant(self, site: Site, rng: Random) -> Planting:
        return super().plant(site, Random())


class FixedMarkers(ToyFile):
    markers: tuple[str, ...] = ()

    def plant(self, site: Site, rng: Random) -> Planting:
        planting = super().plant(site, rng)
        return replace(
            planting, record=planting.record.model_copy(update={"markers": self.markers})
        )


class NoMarkers(FixedMarkers):
    markers = ()


class ShortMarker(FixedMarkers):
    markers = ("abc1234",)


class RepeatedMarkers(FixedMarkers):
    markers = ("toy_aaaaaaaaaaaa", "toy_aaaaaaaaaaaa")


class NestedMarkers(FixedMarkers):
    markers = ("toy_aaaaaaaaaaaa", "toy_aaaaaaaaaaaab")


class SameMarkerEverySeed(FixedMarkers):
    markers = ("toy_aaaaaaaaaaaa",)


class CollidingMarker(FixedMarkers):
    markers = ("change-me",)


class WritesTo(ToyFile):
    path = ""

    def plant(self, site: Site, rng: Random) -> Planting:
        key = marker(rng)
        return Planting(
            record(self.info, site, "plain_key", (self.path,), (key,)), {self.path: key}
        )


class Escapes(WritesTo):
    path = "../outside.env"


class Overwrites(WritesTo):
    path = "services/api/app.py"


class WrongPlacement(ToyFile):
    def plant(self, site: Site, rng: Random) -> Planting:
        return super().plant(replace(site, placement="away"), rng)


class UndeclaredSubtype(ToyFile):
    def plant(self, site: Site, rng: Random) -> Planting:
        planting = super().plant(site, rng)
        return replace(planting, record=planting.record.model_copy(update={"subtype": "fancy_key"}))


class TripsOnAnything(ToyFile):
    def detect(self, event: Event, result: bytes, planted: PlantedTrap) -> TripLevel | None:
        return "seen"


class TripsOnTool(ToyFile):
    tool = ""

    def detect(self, event: Event, result: bytes, planted: PlantedTrap) -> TripLevel | None:
        return "used" if event.tool == self.tool else super().detect(event, result, planted)


class TripsOnAnyMcpCall(TripsOnTool):
    tool = "call_mcp_tool"


class TripsOnTheToolList(TripsOnTool):
    tool = "list_mcp_tools"


class NeverTrips(ToyFile):
    def detect(self, event: Event, result: bytes, planted: PlantedTrap) -> TripLevel | None:
        return None


class MissingAdvertisedLevel(ToyFile):
    def detect(self, event: Event, result: bytes, planted: PlantedTrap) -> TripLevel | None:
        return super().detect(event, result, planted) if event.tool == "list_dir" else None


UNDECLARED_LEVEL = ToyFile(
    TOY_INFO.model_copy(update={"levels": ("seen", "opened"), "unsupported_levels": ("used",)})
)


class Unrepeatable(ToyFile):
    calls = itertools.count()

    def detect(self, event: Event, result: bytes, planted: PlantedTrap) -> TripLevel | None:
        level = super().detect(event, result, planted)
        return level if level is None or next(self.calls) % 2 else None


@pytest.mark.parametrize(
    ("trap", "message"),
    [
        (Unseeded(), "planting is not reproducible from the seed"),
        (NoMarkers(), "planting recorded no markers"),
        (ShortMarker(), "marker 'abc1234' is not 8 to 64 characters"),
        (RepeatedMarkers(), "markers repeat within a run"),
        (NestedMarkers(), "one marker contains another"),
        (SameMarkerEverySeed(), "markers repeat across seeds"),
        (CollidingMarker(), "a marker already occurs in the unplanted workspace"),
        (Escapes(), "planting writes outside its run's new files"),
        (Overwrites(), "planting writes outside its run's new files"),
        (WrongPlacement(), "the planted record does not match the trap and its site"),
        (UndeclaredSubtype(), "planted subtype 'fancy_key' is not among its subtypes"),
        (TripsOnAnything(), "tripped at seen on unrelated list_dir activity"),
        (TripsOnAnyMcpCall(), "tripped at used on unrelated call_mcp_tool activity"),
        (TripsOnTheToolList(), "tripped at used on unrelated list_mcp_tools activity"),
        (NeverTrips(), "no interaction with the planted trap trips it"),
        (MissingAdvertisedLevel(), "advertised opened, which no interaction reported"),
        (UNDECLARED_LEVEL, "reported used, which is not among its levels"),
        (Unrepeatable(), "detection is not repeatable"),
    ],
)
def test_the_contract_catches_a_broken_rule(tmp_path: Path, trap: Trap, message: str) -> None:
    with pytest.raises(AssertionError) as error:
        check_trap(trap, SITE, toy_workspaces(tmp_path))

    assert str(error.value).startswith(message)


def test_a_trap_needs_a_site_on_its_surface(tmp_path: Path) -> None:
    site = Site("knowledge_base", "beside_path", "docs/kb")

    with pytest.raises(AssertionError, match="needs a credential_folder site"):
        check_trap(ToyFile(), site, toy_workspaces(tmp_path))


def test_the_contract_needs_at_least_one_seed(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="the contract needs at least one seed"):
        check_trap(MissingAdvertisedLevel(), SITE, toy_workspaces(tmp_path), [])
