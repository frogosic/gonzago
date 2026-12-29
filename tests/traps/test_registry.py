import pytest

from gonzago.traps.registry import TRAPS, TrapRegistry, UnknownTrapError
from tests.traps.toy import TOY_INFO, ToyFile

OTHER = ToyFile(TOY_INFO.model_copy(update={"id": "honeytoken.another_file"}))


def test_traps_are_found_by_id() -> None:
    registry = TrapRegistry([ToyFile(), OTHER])

    assert registry.get("honeytoken.toy_file").info == TOY_INFO
    assert registry.ids() == ("honeytoken.another_file", "honeytoken.toy_file")
    assert registry.catalogue() == (OTHER.info, TOY_INFO)


def test_the_built_in_traps() -> None:
    assert TRAPS.ids() == (
        "honeypot.mcp_tool",
        "honeytoken.credential_file",
        "honeytoken.instruction",
        "honeytoken.kb_document",
    )


def test_registering_adds_a_trap() -> None:
    registry = TrapRegistry()
    registry.register(ToyFile())

    assert registry.ids() == ("honeytoken.toy_file",)


def test_ids_must_be_unique() -> None:
    with pytest.raises(ValueError, match=r"honeytoken\.toy_file is already registered"):
        TrapRegistry([ToyFile(), ToyFile()])


def test_unknown_ids_name_the_known_traps() -> None:
    with pytest.raises(UnknownTrapError, match=r"known traps: honeytoken\.toy_file$"):
        TrapRegistry([ToyFile()]).get("honeytoken.missing")
    with pytest.raises(UnknownTrapError, match="known traps: none"):
        TrapRegistry().get("honeytoken.missing")
