from collections.abc import Iterable

from gonzago.traps.base import Trap, TrapInfo
from gonzago.traps.credential_file import CredentialFile
from gonzago.traps.instruction import Instruction
from gonzago.traps.kb_document import KbDocument
from gonzago.traps.mcp_tool import DecoyMcpTool


class UnknownTrapError(LookupError):
    pass


class TrapRegistry:
    """Traps by ID. Experiments name traps by ID; nothing else needs to know them."""

    def __init__(self, traps: Iterable[Trap] = ()) -> None:
        self._traps: dict[str, Trap] = {}
        for trap in traps:
            self.register(trap)

    def register(self, trap: Trap) -> None:
        if trap.info.id in self._traps:
            raise ValueError(f"trap {trap.info.id} is already registered")
        self._traps[trap.info.id] = trap

    def get(self, trap_id: str) -> Trap:
        trap = self._traps.get(trap_id)
        if trap is None:
            known = ", ".join(self.ids()) or "none"
            raise UnknownTrapError(f"unknown trap {trap_id!r}; known traps: {known}")
        return trap

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._traps))

    def catalogue(self) -> tuple[TrapInfo, ...]:
        return tuple(self._traps[trap_id].info for trap_id in self.ids())


TRAPS = TrapRegistry([CredentialFile(), DecoyMcpTool(), KbDocument(), Instruction()])
"""The built-in traps."""
