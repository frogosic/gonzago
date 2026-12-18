from typing import Protocol


class AccessPolicy(Protocol):
    """Decides whether an agent may make a call; checked before every tool call."""

    def allows(self, agent_id: str, tool: str) -> bool: ...


class AllowAll:
    def allows(self, agent_id: str, tool: str) -> bool:
        return True
