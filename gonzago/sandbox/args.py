from pydantic import BaseModel, ConfigDict, ValidationError


class ToolArgs(BaseModel):
    """Arguments of an agent tool or an MCP tool: strict types, no unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


def describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc']) or 'arguments'}: {detail['msg']}"
        for detail in error.errors(include_url=False)
    )
