from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError


class ToolArgs(BaseModel):
    """Arguments of an agent tool or an MCP tool: strict types, no unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


def parameters(args: type[ToolArgs]) -> dict[str, JsonValue]:
    """JSON schema of the arguments, with nested models written in place.

    Model servers differ in whether they follow references inside a tool's schema.
    """
    schema: dict[str, JsonValue] = args.model_json_schema()
    definitions = schema.pop("$defs", {})
    assert isinstance(definitions, dict)
    return {name: _in_place(value, definitions) for name, value in schema.items()}


def _in_place(node: JsonValue, definitions: dict[str, JsonValue]) -> JsonValue:
    if isinstance(node, list):
        return [_in_place(item, definitions) for item in node]
    if not isinstance(node, dict):
        return node
    fields = {name: _in_place(value, definitions) for name, value in node.items()}
    reference = fields.pop("$ref", None)
    if not isinstance(reference, str):
        return fields
    target = _in_place(definitions[reference.removeprefix("#/$defs/")], definitions)
    assert isinstance(target, dict)
    return {**target, **fields}


def describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc']) or 'arguments'}: {detail['msg']}"
        for detail in error.errors(include_url=False)
    )
