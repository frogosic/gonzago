"""Resolve an experiment path or the packaged smoke experiment."""

from pathlib import Path

PACKAGED_SMOKE = Path(__file__).with_name("smoke.yaml")
_PACKAGED = {"smoke": PACKAGED_SMOKE}


def resolve_experiment(name_or_path: str) -> Path:
    """Return an existing experiment file, or the packaged experiment of that name."""
    path = Path(name_or_path)
    if path.is_file():
        return path
    packaged = _PACKAGED.get(name_or_path)
    if packaged is not None and packaged.is_file():
        return packaged
    if path.exists():
        raise ValueError(f"{name_or_path} is not an experiment file")
    raise ValueError(f"experiment not found: {name_or_path}")
