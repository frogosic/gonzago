"""Helpers for experiments already saved on disk."""

import sqlite3
from contextlib import closing
from pathlib import Path


def drop_ending_hashes(root: Path) -> None:
    """Leave the index as it was for experiments saved before endings were hashed."""
    with closing(sqlite3.connect(root / "index.sqlite")) as db, db:
        db.execute("DROP TABLE endings")
