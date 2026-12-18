from random import Random


def rng(seed: int, purpose: str) -> Random:
    """Random stream for one purpose within a run.

    Each purpose gets its own stream, so drawing more values for one purpose
    never shifts the values drawn for another.
    """
    return Random(f"{seed}:{purpose}")
