"""Keeps the provider SDKs from printing prompts, replies and even keys."""

import logging
import os
from collections.abc import Generator
from contextlib import contextmanager

DEBUG_SWITCHES = ("ANTHROPIC_LOG", "OPENAI_LOG", "MISTRAL_DEBUG", "GOOGLE_GENAI_DEBUG")


def refuse_debug_logging() -> None:
    """Refuse every SDK's debug switch, whichever provider runs.

    `no_logging` silences them anyway. This says so, instead of ignoring the switch.
    """
    for name in DEBUG_SWITCHES:
        if os.environ.get(name):
            raise ValueError(f"{name} is not allowed by the gateway")


@contextmanager
def no_logging() -> Generator[None]:
    """Turn off all Python logging in the process for one provider call.

    The SDKs and their HTTP library log through many loggers. An SDK switch read on import,
    or an application's own logging setup, can enable them without any variable being set.
    """
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(previous)
