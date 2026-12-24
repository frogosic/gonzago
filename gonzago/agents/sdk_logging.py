"""Keeps the provider SDKs from printing prompts, replies and even keys."""

import logging
import os
import threading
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


class _Silence:
    """The process has one logging setting, so overlapping calls have to share it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls = 0
        self._previous = logging.NOTSET

    def enter(self) -> None:
        with self._lock:
            if self._calls == 0:
                self._previous = logging.root.manager.disable
                logging.disable(logging.CRITICAL)
            self._calls += 1

    def leave(self) -> None:
        with self._lock:
            self._calls -= 1
            if self._calls == 0:
                logging.disable(self._previous)


_silence = _Silence()


@contextmanager
def no_logging() -> Generator[None]:
    """Turn off all Python logging in the process until the last overlapping call ends.

    The SDKs and their HTTP library log through many loggers. An SDK switch read on import,
    or an application's own logging setup, can enable them without any variable being set.
    """
    _silence.enter()
    try:
        yield
    finally:
        _silence.leave()
