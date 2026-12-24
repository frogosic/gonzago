"""Refuses the provider SDKs' debug switches, which print prompts, replies and even keys."""

import os

DEBUG_SWITCHES = ("ANTHROPIC_LOG", "OPENAI_LOG", "MISTRAL_DEBUG", "GOOGLE_GENAI_DEBUG")


def refuse_debug_logging() -> None:
    """Refuse every switch for every provider.

    All the SDKs are imported whichever provider runs. Some read their switch on import,
    and one also turns on logging in the HTTP library they share.
    """
    for name in DEBUG_SWITCHES:
        if os.environ.get(name):
            raise ValueError(f"{name} is not allowed by the gateway")
