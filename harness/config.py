"""Project settings and API keys.

This is the only module that reads environment variables. Other modules
import from here, so a missing key fails early with a clear message.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains the "harness" package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load KEY=value pairs from .env into this process's environment.
load_dotenv(PROJECT_ROOT / ".env")

# OpenAI-compatible endpoint for the agent under test. Groq by default;
# set AGENT_BASE_URL in .env to test the same agent on another provider.
AGENT_BASE_URL = os.getenv("AGENT_BASE_URL", "https://api.groq.com/openai/v1")


def get_api_key(name: str) -> str:
    """Return the API key stored in environment variable `name`.

    Keys are read when needed, not at import time, so scripts that never
    call an API (like compare.py later) run without any keys.
    """
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and add your key."
        )
    return value