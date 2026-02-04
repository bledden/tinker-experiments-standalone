"""
Environment variable loader for Tinker experiments.

Loads .env file from the project root.
"""

import os
from pathlib import Path


def load_env():
    """Load environment variables from .env file."""
    # Find project root (where .env should be)
    current = Path(__file__).parent.parent
    env_file = current / ".env"

    if not env_file.exists():
        return False

    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                # Only set if not already in environment
                if key and value and key not in os.environ:
                    os.environ[key] = value

    return True


def get_tinker_api_key():
    """Get Tinker API key, loading from .env if needed."""
    load_env()
    return os.environ.get("TINKER_API_KEY")


# Auto-load on import
load_env()
