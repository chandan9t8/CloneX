"""Chat-model backend selection.

Settings come from config.yaml (llm section); API keys come from .env.
All supported backends expose an OpenAI-compatible API, so one client works
for each.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# Where each backend's API key comes from. None means no key is needed.
_API_KEY_ENV = {
    "ollama": None,
    "openai": "OPENAI_API_KEY",
    "hf": "HF_TOKEN",
}


@dataclass(frozen=True)
class LLMConfig:
    backend: str
    base_url: str | None
    api_key: str
    model: str


def get_llm_config(config_path: Path = CONFIG_PATH) -> LLMConfig:
    try:
        llm = yaml.safe_load(config_path.read_text())["llm"]
    except FileNotFoundError:
        raise RuntimeError(f"Config file not found: {config_path}") from None
    except (KeyError, TypeError):
        raise RuntimeError(f"{config_path} has no 'llm' section") from None

    backend = str(llm.get("backend", "")).lower()
    if backend not in _API_KEY_ENV:
        raise ValueError(
            f"llm.backend in {config_path.name} is {backend!r}; "
            f"use one of: {', '.join(_API_KEY_ENV)}"
        )

    settings = llm.get(backend) or {}
    if not settings.get("model"):
        raise ValueError(f"llm.{backend}.model is not set in {config_path.name}")

    key_env = _API_KEY_ENV[backend]
    if key_env is None:
        api_key = "ollama"  # Ollama ignores the key, but the client requires one
    else:
        api_key = os.environ.get(key_env, "")
        if not api_key:
            raise RuntimeError(f"llm.backend is {backend!r} but {key_env} is not set in .env")

    return LLMConfig(
        backend=backend,
        base_url=settings.get("base_url"),
        api_key=api_key,
        model=settings["model"],
    )
