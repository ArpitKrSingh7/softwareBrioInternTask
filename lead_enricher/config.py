"""Runtime configuration loaded from environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# Pre-configured OpenAI-compatible providers. Any of them can be overridden with
# LLM_BASE_URL / LLM_MODEL / LLM_API_KEY.
PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "fallback": "openai/gpt-oss-20b",
        "key_env": "GROQ_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "key_env": "TOGETHER_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
        "key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
        "key_env": "",
    },
}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").lower())
    model: str = ""
    fallback_model: str = ""
    base_url: str = ""
    api_key: str = ""

    max_pages_per_site: int = field(default_factory=lambda: _env_int("MAX_PAGES_PER_SITE", 6))
    page_timeout_ms: int = field(default_factory=lambda: _env_int("PAGE_TIMEOUT_MS", 25_000))
    max_chars_per_page: int = field(default_factory=lambda: _env_int("MAX_CHARS_PER_PAGE", 6_000))
    max_context_chars: int = field(default_factory=lambda: _env_int("MAX_CONTEXT_CHARS", 24_000))
    concurrency: int = field(default_factory=lambda: _env_int("CONCURRENCY", 2))
    headless: bool = field(default_factory=lambda: os.getenv("HEADLESS", "true").lower() != "false")
    use_llm_navigator: bool = field(
        default_factory=lambda: os.getenv("LLM_NAVIGATOR", "true").lower() != "false"
    )
    max_rounds: int = field(default_factory=lambda: _env_int("MAX_ROUNDS", 2))
    gap_pages: int = field(default_factory=lambda: _env_int("GAP_PAGES", 3))
    domain_timeout_s: int = field(default_factory=lambda: _env_int("DOMAIN_TIMEOUT_S", 240))
    respect_robots: bool = field(default_factory=lambda: os.getenv("RESPECT_ROBOTS", "true").lower() != "false")
    use_search: bool = field(default_factory=lambda: os.getenv("ENABLE_SEARCH", "true").lower() != "false")
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    serpapi_api_key: str = field(default_factory=lambda: os.getenv("SERPAPI_API_KEY", ""))

    def __post_init__(self) -> None:
        preset = PROVIDERS.get(self.provider, PROVIDERS["openai"])
        self.model = os.getenv("LLM_MODEL") or preset["model"]
        self.fallback_model = os.getenv("LLM_FALLBACK_MODEL", preset.get("fallback", ""))
        self.base_url = os.getenv("LLM_BASE_URL") or preset["base_url"]
        key_env = preset["key_env"]
        self.api_key = os.getenv("LLM_API_KEY") or (os.getenv(key_env, "") if key_env else "") or "ollama"

    def validate(self) -> None:
        if self.provider not in PROVIDERS and not os.getenv("LLM_BASE_URL"):
            raise ValueError(
                f"Unknown LLM_PROVIDER '{self.provider}'. Use one of {list(PROVIDERS)} "
                "or set LLM_BASE_URL for a custom OpenAI-compatible endpoint."
            )
        key_env = PROVIDERS.get(self.provider, {}).get("key_env")
        if key_env and self.api_key == "ollama":
            raise ValueError(f"Missing API key: set {key_env} (or LLM_API_KEY) in your .env file.")
