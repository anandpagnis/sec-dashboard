"""Chat model, memory profile and limits, chosen through environment variables.

Recommended: a free remote open-source model on Groq, so the laptop runs no model at all. Set
GROQ_API_KEY (free at console.groq.com) and the app uses openai/gpt-oss-120b automatically; it was the
only free Groq model that produced valid plans and cited answers in testing (gpt-oss-20b and
qwen3.8-27b returned malformed tool calls). Without a key, a local Ollama model is used, sized to the
machine's memory (see MemoryProfile).

AGENT_PROVIDER            groq (default when GROQ_API_KEY is set), ollama (otherwise), openai or anthropic;
                          openai with AGENT_BASE_URL works with any OpenAI-compatible host (for example OpenRouter)
AGENT_MODEL               model name; defaults to openai/gpt-oss-120b on Groq, or from the memory profile on Ollama
AGENT_REASONING_EFFORT    low (default), medium or high, for gpt-oss models: low is fastest
AGENT_BASE_URL            base URL of an OpenAI-compatible API, with AGENT_PROVIDER=openai
AGENT_MEMORY_GB           pretend the machine has this much memory (for testing profiles)
AGENT_OLLAMA_NUM_CTX      context window requested from Ollama, in tokens (default from the profile)
AGENT_OLLAMA_REASONING    false (default): no "thinking" step, much faster on a laptop;
                          true: the model thinks first, kept out of the answer; auto: send nothing
AGENT_OLLAMA_KEEP_ALIVE   how long Ollama keeps the model loaded between questions (default 30m)
OLLAMA_BASE_URL           default http://127.0.0.1:11434
AGENT_MAX_TOOL_ROUNDS, AGENT_MAX_VERIFY_RETRIES, AGENT_MAX_TOKENS, AGENT_MAX_COST_USD
AGENT_PRICE_INPUT_PER_MTOK, AGENT_PRICE_OUTPUT_PER_MTOK   dollars per million tokens, for cost estimates
AGENT_STRUCTURED_METHOD   json_schema or function_calling; defaults per provider
"""

import os
import platform
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from langchain_core.language_models import BaseChatModel

STRUCTURED_METHODS = {"anthropic": "json_schema", "openai": "json_schema", "ollama": "json_schema", "groq": "function_calling"}
REMOTE_DEFAULTS = {"groq": "openai/gpt-oss-120b"}
RESERVED_TOKENS = 2500  # room for the system prompt, tool descriptions and the reply


@dataclass(frozen=True)
class MemoryProfile:
    """Model and context window that fit comfortably next to macOS and a browser."""

    name: str
    memory_gb: Optional[float]
    model: str
    num_ctx: int


@lru_cache(maxsize=1)
def total_memory_gb() -> Optional[float]:
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2).stdout
            return int(out.strip()) / 1024 ** 3
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 ** 2
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def memory_profile() -> MemoryProfile:
    override = os.getenv("AGENT_MEMORY_GB")
    gb = float(override) if override else total_memory_gb()
    if gb is None or gb <= 12:   # 8 GB Macs, or unknown: smallest comfortable setup
        return MemoryProfile("small", gb, "qwen3.5:4b", 8192)
    if gb <= 24:                 # 16 GB Macs
        return MemoryProfile("medium", gb, "qwen3.5:4b", 16384)
    return MemoryProfile("large", gb, "qwen3.5:9b", 16384)


def _env_float(name: str) -> Optional[float]:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else None


def _provider() -> str:
    explicit = os.getenv("AGENT_PROVIDER")
    if explicit:
        return explicit.strip().lower()
    return "groq" if os.getenv("GROQ_API_KEY") else "ollama"


def provider_name() -> str:
    return _provider()


def is_local() -> bool:
    return _provider() == "ollama"


def ollama_num_ctx() -> int:
    return int(os.getenv("AGENT_OLLAMA_NUM_CTX") or memory_profile().num_ctx)


def default_chat_model_name() -> str:
    """The chat model name in use, so the Local Filing Q&A can share it (one model loaded at a time)."""
    provider = _provider()
    return os.getenv("AGENT_MODEL") or REMOTE_DEFAULTS.get(provider) or memory_profile().model


@dataclass(frozen=True)
class AgentConfig:
    max_tool_rounds: int = 6
    max_verify_retries: int = 1
    max_tokens: int = 100_000
    max_cost_usd: Optional[float] = None
    price_input_per_mtok: Optional[float] = None
    price_output_per_mtok: Optional[float] = None
    structured_method: Optional[str] = None   # None: the integration's own default
    max_history_tokens: Optional[int] = None  # trim older turns to fit the context window; None: no trimming
    entailment_check: bool = False            # ask the model whether cited text supports each text claim

    @classmethod
    def from_env(cls) -> "AgentConfig":
        provider = _provider()
        return cls(
            max_tool_rounds=int(os.getenv("AGENT_MAX_TOOL_ROUNDS", 6)),
            max_verify_retries=int(os.getenv("AGENT_MAX_VERIFY_RETRIES", 1)),
            max_tokens=int(os.getenv("AGENT_MAX_TOKENS", 100_000)),
            max_cost_usd=_env_float("AGENT_MAX_COST_USD"),
            price_input_per_mtok=_env_float("AGENT_PRICE_INPUT_PER_MTOK"),
            price_output_per_mtok=_env_float("AGENT_PRICE_OUTPUT_PER_MTOK"),
            structured_method=os.getenv("AGENT_STRUCTURED_METHOD") or STRUCTURED_METHODS.get(provider),
            max_history_tokens=ollama_num_ctx() - RESERVED_TOKENS if provider == "ollama" else None,
            entailment_check=os.getenv("AGENT_ENTAILMENT_CHECK", "true").strip().lower() == "true",
        )

    def cost(self, input_tokens: int, output_tokens: int) -> Optional[float]:
        if self.price_input_per_mtok is None or self.price_output_per_mtok is None:
            return None
        return (input_tokens * self.price_input_per_mtok + output_tokens * self.price_output_per_mtok) / 1_000_000


def chat_model_from_env() -> BaseChatModel:
    from langchain.chat_models import init_chat_model

    provider = _provider()
    model = os.getenv("AGENT_MODEL") or REMOTE_DEFAULTS.get(provider) or (memory_profile().model if provider == "ollama" else None)
    if not model:
        raise RuntimeError(f"Set AGENT_MODEL to a {provider} model name that supports tool calling.")
    return init_chat_model(model, model_provider=provider, temperature=0, **_provider_options(provider))


def _provider_options(provider: str) -> dict:
    model = os.getenv("AGENT_MODEL") or REMOTE_DEFAULTS.get(provider, "")
    if provider == "groq":
        options: dict = {"max_retries": 3}  # the free tier answers 429 when a minute's token budget is used up
        if "gpt-oss" in model:
            options["reasoning_effort"] = os.getenv("AGENT_REASONING_EFFORT", "low")
        return options
    if provider == "openai" and os.getenv("AGENT_BASE_URL"):
        return {"base_url": os.getenv("AGENT_BASE_URL"), "max_retries": 3}
    if provider != "ollama":
        return {}
    from sec_client import ollama_base_url

    options: dict = {
        "num_ctx": ollama_num_ctx(),
        "keep_alive": os.getenv("AGENT_OLLAMA_KEEP_ALIVE", "30m"),
        "base_url": ollama_base_url(),
    }
    reasoning = os.getenv("AGENT_OLLAMA_REASONING", "false").strip().lower()
    if reasoning in ("true", "false"):
        # Left unset, thinking models put <think> text inside the answer, which breaks the structured answer.
        options["reasoning"] = reasoning == "true"
    return options
