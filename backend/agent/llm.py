"""Chat model and limits, chosen through environment variables.

AGENT_PROVIDER     ollama (default), groq, openai or anthropic
AGENT_MODEL        model name for that provider; required except for ollama (defaults to qwen3:8b)
AGENT_OLLAMA_NUM_CTX     context window requested from Ollama, in tokens (default 32768). Ollama's own
                         default is about 4096, which silently cuts off agent conversations.
AGENT_OLLAMA_REASONING   true (default): Qwen3's thinking runs and is kept out of the answer text;
                         false: thinking off (faster); auto: send nothing, for models that cannot think
AGENT_MAX_TOOL_ROUNDS, AGENT_MAX_VERIFY_RETRIES, AGENT_MAX_TOKENS, AGENT_MAX_COST_USD
AGENT_PRICE_INPUT_PER_MTOK, AGENT_PRICE_OUTPUT_PER_MTOK   dollars per million tokens, for cost estimates
AGENT_STRUCTURED_METHOD   how the final answer is requested: json_schema or function_calling.
                          Defaults per provider (Anthropic rejects forced tool calls on current models).

Very small local models (such as llama3.2, about 3 billion parameters) call tools unreliably.
qwen3:8b fits a 16 GB Mac; qwen3:14b or qwen3:30b-a3b suit 32 GB or more.
"""

import os
from dataclasses import dataclass
from typing import Optional

from langchain_core.language_models import BaseChatModel

DEFAULT_MODELS = {"ollama": "qwen3:8b"}
STRUCTURED_METHODS = {"anthropic": "json_schema", "openai": "json_schema", "ollama": "json_schema", "groq": "function_calling"}


def _env_float(name: str) -> Optional[float]:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else None


@dataclass(frozen=True)
class AgentConfig:
    max_tool_rounds: int = 6
    max_verify_retries: int = 1
    max_tokens: int = 100_000
    max_cost_usd: Optional[float] = None
    price_input_per_mtok: Optional[float] = None
    price_output_per_mtok: Optional[float] = None
    structured_method: Optional[str] = None  # None: the integration's own default

    @classmethod
    def from_env(cls) -> "AgentConfig":
        return cls(
            max_tool_rounds=int(os.getenv("AGENT_MAX_TOOL_ROUNDS", 6)),
            max_verify_retries=int(os.getenv("AGENT_MAX_VERIFY_RETRIES", 1)),
            max_tokens=int(os.getenv("AGENT_MAX_TOKENS", 100_000)),
            max_cost_usd=_env_float("AGENT_MAX_COST_USD"),
            price_input_per_mtok=_env_float("AGENT_PRICE_INPUT_PER_MTOK"),
            price_output_per_mtok=_env_float("AGENT_PRICE_OUTPUT_PER_MTOK"),
            structured_method=os.getenv("AGENT_STRUCTURED_METHOD") or STRUCTURED_METHODS.get(_provider()),
        )

    def cost(self, input_tokens: int, output_tokens: int) -> Optional[float]:
        if self.price_input_per_mtok is None or self.price_output_per_mtok is None:
            return None
        return (input_tokens * self.price_input_per_mtok + output_tokens * self.price_output_per_mtok) / 1_000_000


def _provider() -> str:
    return os.getenv("AGENT_PROVIDER", "ollama").strip().lower()


def chat_model_from_env() -> BaseChatModel:
    from langchain.chat_models import init_chat_model

    provider = _provider()
    model = os.getenv("AGENT_MODEL") or DEFAULT_MODELS.get(provider)
    if not model:
        raise RuntimeError(f"Set AGENT_MODEL to a {provider} model name that supports tool calling.")
    return init_chat_model(model, model_provider=provider, temperature=0, **_provider_options(provider))


def _provider_options(provider: str) -> dict:
    if provider != "ollama":
        return {}
    options: dict = {"num_ctx": int(os.getenv("AGENT_OLLAMA_NUM_CTX", 32768))}
    reasoning = os.getenv("AGENT_OLLAMA_REASONING", "true").strip().lower()
    if reasoning in ("true", "false"):
        # Left unset, thinking models put <think> text inside the answer, which breaks the structured answer.
        options["reasoning"] = reasoning == "true"
    return options
