import pytest

from agent.llm import AgentConfig, chat_model_from_env, default_chat_model_name, memory_profile

ENV = ("AGENT_MODEL", "AGENT_OLLAMA_NUM_CTX", "AGENT_OLLAMA_REASONING", "AGENT_STRUCTURED_METHOD", "AGENT_MEMORY_GB",
       "GROQ_API_KEY", "AGENT_REASONING_EFFORT", "AGENT_BASE_URL")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AGENT_PROVIDER", "ollama")


@pytest.mark.parametrize("gb,model,ctx", [("8", "qwen3.5:4b", 8192), ("16", "qwen3.5:4b", 16384), ("32", "qwen3.5:9b", 16384)])
def test_memory_profile_picks_model_and_context(monkeypatch, gb, model, ctx):
    monkeypatch.setenv("AGENT_MEMORY_GB", gb)
    profile = memory_profile()
    assert (profile.model, profile.num_ctx) == (model, ctx)


def test_ollama_defaults_for_an_8gb_mac(monkeypatch):
    monkeypatch.setenv("AGENT_MEMORY_GB", "8")
    model = chat_model_from_env()
    assert model.model == "qwen3.5:4b" and model.num_ctx == 8192
    assert model.reasoning is False and model.keep_alive == "30m" and model.temperature == 0
    config = AgentConfig.from_env()
    assert config.structured_method == "json_schema"
    assert config.max_history_tokens == 8192 - 2500
    assert default_chat_model_name() == "qwen3.5:4b"


def test_ollama_options_can_be_changed(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "llama3.1:8b")
    monkeypatch.setenv("AGENT_OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("AGENT_OLLAMA_REASONING", "auto")
    model = chat_model_from_env()
    assert model.model == "llama3.1:8b" and model.num_ctx == 4096 and model.reasoning is None
    assert default_chat_model_name() == "llama3.1:8b"


def test_hosted_providers_without_a_default_need_a_model_name(monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "anthropic")
    with pytest.raises(RuntimeError, match="AGENT_MODEL"):
        chat_model_from_env()
    assert AgentConfig.from_env().max_history_tokens is None


def test_groq_key_switches_to_the_remote_open_model(monkeypatch):
    from agent.llm import is_local

    monkeypatch.delenv("AGENT_PROVIDER", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    model = chat_model_from_env()
    assert type(model).__name__ == "ChatGroq" and model.model_name == "openai/gpt-oss-120b"
    assert model.reasoning_effort == "low" and model.max_retries == 3 and model.temperature < 1e-6  # Groq rejects exactly 0
    assert not is_local() and default_chat_model_name() == "openai/gpt-oss-120b"
    config = AgentConfig.from_env()
    assert config.structured_method == "function_calling" and config.max_history_tokens is None


def test_without_a_groq_key_the_local_model_is_used(monkeypatch):
    monkeypatch.delenv("AGENT_PROVIDER", raising=False)
    monkeypatch.setenv("AGENT_MEMORY_GB", "8")
    assert type(chat_model_from_env()).__name__ == "ChatOllama"
