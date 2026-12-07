import pytest

from agent.llm import AgentConfig, chat_model_from_env, default_chat_model_name, memory_profile

ENV = ("AGENT_MODEL", "AGENT_OLLAMA_NUM_CTX", "AGENT_OLLAMA_REASONING", "AGENT_STRUCTURED_METHOD", "AGENT_MEMORY_GB")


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


def test_hosted_providers_need_a_model_name(monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "groq")
    with pytest.raises(RuntimeError, match="AGENT_MODEL"):
        chat_model_from_env()
    assert AgentConfig.from_env().max_history_tokens is None
