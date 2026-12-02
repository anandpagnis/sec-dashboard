import pytest

from agent.llm import AgentConfig, chat_model_from_env


def test_ollama_defaults_to_qwen3_with_a_large_context(monkeypatch):
    for name in ("AGENT_MODEL", "AGENT_OLLAMA_NUM_CTX", "AGENT_OLLAMA_REASONING", "AGENT_STRUCTURED_METHOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AGENT_PROVIDER", "ollama")
    model = chat_model_from_env()
    assert model.model == "qwen3:8b"
    assert model.num_ctx == 32768 and model.reasoning is True and model.temperature == 0
    assert AgentConfig.from_env().structured_method == "json_schema"


def test_ollama_options_can_be_changed(monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "ollama")
    monkeypatch.setenv("AGENT_MODEL", "llama3.1:8b")
    monkeypatch.setenv("AGENT_OLLAMA_NUM_CTX", "16384")
    monkeypatch.setenv("AGENT_OLLAMA_REASONING", "auto")
    model = chat_model_from_env()
    assert model.model == "llama3.1:8b" and model.num_ctx == 16384 and model.reasoning is None


def test_hosted_providers_need_a_model_name(monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "groq")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="AGENT_MODEL"):
        chat_model_from_env()
