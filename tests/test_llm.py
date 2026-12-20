import pytest

from brain.llm import CONFIG_PATH, get_llm_config


def _write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_repo_config_loads():
    cfg = get_llm_config(CONFIG_PATH)
    assert cfg.backend in {"ollama", "openai", "hf"}
    assert cfg.model


def test_ollama_backend(tmp_path):
    path = _write(tmp_path, """
llm:
  backend: ollama
  ollama: {base_url: "http://localhost:11434/v1", model: "qwen2.5:7b"}
""")
    cfg = get_llm_config(path)
    assert cfg.model == "qwen2.5:7b"
    assert cfg.base_url == "http://localhost:11434/v1"
    assert cfg.api_key == "ollama"


def test_openai_backend_reads_key_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    path = _write(tmp_path, "llm:\n  backend: openai\n  openai: {model: gpt-4o-mini}\n")
    cfg = get_llm_config(path)
    assert cfg.api_key == "sk-test"
    assert cfg.base_url is None


def test_missing_api_key_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    path = _write(tmp_path, "llm:\n  backend: hf\n  hf: {model: some/model}\n")
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        get_llm_config(path)


def test_unknown_backend_errors(tmp_path):
    path = _write(tmp_path, "llm:\n  backend: claude\n")
    with pytest.raises(ValueError, match="ollama, openai, hf"):
        get_llm_config(path)


def test_missing_model_errors(tmp_path):
    path = _write(tmp_path, "llm:\n  backend: ollama\n  ollama: {}\n")
    with pytest.raises(ValueError, match="model"):
        get_llm_config(path)


def test_missing_file_errors(tmp_path):
    with pytest.raises(RuntimeError, match="not found"):
        get_llm_config(tmp_path / "nope.yaml")
