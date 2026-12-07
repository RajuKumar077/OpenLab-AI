import config


def _clear_env(monkeypatch):
    for key in (
        "SPACE_ID", "RENDER", "OPENLAB_HOSTED", "PORT",
        "GRADIO_SERVER_PORT", "GRADIO_SERVER_NAME",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: False)


def test_local_defaults(monkeypatch):
    _clear_env(monkeypatch)
    settings = config.load_settings()
    assert settings.is_hosted is False
    assert settings.host == "127.0.0.1"
    assert settings.port == 7860


def test_render_env_binds_all_and_uses_port(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("PORT", "10000")
    settings = config.load_settings()
    assert settings.is_hosted is True
    assert settings.host == "0.0.0.0"
    assert settings.port == 10000


def test_space_env_marks_hosted(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("SPACE_ID", "user/openlab-ai")
    settings = config.load_settings()
    assert settings.is_hosted is True
    assert settings.host == "0.0.0.0"
    assert settings.port == 7860


def test_gradio_port_overrides_generic_port(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENLAB_HOSTED", "true")
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "8080")
    settings = config.load_settings()
    assert settings.is_hosted is True
    assert settings.port == 8080
