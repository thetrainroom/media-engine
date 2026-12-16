"""Tests for API endpoints."""


def test_api_version_is_code_owned(tmp_path):
    """api_version is never persisted and a stale value on disk is ignored."""
    import json

    from media_engine.config import DEFAULT_API_VERSION, Settings, load_config_from_file, save_config_to_file

    path = tmp_path / "config.json"
    save_config_to_file(Settings(), config_path=path)
    assert "api_version" not in load_config_from_file(path)

    # A config written by an older engine must not pin the reported version
    stale = load_config_from_file(path)
    stale["api_version"] = "1.0"
    path.write_text(json.dumps(stale))
    loaded = load_config_from_file(path)
    loaded.pop("api_version", None)  # mirrors get_settings()
    assert Settings(**loaded).api_version == DEFAULT_API_VERSION


def test_health(client):
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data
    assert data["api_version"] == "1.1"


def test_extractors_list(client):
    """Test extractors list endpoint."""
    response = client.get("/extractors")
    assert response.status_code == 200

    data = response.json()
    assert "extractors" in data

    names = [e["name"] for e in data["extractors"]]
    assert "metadata" in names
    assert "transcript" in names
    assert "faces" in names
    assert "scenes" in names
    assert "objects" in names
    assert "clip" in names
    assert "ocr" in names


def test_settings_get(client):
    """Test GET /settings endpoint."""
    response = client.get("/settings")
    assert response.status_code == 200

    data = response.json()
    assert data["api_version"] == "1.1"
    assert "whisper_model" in data
    assert "hf_token_set" in data
    assert isinstance(data["hf_token_set"], bool)
    assert "face_sample_fps" in data
    assert "object_detector" in data
    # api 1.1 settings
    assert "clip_default_sample_fps" in data
    assert "motion_features_enabled" in data


def test_batch_clip_sample_fps_validation(client):
    """clip_sample_fps outside [0.1, 10.0] is rejected before any processing."""
    # Below minimum
    response = client.post("/batch", json={"files": ["/nonexistent.mp4"], "clip_sample_fps": 0.05})
    assert response.status_code == 422

    # Above maximum
    response = client.post("/batch", json={"files": ["/nonexistent.mp4"], "clip_sample_fps": 20.0})
    assert response.status_code == 422

    # Valid value passes validation (fails later on file existence, not schema)
    response = client.post("/batch", json={"files": ["/nonexistent.mp4"], "clip_sample_fps": 1.0})
    assert response.status_code == 404


def test_settings_update(client):
    """Test PUT /settings endpoint."""
    # Get current settings
    original = client.get("/settings").json()

    # Update a setting
    response = client.put("/settings", json={"face_sample_fps": 2.5})
    assert response.status_code == 200

    data = response.json()
    assert data["face_sample_fps"] == 2.5

    # Restore original
    client.put("/settings", json={"face_sample_fps": original["face_sample_fps"]})


def test_settings_v11_roundtrip(client):
    """The api-1.1 settings update, persist, and clear correctly."""
    original = client.get("/settings").json()

    response = client.put("/settings", json={"clip_default_sample_fps": 1.5, "motion_features_enabled": False})
    assert response.status_code == 200
    data = response.json()
    assert data["clip_default_sample_fps"] == 1.5
    assert data["motion_features_enabled"] is False

    # Out-of-range default rate is rejected
    response = client.put("/settings", json={"clip_default_sample_fps": 50.0})
    assert response.status_code == 422

    # Explicit null clears back to per-scene mode
    response = client.put("/settings", json={"clip_default_sample_fps": None})
    assert response.status_code == 200
    assert response.json()["clip_default_sample_fps"] is None

    # Restore original
    client.put(
        "/settings",
        json={
            "clip_default_sample_fps": original["clip_default_sample_fps"],
            "motion_features_enabled": original["motion_features_enabled"],
        },
    )


def test_config_and_log_paths_follow_the_environment(tmp_path, monkeypatch):
    """An app that starts its own engine gives it its own settings and log file."""
    from media_engine.config import (
        DEFAULT_CONFIG_PATH,
        DEFAULT_LOG_PATH,
        Settings,
        get_config_path,
        get_log_path,
        load_config_from_file,
        save_config_to_file,
    )

    monkeypatch.delenv("MEDIA_ENGINE_CONFIG", raising=False)
    monkeypatch.delenv("MEDIA_ENGINE_LOG", raising=False)
    assert get_config_path() == DEFAULT_CONFIG_PATH
    assert get_log_path() == DEFAULT_LOG_PATH

    config = tmp_path / "editor" / "engine-config.json"
    monkeypatch.setenv("MEDIA_ENGINE_CONFIG", str(config))
    monkeypatch.setenv("MEDIA_ENGINE_LOG", str(tmp_path / "engine.log"))
    assert get_config_path() == config
    assert get_log_path() == tmp_path / "engine.log"

    save_config_to_file(Settings(clip_model="SigLIP2-B-16"))
    assert config.exists()
    assert load_config_from_file()["clip_model"] == "SigLIP2-B-16"


def test_health_reports_the_instance(client, monkeypatch):
    """/health names the instance the app gave the engine, so it can recognise it."""
    monkeypatch.delenv("MEDIA_ENGINE_INSTANCE", raising=False)
    assert client.get("/health").json()["instance"] is None

    monkeypatch.setenv("MEDIA_ENGINE_INSTANCE", "manager-1234")
    assert client.get("/health").json()["instance"] == "manager-1234"


def test_shutdown_needs_the_instance(client, monkeypatch):
    """An engine started with an instance id ignores other apps' shutdown requests."""
    monkeypatch.setenv("MEDIA_ENGINE_INSTANCE", "manager-1234")
    assert client.post("/shutdown").status_code == 403
    assert client.post("/shutdown", headers={"X-Engine-Instance": "editor-5678"}).status_code == 403


def test_check_models_rejects_unknown_models(client):
    """A selection naming an unknown model is refused before anything loads."""
    response = client.post("/check-models", json={"models": ["whisper_large", "nonsense"]})
    assert response.status_code == 400
    assert "nonsense" in response.json()["detail"]


def test_check_models_selection_loads_only_those(monkeypatch):
    """Only the selected models are checked, and CLIP loads the requested model."""
    import sys
    import types

    from media_engine.routers import models as models_router

    loaded: list[str | None] = []
    encoded: list[str] = []

    def fake_backend(name=None):
        loaded.append(name)
        return types.SimpleNamespace(encode_text=encoded.append)

    fake_clip = types.SimpleNamespace(get_clip_backend=fake_backend)
    monkeypatch.setitem(sys.modules, "media_engine.extractors.clip", fake_clip)
    monkeypatch.setattr(models_router, "unload_clip_model", lambda: None)

    models_router._run_model_checks("t1", {"clip"}, "SigLIP2-B-16")

    assert models_router._model_check_status["t1"] == "complete"
    assert set(models_router._model_check_results["t1"]["results"]) == {"clip"}
    assert loaded == ["SigLIP2-B-16"]
    # The weights are loaded (lazy backends only load when used)
    assert encoded == ["a photo"]


def test_check_models_without_selection_skips_diarization(monkeypatch):
    """Diarization needs a token, so it is only checked when asked for."""
    import sys
    import types

    from media_engine.routers import models as models_router

    fake_clip = types.SimpleNamespace(get_clip_backend=lambda name=None: types.SimpleNamespace(encode_text=lambda t: None))
    monkeypatch.setitem(sys.modules, "media_engine.extractors.clip", fake_clip)
    monkeypatch.setattr(models_router, "unload_clip_model", lambda: None)
    checked: list[str] = []
    monkeypatch.setattr(models_router, "_check_diarization", lambda: checked.append("diarization"))

    models_router._run_model_checks("t2", {"clip"}, None)
    assert checked == []
    models_router._run_model_checks("t3", {"diarization"}, None)
    assert checked == ["diarization"]
    assert models_router._model_check_results["t3"]["results"]["diarization"]["canLoad"] is True


def test_diarization_check_names_a_missing_token(monkeypatch):
    from media_engine.routers import models as models_router

    monkeypatch.setattr(
        "media_engine.config.get_settings",
        lambda: __import__("types").SimpleNamespace(hf_token=None, diarization_model="x/y"),
    )
    models_router._run_model_checks("t4", {"diarization"}, None)
    result = models_router._model_check_results["t4"]["results"]["diarization"]
    assert result["canLoad"] is False
    assert "token" in result["error"]
