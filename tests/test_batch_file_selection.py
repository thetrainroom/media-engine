"""One batch may mix files that need Whisper, Qwen or both: the per-file
lists pick which files each model sees, and audio files never go to Qwen."""

import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import media_engine.extractors as extractors
from media_engine.main import app

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _make(path, args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args, str(path)], check=True)
    return str(path)


@pytest.fixture
def files(tmp_path):
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=2"]
    picture = ["-f", "lavfi", "-i", "color=c=gray:s=64x64:d=2:r=25"]
    return {
        "talk": _make(tmp_path / "talk.mp4", [*picture, *tone, "-shortest", "-pix_fmt", "yuv420p"]),
        "drone": _make(tmp_path / "drone.mp4", [*picture, "-pix_fmt", "yuv420p"]),
        "voice": _make(tmp_path / "voice.wav", tone),
    }


@pytest.fixture
def calls(monkeypatch):
    seen = {"visual": [], "transcript": []}

    def qwen(path, **_):
        seen["visual"].append(path)
        return SimpleNamespace(summary={}, descriptions=["a grey picture"])

    def whisper(path, **_):
        seen["transcript"].append(path)
        return None

    monkeypatch.setattr(extractors, "extract_objects_qwen", qwen)
    monkeypatch.setattr(extractors, "extract_transcript", whisper)
    monkeypatch.setattr(extractors, "unload_qwen_model", lambda: None)
    monkeypatch.setattr(extractors, "unload_whisper_model", lambda: None)
    return seen


def _run(client, body):
    r = client.post("/batch", json=body)
    assert r.status_code == 200, r.text
    batch_id = r.json()["batch_id"]
    for _ in range(120):
        status = client.get(f"/batch/{batch_id}").json()
        if status["status"] in ("completed", "failed"):
            return status
        time.sleep(0.25)
    pytest.fail("batch did not finish")


def test_each_model_sees_only_its_files(files, calls):
    status = _run(
        TestClient(app),
        {
            "files": list(files.values()),
            "enable_metadata": True,
            "enable_visual": True,
            "enable_transcript": True,
            "transcript_files": [files["talk"], files["voice"]],
            "visual_files": [files["talk"], files["drone"]],
        },
    )
    assert status["status"] == "completed"
    assert sorted(calls["visual"]) == sorted([files["talk"], files["drone"]])
    assert sorted(calls["transcript"]) == sorted([files["talk"], files["voice"]])
    assert all(f["status"] != "failed" for f in status["files"]), status["files"]


def test_audio_files_are_never_described(files, calls):
    status = _run(
        TestClient(app),
        {"files": [files["voice"], files["drone"]], "enable_metadata": True, "enable_visual": True},
    )
    assert calls["visual"] == [files["drone"]]
    voice = next(f for f in status["files"] if f["file"] == files["voice"])
    assert voice["status"] != "failed"
    assert voice["extractor_status"].get("visual") == "skipped"
