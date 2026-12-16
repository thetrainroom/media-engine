"""Tests for transcription extractor."""

import os

import pytest

from media_engine.extractors.transcribe import (
    MLX_WHISPER_REPO_OVERRIDES,
    cpu_whisper_model_name,
    extract_audio,
    extract_transcript,
)

# Use a video with speech for transcription tests
SPEECH_VIDEO = os.path.join(os.path.dirname(__file__), "..", "test_data", "video", "sample_with_speech.MP4")


@pytest.fixture
def video_with_audio():
    """Get path to video file with audio track."""
    if os.path.exists(SPEECH_VIDEO):
        return SPEECH_VIDEO
    # Fallback to TEST_VIDEO_PATH if it has audio
    return os.environ.get("TEST_VIDEO_PATH", SPEECH_VIDEO)


def test_extract_audio(video_with_audio, tmp_path):
    """Test audio extraction."""
    if not os.path.exists(video_with_audio):
        pytest.skip(f"Test video not found: {video_with_audio}")

    output_path = str(tmp_path / "audio.wav")
    try:
        result = extract_audio(video_with_audio, output_path)
        assert result == output_path
        assert (tmp_path / "audio.wav").exists()
    except RuntimeError as e:
        if "no audio" in str(e).lower() or "does not contain any stream" in str(e):
            pytest.skip("Test video has no audio track")
        raise


@pytest.mark.slow
def test_extract_transcript(video_with_audio):
    """Test transcript extraction."""
    if not os.path.exists(video_with_audio):
        pytest.skip(f"Test video not found: {video_with_audio}")

    try:
        transcript = extract_transcript(video_with_audio)
        assert transcript.duration > 0
        assert transcript.language is not None
        # Segments may be empty if no speech
    except RuntimeError as e:
        if "no audio" in str(e).lower() or "does not contain any stream" in str(e):
            pytest.skip("Test video has no audio track")
        raise


@pytest.mark.slow
def test_extract_transcript_with_language(video_with_audio):
    """Test transcript extraction with forced language."""
    if not os.path.exists(video_with_audio):
        pytest.skip(f"Test video not found: {video_with_audio}")

    try:
        transcript = extract_transcript(video_with_audio, language="en")
        assert transcript.language == "en"
    except RuntimeError as e:
        if "no audio" in str(e).lower() or "does not contain any stream" in str(e):
            pytest.skip("Test video has no audio track")
        raise


def test_transcript_file_not_found():
    """Test transcript extraction with non-existent file."""
    with pytest.raises(FileNotFoundError):
        extract_transcript("/nonexistent/video.mp4")


def test_whisper_model_name_mappings():
    """large-v3-turbo resolves correctly on every backend."""
    # MLX: turbo repo has no "-mlx" suffix, unlike the standard pattern
    assert MLX_WHISPER_REPO_OVERRIDES["large-v3-turbo"] == "mlx-community/whisper-large-v3-turbo"
    assert "large-v3" not in MLX_WHISPER_REPO_OVERRIDES  # standard pattern still applies

    # CPU (openai-whisper): turbo runs as-is, large-v3 still downgrades
    assert cpu_whisper_model_name("large-v3-turbo") == "turbo"
    assert cpu_whisper_model_name("large-v3") == "medium"
    assert cpu_whisper_model_name("small") == "small"


class FakeBackend:
    """Records calls instead of running Whisper."""

    def __init__(self, language: str, probability: float) -> None:
        self.language = language
        self.probability = probability
        self.calls: list[tuple[str, str | None]] = []

    def detect_language(self, audio_path, model="large-v3"):
        self.calls.append(("detect", None))
        return self.language, self.probability

    def transcribe(self, audio_path, model="large-v3", language=None, initial_prompt=None, word_timestamps=False):
        from media_engine.extractors.transcribe import TranscriptionResult, TranscriptionSegment

        self.calls.append(("transcribe", language))
        return TranscriptionResult(
            language=language or self.language,
            language_probability=0.0,
            segments=[TranscriptionSegment(start=0.0, end=1.0, text="hallo")],
        )


def _fake_transcription(monkeypatch, tmp_path, backend, duration):
    import media_engine.extractors.transcribe as transcribe

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"")
    monkeypatch.setattr(transcribe, "extract_audio", lambda path: str(audio))
    monkeypatch.setattr(transcribe, "_get_audio_duration", lambda path: duration)
    monkeypatch.setattr(transcribe, "get_transcription_backend", lambda: backend)
    monkeypatch.setattr(transcribe, "run_diarization", lambda path: None)
    return str(video)


def test_automatic_language_transcribes_once(monkeypatch, tmp_path):
    """Detection looks at the start of the audio; the file is transcribed once."""
    backend = FakeBackend("de", 0.93)
    video = _fake_transcription(monkeypatch, tmp_path, backend, duration=2700.0)

    transcript = extract_transcript(video, model="large-v3")

    assert backend.calls == [("detect", None), ("transcribe", "de")]
    assert transcript.language == "de"
    assert transcript.confidence == 0.93


def test_short_unsure_clip_uses_the_fallback_language(monkeypatch, tmp_path):
    backend = FakeBackend("nn", 0.4)
    video = _fake_transcription(monkeypatch, tmp_path, backend, duration=8.0)

    transcript = extract_transcript(video, model="large-v3", fallback_language="en")

    assert backend.calls == [("detect", None), ("transcribe", "en")]
    assert transcript.hints_used.fallback_applied


def test_short_confident_clip_keeps_the_detected_language(monkeypatch, tmp_path):
    """A real probability (MLX used to report 0.0) keeps confident detections."""
    backend = FakeBackend("de", 0.95)
    video = _fake_transcription(monkeypatch, tmp_path, backend, duration=8.0)

    transcript = extract_transcript(video, model="large-v3", fallback_language="en")

    assert backend.calls == [("detect", None), ("transcribe", "de")]
    assert not transcript.hints_used.fallback_applied


def test_read_audio_head_reads_only_the_start(tmp_path):
    import wave

    import numpy as np

    from media_engine.extractors.transcribe import read_audio_head

    path = tmp_path / "audio.wav"
    samples = (np.ones(16000 * 40) * 16384).astype(np.int16)  # 40 s at half scale
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(samples.tobytes())

    head = read_audio_head(str(path))
    assert len(head) == 16000 * 30
    assert abs(float(head[0]) - 0.5) < 1e-6


def test_word_timestamps_are_passed_through(monkeypatch, tmp_path):
    """transcript_words asks the backend for word timing and keeps the words."""
    from media_engine.extractors.transcribe import TranscriptionResult, TranscriptionSegment, TranscriptionWord

    class WordBackend(FakeBackend):
        def transcribe(self, audio_path, model="large-v3", language=None, initial_prompt=None, word_timestamps=False):
            self.calls.append(("transcribe", word_timestamps))
            words = [TranscriptionWord(0.0, 0.4, "Guten"), TranscriptionWord(0.5, 0.9, "Tag.")] if word_timestamps else None
            return TranscriptionResult(language="de", language_probability=0.0, segments=[TranscriptionSegment(0.0, 0.9, "Guten Tag.", words)])

    backend = WordBackend("de", 0.9)
    video = _fake_transcription(monkeypatch, tmp_path, backend, duration=30.0)

    with_words = extract_transcript(video, model="large-v3", word_timestamps=True)
    assert backend.calls[-1] == ("transcribe", True)
    assert [(w.text, w.start) for w in with_words.segments[0].words] == [("Guten", 0.0), ("Tag.", 0.5)]

    plain = extract_transcript(video, model="large-v3")
    assert plain.segments[0].words is None
    assert "words" not in plain.segments[0].model_dump(exclude_none=True)
