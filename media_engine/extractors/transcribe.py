"""Audio transcription using Whisper with platform-specific backends."""

import logging
import os
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from media_engine.config import get_settings, has_cuda, is_apple_silicon
from media_engine.schemas import SpeakerInfo, Transcript, TranscriptHints, TranscriptSegment, TranscriptWord

# Progress callback type: (message, current, total) -> None
ProgressCallback = Callable[[str, int | None, int | None], None]


@dataclass(slots=True)
class TranscriptionWord:
    """One word with its timing (only when word timestamps were asked for)."""

    start: float
    end: float
    text: str


@dataclass(slots=True)
class TranscriptionSegment:
    """A single segment from transcription.

    Uses slots=True to reduce memory overhead per instance.
    """

    start: float
    end: float
    text: str
    words: list[TranscriptionWord] | None = None


def _dict_words(segment: dict[str, Any]) -> list[TranscriptionWord] | None:
    """Words of an mlx-whisper / openai-whisper segment, if it has them."""
    words = segment.get("words")
    if words is None:
        return None
    return [TranscriptionWord(start=float(w["start"]), end=float(w["end"]), text=str(w["word"]).strip()) for w in words]


def _dict_segments(result: dict[str, Any]) -> list[TranscriptionSegment]:
    return [TranscriptionSegment(start=s["start"], end=s["end"], text=s["text"].strip(), words=_dict_words(s)) for s in result.get("segments", [])]


@dataclass(slots=True)
class TranscriptionResult:
    """Result from a transcription backend.

    Uses slots=True to reduce memory overhead per instance.
    """

    language: str
    language_probability: float
    segments: list[TranscriptionSegment] = field(default_factory=list)


@dataclass(slots=True)
class SpeakerSegment:
    """A speaker segment from diarization.

    Uses slots=True to reduce memory overhead per instance.
    """

    start: float
    end: float
    speaker: str


@dataclass(slots=True)
class SpeakerEmbedding:
    """Speaker embedding centroid from diarization.

    Uses slots=True to reduce memory overhead per instance.
    """

    label: str
    embedding: list[float]  # 256-dim centroid from pyannote


@dataclass(slots=True)
class DiarizationResult:
    """Result from speaker diarization.

    Uses slots=True to reduce memory overhead per instance.
    """

    segments: list[SpeakerSegment] = field(default_factory=list)
    speaker_count: int = 0
    speaker_embeddings: list[SpeakerEmbedding] = field(default_factory=list)


logger = logging.getLogger(__name__)

# Whisper detects the language from the first 30 seconds of audio
LANGUAGE_DETECTION_SECONDS = 30
WHISPER_SAMPLE_RATE = 16000


def read_audio_head(audio_path: str, seconds: float = LANGUAGE_DETECTION_SECONDS) -> Any:
    """The first `seconds` of a 16 kHz mono 16-bit WAV (from extract_audio) as
    float32 samples in [-1, 1], without reading the rest of the file."""
    import wave

    import numpy as np

    with wave.open(audio_path, "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError(f"Expected 16-bit mono WAV: {audio_path}")
        frames = wav.readframes(int(seconds * wav.getframerate()))
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


class TranscriptionBackend(ABC):
    """Abstract base class for transcription backends."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: str,
        model: str = "large-v3",
        language: str | None = None,
        initial_prompt: str | None = None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        """Transcribe audio file.

        Args:
            audio_path: Path to audio file
            model: Whisper model name
            language: Force language (None for auto-detect)
            initial_prompt: Context prompt for better accuracy
            word_timestamps: Also time each word (segment.words)

        Returns:
            TranscriptionResult with language, segments, and confidence
        """
        pass

    def detect_language(self, audio_path: str, model: str = "large-v3") -> tuple[str, float]:
        """Detect the spoken language from the start of the audio.

        Returns (language code, probability). Backends override this to look
        at the first 30 seconds only; this fallback transcribes the file.
        """
        result = self.transcribe(audio_path, model=model, language=None, initial_prompt=None)
        return result.language, result.language_probability


# MLX community repos usually follow "mlx-community/whisper-{model}-mlx";
# models whose repo deviates from that pattern are mapped here.
MLX_WHISPER_REPO_OVERRIDES: dict[str, str] = {
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


def mlx_whisper_repo(model: str) -> str:
    """The mlx-community repo holding a Whisper model's MLX weights."""
    return MLX_WHISPER_REPO_OVERRIDES.get(model, f"mlx-community/whisper-{model}-mlx")


class WhisperMLX(TranscriptionBackend):
    """Apple Silicon backend using mlx-whisper."""

    def __init__(self) -> None:
        self._model: Any = None
        self._model_name: str | None = None

    def detect_language(self, audio_path: str, model: str = "large-v3") -> tuple[str, float]:
        # Same steps as mlx_whisper.transcribe's own detection, on the first
        # 30 s only, and keeping the probability it throws away
        import mlx.core as mx  # type: ignore[import-not-found]
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim  # type: ignore[import-not-found]
        from mlx_whisper.transcribe import ModelHolder  # type: ignore[import-not-found]

        whisper = ModelHolder.get_model(mlx_whisper_repo(model), mx.float16)
        if not whisper.is_multilingual:
            return "en", 1.0
        mel = log_mel_spectrogram(read_audio_head(audio_path), n_mels=whisper.dims.n_mels, padding=N_SAMPLES)
        segment = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
        # One segment in, one {language: probability} out (its hints say a list)
        _, detected = whisper.detect_language(segment)
        probs = cast(dict[str, float], detected)
        language = max(probs, key=lambda code: probs[code])
        return language, float(probs[language])

    def _load_model(self, model: str) -> None:
        if self._model is None or self._model_name != model:
            import mlx_whisper  # type: ignore[import-not-found]

            self._model = mlx_whisper
            self._model_name = model
            logger.info(f"Loaded mlx-whisper model: {model}")

    def transcribe(
        self,
        audio_path: str,
        model: str = "large-v3",
        language: str | None = None,
        initial_prompt: str | None = None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        self._load_model(model)

        result: dict[str, Any] = self._model.transcribe(
            audio_path,
            path_or_hf_repo=mlx_whisper_repo(model),
            language=language,
            initial_prompt=initial_prompt,
            word_timestamps=word_timestamps,
            task="transcribe",  # Explicitly prevent translation to English
        )

        return TranscriptionResult(
            language=result.get("language", "unknown"),
            language_probability=result.get("language_probability", 0.0),
            segments=_dict_segments(result),
        )


class WhisperCUDA(TranscriptionBackend):
    """NVIDIA GPU backend using faster-whisper."""

    def __init__(self) -> None:
        self._model: Any = None
        self._model_name: str | None = None

    def _load_model(self, model: str) -> None:
        if self._model is None or self._model_name != model:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self._model = WhisperModel(model, device="cuda", compute_type="float16")
            self._model_name = model
            logger.info(f"Loaded faster-whisper model: {model}")

    def detect_language(self, audio_path: str, model: str = "large-v3") -> tuple[str, float]:
        # faster-whisper detects the language before returning; the segments
        # are a lazy generator, so nothing is transcribed when it isn't read
        self._load_model(model)
        _, info = self._model.transcribe(read_audio_head(audio_path), language=None, task="transcribe")
        return info.language, float(info.language_probability)

    def transcribe(
        self,
        audio_path: str,
        model: str = "large-v3",
        language: str | None = None,
        initial_prompt: str | None = None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        self._load_model(model)

        segments, info = self._model.transcribe(
            audio_path,
            language=language,
            initial_prompt=initial_prompt,
            word_timestamps=word_timestamps,
            task="transcribe",  # Explicitly prevent translation to English
        )

        return TranscriptionResult(
            language=info.language,
            language_probability=info.language_probability,
            segments=[
                TranscriptionSegment(
                    start=s.start,
                    end=s.end,
                    text=s.text.strip(),
                    words=[TranscriptionWord(start=w.start, end=w.end, text=w.word.strip()) for w in s.words] if s.words is not None else None,
                )
                for s in segments
            ],
        )


def cpu_whisper_model_name(model: str) -> str:
    """Map an engine Whisper model name to the openai-whisper CPU model.

    openai-whisper names the turbo model just "turbo"; it is small enough
    (4 decoder layers) to run on CPU without downgrading. large-v3 itself
    is downgraded to medium for CPU practicality.
    """
    if model == "large-v3-turbo":
        return "turbo"
    return "medium" if model == "large-v3" else model


class WhisperCPU(TranscriptionBackend):
    """CPU fallback using openai-whisper."""

    def __init__(self) -> None:
        self._model: Any = None
        self._model_name: str | None = None

    def _load_model(self, model: str) -> None:
        actual_model = cpu_whisper_model_name(model)

        if self._model is None or self._model_name != actual_model:
            import whisper  # type: ignore[import-not-found]

            self._model = whisper.load_model(actual_model)
            self._model_name = actual_model
            logger.info(f"Loaded openai-whisper model: {actual_model}")

    def detect_language(self, audio_path: str, model: str = "large-v3") -> tuple[str, float]:
        import whisper  # type: ignore[import-not-found]

        self._load_model(model)
        if not self._model.is_multilingual:
            return "en", 1.0
        audio = whisper.pad_or_trim(read_audio_head(audio_path))
        mel = whisper.log_mel_spectrogram(audio, n_mels=self._model.dims.n_mels).to(self._model.device)
        _, probs = self._model.detect_language(mel)
        language = max(probs, key=probs.get)
        return language, float(probs[language])

    def transcribe(
        self,
        audio_path: str,
        model: str = "large-v3",
        language: str | None = None,
        initial_prompt: str | None = None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        self._load_model(model)

        result: dict[str, Any] = self._model.transcribe(
            audio_path,
            language=language,
            initial_prompt=initial_prompt,
            word_timestamps=word_timestamps,
            task="transcribe",  # Explicitly prevent translation to English
        )

        return TranscriptionResult(
            language=result.get("language", "unknown"),
            language_probability=0.0,  # Not provided by openai-whisper
            segments=_dict_segments(result),
        )


# Singleton backend instance
_backend: TranscriptionBackend | None = None


def get_transcription_backend() -> TranscriptionBackend:
    """Get the appropriate transcription backend for the current platform."""
    global _backend

    if _backend is not None:
        return _backend

    if is_apple_silicon():
        try:
            import mlx_whisper  # type: ignore[import-not-found]  # noqa: F401

            _backend = WhisperMLX()
            logger.info("Using mlx-whisper backend (Apple Silicon)")
            return _backend
        except ImportError:
            logger.warning("mlx-whisper not available, falling back")

    if has_cuda():
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]  # noqa: F401

            _backend = WhisperCUDA()
            logger.info("Using faster-whisper backend (CUDA)")
            return _backend
        except ImportError:
            logger.warning("faster-whisper not available, falling back")

    try:
        import whisper  # type: ignore[import-not-found]  # noqa: F401

        _backend = WhisperCPU()
        logger.info("Using openai-whisper backend (CPU)")
        return _backend
    except ImportError:
        raise RuntimeError("No Whisper backend available. Install one of: mlx-whisper, faster-whisper, openai-whisper")


def unload_whisper_model() -> None:
    """Unload Whisper model from memory to free GPU/MPS memory."""
    global _backend

    if _backend is not None:
        logger.info("Unloading Whisper model from memory")
        # Clear internal model references
        if hasattr(_backend, "_model"):
            del _backend._model  # type: ignore[attr-defined]
            _backend._model = None  # type: ignore[attr-defined]
        _backend = None

        import gc

        gc.collect()

        # Free GPU memory with sync
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            if hasattr(torch, "mps"):
                if hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()
                if hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
        except ImportError:
            pass

        gc.collect()


# Singleton diarization pipeline
_diarization_pipeline: Any = None


def get_diarization_pipeline() -> Any:
    """Get the pyannote diarization pipeline (lazy loaded)."""
    global _diarization_pipeline

    if _diarization_pipeline is not None:
        return _diarization_pipeline

    settings = get_settings()
    if not settings.hf_token:
        return None

    try:
        from pyannote.audio import Pipeline  # type: ignore[import-not-found]

        logger.info(f"Loading diarization model: {settings.diarization_model}")
        _diarization_pipeline = Pipeline.from_pretrained(
            settings.diarization_model,
            token=settings.hf_token,
        )

        # Move to appropriate device
        if has_cuda():
            import torch

            _diarization_pipeline.to(torch.device("cuda"))
            logger.info("Diarization pipeline moved to CUDA")
        elif is_apple_silicon():
            import torch

            if torch.backends.mps.is_available():
                _diarization_pipeline.to(torch.device("mps"))
                logger.info("Diarization pipeline moved to MPS (Apple Silicon)")

        logger.info("Diarization pipeline loaded successfully")
        return _diarization_pipeline

    except ImportError:
        logger.warning("pyannote-audio not installed, diarization disabled")
        return None
    except Exception as e:
        logger.warning(f"Failed to load diarization pipeline: {e}")
        return None


def run_diarization(audio_path: str) -> DiarizationResult | None:
    """Run speaker diarization on audio file.

    Args:
        audio_path: Path to audio file (WAV format)

    Returns:
        DiarizationResult with speaker segments, or None if diarization unavailable
    """
    pipeline = get_diarization_pipeline()
    if pipeline is None:
        return None

    try:
        logger.info("Running speaker diarization...")
        diarization = pipeline(audio_path)

        segments: list[SpeakerSegment] = []
        speakers: set[str] = set()

        # pyannote v4 returns DiarizeOutput dataclass; v3 returns Annotation directly
        annotation = getattr(diarization, "speaker_diarization", diarization)

        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append(
                SpeakerSegment(
                    start=turn.start,
                    end=turn.end,
                    speaker=speaker,
                )
            )
            speakers.add(speaker)

        # Extract speaker embeddings (centroids) from DiarizeOutput
        # pyannote v4 DiarizeOutput has speaker_embeddings attribute (np.ndarray, shape: num_speakers × 256)
        embeddings: list[SpeakerEmbedding] = []
        raw_embeddings = getattr(diarization, "speaker_embeddings", None)
        if raw_embeddings is not None:
            try:

                # Labels are in the same order as rows in the embeddings array
                sorted_speakers = sorted(speakers)
                if len(sorted_speakers) == raw_embeddings.shape[0]:
                    for i, label in enumerate(sorted_speakers):
                        embedding_vec = raw_embeddings[i].tolist()
                        embeddings.append(SpeakerEmbedding(label=label, embedding=embedding_vec))
                    logger.info(f"Extracted {len(embeddings)} speaker embeddings ({raw_embeddings.shape[1]}-dim)")
                else:
                    logger.warning(f"Speaker count mismatch: {len(sorted_speakers)} labels vs {raw_embeddings.shape[0]} embeddings")
            except Exception as e:
                logger.warning(f"Failed to extract speaker embeddings: {e}")

        logger.info(f"Diarization complete: {len(speakers)} speakers, {len(segments)} segments")

        return DiarizationResult(
            segments=segments,
            speaker_count=len(speakers),
            speaker_embeddings=embeddings,
        )

    except Exception as e:
        logger.warning(f"Diarization failed: {e}")
        return None


def assign_speakers_to_segments(
    transcript_segments: list[TranscriptionSegment],
    diarization: DiarizationResult,
) -> list[tuple[TranscriptionSegment, str | None]]:
    """Assign speaker labels to transcript segments based on overlap.

    Args:
        transcript_segments: List of transcript segments with timestamps
        diarization: Diarization result with speaker segments

    Returns:
        List of (segment, speaker) tuples
    """
    result: list[tuple[TranscriptionSegment, str | None]] = []

    for seg in transcript_segments:
        # Find the speaker segment with maximum overlap
        best_speaker: str | None = None
        best_overlap = 0.0

        for spk_seg in diarization.segments:
            # Calculate overlap
            overlap_start = max(seg.start, spk_seg.start)
            overlap_end = min(seg.end, spk_seg.end)
            overlap = max(0.0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = spk_seg.speaker

        result.append((seg, best_speaker))

    return result


def _schema_words(segment: TranscriptionSegment) -> list[TranscriptWord] | None:
    if segment.words is None:
        return None
    return [TranscriptWord(start=w.start, end=w.end, text=w.text) for w in segment.words]


def extract_audio(video_path: str, output_path: str | None = None) -> str:
    """Extract audio from video file as 16kHz mono WAV.

    Args:
        video_path: Path to video file
        output_path: Output path for audio file (optional)

    Returns:
        Path to extracted audio file
    """
    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        output_path,
    ]

    try:
        subprocess.run(cmd, capture_output=True, check=True)
        return output_path
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to extract audio: {e.stderr}")
        raise RuntimeError(f"Failed to extract audio: {e.stderr}")


def extract_transcript(
    file_path: str,
    model: str = "auto",
    language: str | None = None,
    fallback_language: str = "en",
    language_hints: list[str] | None = None,
    context_hint: str | None = None,
    progress_callback: ProgressCallback | None = None,
    word_timestamps: bool = False,
) -> Transcript:
    """Extract transcript from video file.

    Args:
        file_path: Path to video file
        model: Whisper model name ("auto" = select based on VRAM)
        language: Force language (skip detection)
        fallback_language: Fallback for short clips with low confidence
        language_hints: Language hints (not directly used by Whisper, but logged)
        context_hint: Context hint used as initial_prompt
        word_timestamps: Also time each word (segments[].words), for cutting
            between words

    Returns:
        Transcript object with segments and metadata
    """
    # Resolve "auto" model based on available VRAM
    if model == "auto":
        from media_engine.config import get_auto_whisper_model

        model = get_auto_whisper_model()
        logger.info(f"Auto-selected Whisper model: {model}")

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {file_path}")

    # Extract audio
    if progress_callback:
        progress_callback("Extracting audio...", None, None)
    logger.info(f"Extracting audio from {file_path}")
    audio_path = extract_audio(file_path)

    try:
        # Get audio duration
        audio_duration = _get_audio_duration(audio_path)

        # Get backend
        backend = get_transcription_backend()

        # Determine language
        use_language = language
        fallback_applied = False
        detection_confidence: float | None = None

        if use_language is None:
            # Detect the language from the start of the audio (Whisper looks
            # at the first 30 s), not with a whole extra transcription
            if progress_callback:
                progress_callback("Detecting language...", None, None)
            logger.info("Detecting language...")
            detected_lang, confidence = backend.detect_language(audio_path, model=model)
            detection_confidence = confidence

            logger.info(f"Detected language: {detected_lang} (confidence: {confidence:.2f})")

            # Apply fallback for short clips with low confidence
            if confidence < 0.7 and audio_duration < 15:
                use_language = fallback_language
                fallback_applied = True
                logger.info(f"Low confidence on short clip, using fallback: {use_language}")
            else:
                use_language = detected_lang

        # Main transcription
        if progress_callback:
            progress_callback("Transcribing audio...", None, None)
        logger.info(f"Transcribing with language={use_language}, model={model}")
        result = backend.transcribe(
            audio_path,
            model=model,
            language=use_language,
            initial_prompt=context_hint,
            word_timestamps=word_timestamps,
        )

        # Run diarization if available
        if progress_callback:
            progress_callback("Speaker diarization...", None, None)
        diarization = run_diarization(audio_path)
        speaker_count: int | None = None

        speakers: list[SpeakerInfo] | None = None

        if diarization is not None:
            # Assign speakers to segments
            segments_with_speakers = assign_speakers_to_segments(result.segments, diarization)
            segments = [TranscriptSegment(start=s.start, end=s.end, text=s.text, speaker=speaker, words=_schema_words(s)) for s, speaker in segments_with_speakers]
            speaker_count = diarization.speaker_count
            logger.info(f"Diarization complete: {speaker_count} speakers detected")

            # Build SpeakerInfo list with embeddings and per-speaker durations
            if diarization.speaker_embeddings:
                # Calculate per-speaker total duration from diarization segments
                speaker_durations: dict[str, float] = {}
                for seg in diarization.segments:
                    speaker_durations[seg.speaker] = speaker_durations.get(seg.speaker, 0.0) + (seg.end - seg.start)

                speakers = [
                    SpeakerInfo(
                        label=se.label,
                        embedding=se.embedding,
                        total_duration=speaker_durations.get(se.label, 0.0),
                    )
                    for se in diarization.speaker_embeddings
                ]
                logger.info(f"Built {len(speakers)} SpeakerInfo entries with embeddings")
        else:
            segments = [TranscriptSegment(start=s.start, end=s.end, text=s.text, words=_schema_words(s)) for s in result.segments]

        return Transcript(
            language=result.language,
            # A forced-language pass has no confidence of its own (0.0 on
            # MLX and CPU): report the detection's
            confidence=detection_confidence if detection_confidence is not None else result.language_probability,
            duration=audio_duration,
            speaker_count=speaker_count,
            speakers=speakers,
            hints_used=TranscriptHints(
                language_hints=language_hints or [],
                context_hint=context_hint,
                fallback_applied=fallback_applied,
            ),
            segments=segments,
        )

    finally:
        # Clean up temp audio file
        if os.path.exists(audio_path):
            os.remove(audio_path)


def _get_audio_duration(audio_path: str) -> float:
    """Get duration of audio file in seconds."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        return 0.0
