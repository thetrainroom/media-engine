"""Configuration settings for Polybos Media Engine."""

import json
import logging
import os
import platform
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# =============================================================================
# Default Constants
# =============================================================================

# Config file location
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "polybos" / "config.json"

# Log file location
DEFAULT_LOG_PATH = Path("/tmp/media_engine.log")

# Environment variables an app sets when it starts its own engine, so two apps
# (e.g. Media Manager and Polybos Editor) can each run one without sharing
# settings or logs:
# - MEDIA_ENGINE_CONFIG: settings file (default ~/.config/polybos/config.json)
# - MEDIA_ENGINE_LOG: log file (default /tmp/media_engine.log)
# - MEDIA_ENGINE_INSTANCE: an identifier /health reports, so an app can tell
#   the engine it started from another one; /shutdown then requires it too
CONFIG_PATH_ENV = "MEDIA_ENGINE_CONFIG"
LOG_PATH_ENV = "MEDIA_ENGINE_LOG"
INSTANCE_ENV = "MEDIA_ENGINE_INSTANCE"

# API version reported via /health and /settings. Code-owned: the engine
# always reports the version it implements, regardless of what an older
# config.json on disk may contain (see get_settings / save_config_to_file).
# 1.1: additive fields - clip_sample_fps sampling, extended motion features.
DEFAULT_API_VERSION = "1.1"
DEFAULT_LOG_LEVEL = "INFO"

# Whisper speech-to-text
DEFAULT_WHISPER_MODEL = "auto"  # Auto-select based on VRAM
DEFAULT_FALLBACK_LANGUAGE = "en"

# Speaker diarization (community-1 requires pyannote.audio 4.x and accepting
# the gated license at https://huggingface.co/pyannote/speaker-diarization-community-1)
DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

# Processing
DEFAULT_FACE_SAMPLE_FPS = 1.0
DEFAULT_OBJECT_SAMPLE_FPS = 2.0
DEFAULT_MIN_FACE_SIZE = 80

# Object detection (Qwen VLM)
DEFAULT_QWEN_MODEL = "auto"  # Auto-select based on VRAM
DEFAULT_QWEN_FRAMES_PER_SCENE = 1
DEFAULT_OBJECT_DETECTOR = "auto"  # Auto-select based on VRAM

# OCR - Latin script languages (see https://www.jaided.ai/easyocr/)
# For CJK: ch_sim, ch_tra, ja, ko
# Note: Finnish (fi) not supported by EasyOCR
DEFAULT_OCR_LANGUAGES: list[str] = [
    "en",  # English
    "no",  # Norwegian
    "de",  # German
    "fr",  # French
    "es",  # Spanish
    "it",  # Italian
    "pt",  # Portuguese
    "nl",  # Dutch
    "sv",  # Swedish
    "da",  # Danish
    "pl",  # Polish
]

# Temp directory
DEFAULT_TEMP_DIR = "/tmp/polybos"


# =============================================================================
# Enums
# =============================================================================


class DeviceType(StrEnum):
    """Compute device types."""

    MPS = "mps"
    CUDA = "cuda"
    CPU = "cpu"


class ObjectDetector(StrEnum):
    """Object detection backend."""

    YOLO = "yolo"
    QWEN = "qwen"


class QwenStrategy(StrEnum):
    """Qwen temporal context strategy for multi-frame analysis."""

    SINGLE = "single"  # No context (current behavior)
    CONTEXT = "context"  # Pass previous description as text
    BATCH = "batch"  # Multi-frame batch (2-3 frames together)
    BATCH_CONTEXT = "batch_context"  # Batch + pass context between groups


# =============================================================================
# Settings (loaded from JSON config file)
# =============================================================================


class Settings(BaseModel):
    """Application settings loaded from JSON config file.

    Config file location: ~/.config/polybos/config.json

    Model settings support "auto" to automatically select based on VRAM:
    - whisper_model: "auto" | "tiny" | "small" | "medium" | "large-v3" | "large-v3-turbo"
    - qwen_model: "auto" | "Qwen/Qwen3.5-2B/4B/9B" | "Qwen/Qwen3.6-27B" | "Qwen/Qwen3.6-35B-A3B" | Qwen3-VL/Qwen2-VL names (legacy)
    - yolo_model: "auto" | "yolo26n/s/m/l/x.pt" | "yolov8n/s/m/l/x.pt" (legacy)
    - clip_model: "auto" | "SigLIP2-B-16" | "SigLIP2-SO400M" | "ViT-B-16" | "ViT-B-32" | "ViT-L-14" (legacy)
    - object_detector: "auto" | "yolo" | "qwen"
    """

    # API settings
    api_version: str = DEFAULT_API_VERSION
    log_level: str = DEFAULT_LOG_LEVEL

    # Whisper settings ("auto" = select based on VRAM)
    whisper_model: str = DEFAULT_WHISPER_MODEL
    fallback_language: str = DEFAULT_FALLBACK_LANGUAGE

    # Speaker diarization settings
    hf_token: str | None = None  # HuggingFace token for pyannote models
    diarization_model: str = DEFAULT_DIARIZATION_MODEL

    # Processing settings
    face_sample_fps: float = DEFAULT_FACE_SAMPLE_FPS
    object_sample_fps: float = DEFAULT_OBJECT_SAMPLE_FPS
    min_face_size: int = DEFAULT_MIN_FACE_SIZE

    # Object detection settings ("auto" = select based on VRAM)
    object_detector: str = DEFAULT_OBJECT_DETECTOR  # "auto", "yolo", or "qwen"
    qwen_model: str = DEFAULT_QWEN_MODEL
    qwen_frames_per_scene: int = DEFAULT_QWEN_FRAMES_PER_SCENE
    qwen_strategy: str = "auto"  # "auto", "single", "context", "batch", "batch_context"

    # YOLO model ("auto" = select based on VRAM)
    yolo_model: str = "auto"

    # CLIP model ("auto" = select based on VRAM)
    clip_model: str = "auto"

    # Default fixed CLIP sampling rate in Hz (api_version 1.1). Used when a
    # batch request doesn't specify clip_sample_fps. None = per-scene mode.
    clip_default_sample_fps: float | None = None

    # Motion analysis: expose extended per-segment/clip-level feature fields
    # (api_version 1.1). Escape hatch for consumers that reject unknown fields.
    motion_features_enabled: bool = True

    # OCR settings
    ocr_languages: list[str] = DEFAULT_OCR_LANGUAGES.copy()

    # Temp directory for processing
    temp_dir: str = DEFAULT_TEMP_DIR

    def get_whisper_model(self) -> str:
        """Get resolved Whisper model (handles 'auto')."""
        if self.whisper_model == "auto":
            return get_auto_whisper_model()
        return self.whisper_model

    def get_qwen_model(self) -> str:
        """Get resolved Qwen model (handles 'auto')."""
        if self.qwen_model == "auto":
            return get_auto_qwen_model()
        return self.qwen_model

    def get_yolo_model(self) -> str:
        """Get resolved YOLO model (handles 'auto')."""
        if self.yolo_model == "auto":
            return get_auto_yolo_model()
        return self.yolo_model

    def get_clip_model(self) -> str:
        """Get resolved CLIP model (handles 'auto')."""
        if self.clip_model == "auto":
            return get_auto_clip_model()
        return self.clip_model

    def get_object_detector(self) -> ObjectDetector:
        """Get resolved object detector (handles 'auto')."""
        if self.object_detector == "auto":
            return get_auto_object_detector()
        return ObjectDetector(self.object_detector)

    def get_qwen_strategy(self) -> "QwenStrategy":
        """Get resolved Qwen strategy (handles 'auto')."""
        if self.qwen_strategy == "auto":
            return get_auto_qwen_strategy()
        return QwenStrategy(self.qwen_strategy)


def get_config_path() -> Path:
    """Get the config file path ($MEDIA_ENGINE_CONFIG, or the default)."""
    override = os.environ.get(CONFIG_PATH_ENV)
    return Path(override).expanduser() if override else DEFAULT_CONFIG_PATH


def get_log_path() -> Path:
    """Get the log file path ($MEDIA_ENGINE_LOG, or the default)."""
    override = os.environ.get(LOG_PATH_ENV)
    return Path(override).expanduser() if override else DEFAULT_LOG_PATH


def get_instance_id() -> str | None:
    """The identifier the app that started this engine gave it, if any."""
    return os.environ.get(INSTANCE_ENV) or None


def load_config_from_file(config_path: Path | None = None) -> dict[str, Any]:
    """Load configuration from JSON file.

    Args:
        config_path: Optional path to config file. Defaults to get_config_path()

    Returns:
        Dictionary of settings (empty if file doesn't exist)
    """
    path = config_path or get_config_path()

    if not path.exists():
        return {}

    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to load config from {path}: {e}")
        return {}


def save_config_to_file(settings: Settings, config_path: Path | None = None) -> None:
    """Save configuration to JSON file.

    Args:
        settings: Settings instance to save
        config_path: Optional path to config file. Defaults to get_config_path()
    """
    path = config_path or get_config_path()

    # Create directory if needed
    path.parent.mkdir(parents=True, exist_ok=True)

    # api_version describes engine capabilities, not user preference - never persist it
    with open(path, "w") as f:
        json.dump(settings.model_dump(exclude={"api_version"}), f, indent=2)

    logger.info(f"Saved config to {path}")


# Cached settings instance
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get settings instance (loaded from config file on first call)."""
    global _settings

    if _settings is None:
        config_data = load_config_from_file()
        # api_version is code-owned: a config file written by an older engine
        # would otherwise pin upgraded installs to the old version string
        config_data.pop("api_version", None)
        _settings = Settings(**config_data)
        if config_data:
            logger.info(f"Loaded settings from {get_config_path()}")
        else:
            logger.info("Using default settings")

    return _settings


def reload_settings() -> Settings:
    """Reload settings from config file."""
    global _settings
    _settings = None
    return get_settings()


def is_apple_silicon() -> bool:
    """Check if running on Apple Silicon."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def has_cuda() -> bool:
    """Check if CUDA is available."""
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def get_device() -> DeviceType:
    """Get the best available compute device."""
    if is_apple_silicon():
        return DeviceType.MPS
    elif has_cuda():
        return DeviceType.CUDA
    else:
        return DeviceType.CPU


# =============================================================================
# VRAM Detection and Auto Model Selection
# =============================================================================


def get_gpu_name() -> str | None:
    """Get the GPU name/model.

    Returns:
        GPU name string (e.g., "NVIDIA GeForce RTX 4090", "Apple M2 Max")
        or None if no GPU is available.
    """
    if has_cuda():
        try:
            import torch

            return torch.cuda.get_device_name(0)
        except Exception:
            return None
    elif is_apple_silicon():
        try:
            import subprocess

            # Get chip name from system_profiler
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            )
            cpu_brand = result.stdout.strip()
            # Extract Apple chip name if present
            if "Apple" in cpu_brand:
                return cpu_brand
            # Fallback: try to get from SPHardwareDataType
            result = subprocess.run(
                ["system_profiler", "SPHardwareDataType"],
                capture_output=True,
                text=True,
            )
            for line in result.stdout.split("\n"):
                if "Chip:" in line:
                    return line.split(":")[-1].strip()
            return "Apple Silicon"
        except Exception:
            return "Apple Silicon"
    return None


@lru_cache(maxsize=1)
def get_available_vram_gb() -> float:
    """Get available GPU memory in GB.

    Returns:
        Available VRAM in GB. For Apple Silicon, returns unified memory.
        Returns 0 if no GPU is available.
    """
    if has_cuda():
        try:
            import torch

            props = torch.cuda.get_device_properties(0)
            total_gb = props.total_memory / (1024**3)
            logger.info(f"CUDA GPU: {props.name}, {total_gb:.1f}GB VRAM")
            return total_gb
        except Exception as e:
            logger.warning(f"Failed to get CUDA memory: {e}")
            return 0

    elif is_apple_silicon():
        try:
            import subprocess

            # Get total system memory (unified memory on Apple Silicon)
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
            )
            total_bytes = int(result.stdout.strip())
            total_gb = total_bytes / (1024**3)
            logger.info(f"Apple Silicon: {total_gb:.0f}GB unified memory")
            return total_gb
        except Exception as e:
            logger.warning(f"Failed to get Apple Silicon memory: {e}")
            return 8.0  # Conservative default for M1/M2

    return 0


def get_free_memory_gb() -> float:
    """Get memory available for ML models without causing excessive swapping.

    Uses psutil for cross-platform memory detection, which correctly accounts
    for free, inactive, and purgeable memory on macOS.

    Returns:
        Estimated GB available for loading models.
    """
    try:
        import psutil

        mem = psutil.virtual_memory()
        # psutil.available is the memory that can be given to processes
        # without swapping - this is what we want
        available_gb = mem.available / (1024**3)

        # Leave a 1GB buffer for system processes
        available_for_models = max(0.0, available_gb - 1.0)

        logger.info(f"Memory: {mem.total / (1024**3):.0f}GB total, {mem.available / (1024**3):.1f}GB available, {available_for_models:.1f}GB for models")
        return available_for_models

    except ImportError:
        logger.warning("psutil not installed, using fallback memory detection")

    # Fallback without psutil
    try:
        import sys

        if sys.platform == "darwin":
            import subprocess

            # macOS fallback: use total memory * 0.5 as conservative estimate
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            total_bytes = int(result.stdout.strip())
            total_gb = total_bytes / (1024**3)
            return total_gb * 0.5  # Conservative: assume 50% available
        else:
            # Linux: try /proc/meminfo
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        return kb / (1024**2)

    except Exception as e:
        logger.warning(f"Failed to get free memory: {e}")

    return 8.0  # Conservative fallback


def get_auto_whisper_model() -> str:
    """Select Whisper model based on available VRAM.

    | VRAM     | Model          | Size   | Quality |
    |----------|----------------|--------|---------|
    | <4GB     | tiny           | 75MB   | Basic   |
    | 4-6GB    | small          | 488MB  | Good    |
    | 6-10GB   | large-v3-turbo | 1.6GB  | Better  |
    | 10GB+    | large-v3       | 3GB    | Best    |

    large-v3-turbo (4 decoder layers vs 32) beats medium in both quality
    and speed at similar memory, so it replaces medium in the auto tier.
    Operators wanting turbo speed at 10GB+ set whisper_model explicitly.
    """
    vram = get_available_vram_gb()

    if vram >= 10:
        model = "large-v3"
    elif vram >= 6:
        model = "large-v3-turbo"
    elif vram >= 4:
        model = "small"
    else:
        model = "tiny"

    logger.info(f"Auto-selected Whisper model: {model} (VRAM: {vram:.1f}GB)")
    return model


def get_auto_qwen_model() -> str:
    """Select Qwen VLM model based on available free memory.

    Prefers Qwen3.5 native-VL small models (early-fusion multimodality,
    Mar 2026) and the Qwen3.6-27B dense multimodal flagship (Apr 2026).
    Qwen3-VL and Qwen2-VL names remain valid explicit settings.

    | Free Memory | Model            | Size   | Quality |
    |-------------|------------------|--------|---------|
    | <8GB        | (use YOLO)       | -      | Basic   |
    | 8-16GB      | Qwen3.5-2B       | ~5GB   | Good    |
    | 16-24GB     | Qwen3.5-9B       | ~18GB  | Great   |
    | 24GB+       | Qwen3.6-27B (4b) | ~16GB  | Best    |
    """
    free_mem = get_free_memory_gb()

    if free_mem >= 24:
        model = "Qwen/Qwen3.6-27B"
    elif free_mem >= 16:
        model = "Qwen/Qwen3.5-9B"
    elif free_mem >= 8:
        model = "Qwen/Qwen3.5-2B"
    else:
        # Not enough free memory for Qwen, should use YOLO instead
        model = "Qwen/Qwen3.5-2B"
        logger.warning(f"Low free memory ({free_mem:.1f}GB) - consider using YOLO instead of Qwen")

    logger.info(f"Auto-selected Qwen model: {model} (free memory: {free_mem:.1f}GB)")
    return model


def get_auto_object_detector() -> ObjectDetector:
    """Select object detector based on available free memory.

    YOLO is faster and uses less memory.
    Qwen provides better scene understanding but needs more memory.
    """
    free_mem = get_free_memory_gb()

    if free_mem >= 8:
        detector = ObjectDetector.QWEN
    else:
        detector = ObjectDetector.YOLO

    logger.info(f"Auto-selected object detector: {detector} (free memory: {free_mem:.1f}GB)")
    return detector


def get_auto_qwen_strategy() -> QwenStrategy:
    """Select Qwen temporal context strategy based on available free memory.

    Thresholds based on Qwen 2B with 1080p images (max 1280px width).

    | Free Memory | Strategy      | Frames per Call | Description              |
    |-------------|---------------|-----------------|--------------------------|
    | <8GB        | CONTEXT       | 1               | Text context only        |
    | 8-12GB      | BATCH         | 2-3             | Multi-frame batches      |
    | 12GB+       | BATCH_CONTEXT | 2-3             | Batches + text context   |
    """
    free_mem = get_free_memory_gb()

    if free_mem >= 12:
        strategy = QwenStrategy.BATCH_CONTEXT
    elif free_mem >= 8:
        strategy = QwenStrategy.BATCH
    else:
        strategy = QwenStrategy.CONTEXT

    logger.info(f"Auto-selected Qwen strategy: {strategy} (free memory: {free_mem:.1f}GB)")
    return strategy


def get_auto_qwen_batch_size() -> int:
    """Select Qwen batch size based on available free memory.

    Larger batches provide better temporal context but use more memory.
    Each additional frame in a batch adds ~0.5-1GB memory overhead.

    | Free Memory | Batch Size | Notes                    |
    |-------------|------------|--------------------------|
    | <10GB       | 2          | Minimal batching         |
    | 10-15GB     | 3          | Default batch size       |
    | 15-25GB     | 4          | Good temporal context    |
    | 25-40GB     | 5          | Rich temporal context    |
    | 40GB+       | 6          | Maximum temporal context |
    """
    free_mem = get_free_memory_gb()

    if free_mem >= 40:
        batch_size = 6
    elif free_mem >= 25:
        batch_size = 5
    elif free_mem >= 15:
        batch_size = 4
    elif free_mem >= 10:
        batch_size = 3
    else:
        batch_size = 2

    logger.info(f"Auto-selected Qwen batch size: {batch_size} (free memory: {free_mem:.1f}GB)")
    return batch_size


def get_auto_yolo_model() -> str:
    """Select YOLO model based on available VRAM.

    YOLO26 (Jan 2026): NMS-free end-to-end inference, +2.5 box AP over
    YOLO11 and much faster CPU inference. Same ultralytics API; yolov8*
    names remain valid as explicit settings.

    | VRAM     | Model     | Speed   |
    |----------|-----------|---------|
    | <2GB     | yolo26n   | Fastest |
    | 2-4GB    | yolo26s   | Fast    |
    | 4-8GB    | yolo26m   | Medium  |
    | 8-16GB   | yolo26l   | Slow    |
    | 16GB+    | yolo26x   | Slowest |
    """
    vram = get_available_vram_gb()

    if vram >= 16:
        model = "yolo26x.pt"
    elif vram >= 8:
        model = "yolo26l.pt"
    elif vram >= 4:
        model = "yolo26m.pt"
    elif vram >= 2:
        model = "yolo26s.pt"
    else:
        model = "yolo26n.pt"

    logger.info(f"Auto-selected YOLO model: {model} (VRAM: {vram:.1f}GB)")
    return model


def get_auto_clip_model() -> str:
    """Select the image-embedding model based on available VRAM.

    Auto now selects SigLIP 2 (sigmoid-loss encoders with a multilingual
    text tower) - the strongest open image-text embedding models. The
    OpenAI CLIP names (ViT-B-16/B-32/L-14) remain valid explicit settings,
    which is required for querying indexes built with those models:
    embeddings are NOT comparable across models.

    | VRAM     | Model          | Dim  | Quality |
    |----------|----------------|------|---------|
    | <4GB     | SigLIP2-B-16   | 768  | Good    |
    | 4GB+     | SigLIP2-SO400M | 1152 | Best    |
    """
    vram = get_available_vram_gb()

    if vram >= 4:
        model = "SigLIP2-SO400M"
    else:
        model = "SigLIP2-B-16"

    logger.info(f"Auto-selected CLIP model: {model} (VRAM: {vram:.1f}GB)")
    return model


def get_vram_summary() -> dict:
    """Get a summary of VRAM and auto-selected models.

    Useful for frontend to display hardware capabilities.
    """
    vram = get_available_vram_gb()  # Total VRAM (cached)
    free_mem = get_free_memory_gb()  # Currently available (not cached)
    device = get_device()

    # Model memory requirements
    qwen_2b_needs = 5.0
    qwen_8b_needs = 17.0
    qwen_27b_needs = 16.0  # 4-bit quantized
    whisper_large_needs = 6.0

    return {
        "device": str(device),
        "gpu_name": get_gpu_name(),
        "vram_gb": round(vram, 1),
        "free_memory_gb": round(free_mem, 1),
        "auto_whisper_model": get_auto_whisper_model(),
        "auto_qwen_model": get_auto_qwen_model() if vram >= 8 else None,
        "auto_qwen_strategy": str(get_auto_qwen_strategy()),
        "auto_yolo_model": get_auto_yolo_model(),
        "auto_clip_model": get_auto_clip_model(),
        "auto_object_detector": str(get_auto_object_detector()),
        # What the hardware CAN support (based on total VRAM)
        "recommendations": {
            "can_use_large_whisper": vram >= 10,
            "can_use_qwen": vram >= 8,
            "can_use_qwen_8b": vram >= 17,
            "can_use_qwen_27b": vram >= 24,
            "can_use_qwen3_6": vram >= 24,
            "can_use_clip_l14": vram >= 4,
            "can_use_yolo_xlarge": vram >= 16,
        },
        # What can load RIGHT NOW (based on free memory)
        "available_now": {
            "qwen_2b": free_mem >= qwen_2b_needs,
            "qwen_8b": free_mem >= qwen_8b_needs,
            "qwen_27b": free_mem >= qwen_27b_needs,
            "whisper_large": free_mem >= whisper_large_needs,
            "whisper_medium": free_mem >= 4.0,
            "whisper_small": free_mem >= 2.0,
            "yolo": True,  # YOLO is always available (~100MB)
            "clip": free_mem >= 1.0,
        },
    }


# =============================================================================
# Memory Monitoring
# =============================================================================

# Approximate memory requirements for models (in GB)
MODEL_MEMORY_REQUIREMENTS: dict[str, float] = {
    # Whisper models
    "tiny": 1.0,
    "small": 2.0,
    "medium": 4.0,
    "large-v3": 6.0,
    "large-v3-turbo": 4.0,
    # YOLO models
    "yolo26n.pt": 0.2,
    "yolo26s.pt": 0.3,
    "yolo26m.pt": 0.5,
    "yolo26l.pt": 0.8,
    "yolo26x.pt": 1.2,
    # Legacy YOLOv8 models
    "yolov8n.pt": 0.2,
    "yolov8s.pt": 0.3,
    "yolov8m.pt": 0.5,
    "yolov8l.pt": 0.8,
    "yolov8x.pt": 1.2,
    # Qwen VLM (Qwen3.5 native-VL and Qwen3.6 models)
    "Qwen/Qwen3.5-2B": 5.0,
    "Qwen/Qwen3.5-4B": 9.0,
    "Qwen/Qwen3.5-9B": 18.0,
    "Qwen/Qwen3.6-27B": 16.0,  # 4-bit quantized
    "Qwen/Qwen3.6-35B-A3B": 20.0,  # 4-bit quantized MoE (3B active)
    # Previous-generation Qwen models
    "Qwen/Qwen3-VL-2B-Instruct": 5.0,
    "Qwen/Qwen3-VL-8B-Instruct": 17.0,
    "Qwen/Qwen3.5-27B": 16.0,  # 4-bit quantized
    # Legacy Qwen2-VL models
    "Qwen/Qwen2-VL-2B-Instruct": 6.0,
    "Qwen/Qwen2-VL-7B-Instruct": 16.0,
    # Image-text embedding models (SigLIP 2 and legacy CLIP)
    "SigLIP2-B-16": 1.0,
    "SigLIP2-SO400M": 2.0,
    "ViT-B-16": 0.4,
    "ViT-B-32": 0.4,
    "ViT-L-14": 1.0,
    # OCR
    "easyocr": 3.0,
    # Face detection
    "deepface": 0.5,
}


def get_available_memory_gb() -> tuple[float, float]:
    """Get available system RAM and GPU memory in GB.

    Returns:
        (available_ram_gb, available_vram_gb)
    """
    try:
        import psutil  # type: ignore[import-not-found]

        mem = psutil.virtual_memory()
        available_ram = mem.available / (1024**3)
    except ImportError:
        logger.warning("psutil not installed, cannot monitor RAM")
        available_ram = 8.0  # Conservative default

    # GPU memory
    available_vram = 0.0
    if has_cuda():
        try:
            import torch

            total = torch.cuda.get_device_properties(0).total_memory
            allocated = torch.cuda.memory_allocated(0)
            available_vram = (total - allocated) / (1024**3)
        except Exception:
            available_vram = get_available_vram_gb()
    elif is_apple_silicon():
        # Unified memory - estimate from system available
        available_vram = available_ram * 0.75

    return available_ram, available_vram


def check_memory_before_load(model_name: str, clear_memory_func: Any | None = None) -> bool:
    """Check if enough memory is available before loading a model.

    If memory is low, attempts to free memory by calling the clear function.

    Args:
        model_name: Name of the model to load (must be in MODEL_MEMORY_REQUIREMENTS)
        clear_memory_func: Optional function to call to free memory (e.g., gc.collect)

    Returns:
        True if enough memory is available, False otherwise
    """
    required_gb = MODEL_MEMORY_REQUIREMENTS.get(model_name, 2.0)  # Default 2GB
    ram, vram = get_available_memory_gb()

    # Use VRAM for GPU models, RAM for CPU
    device = get_device()
    available = vram if device != DeviceType.CPU else ram

    if available < required_gb:
        logger.warning(f"Low memory ({available:.1f}GB available) for {model_name} ({required_gb:.1f}GB required)")

        # Try to free memory
        if clear_memory_func is not None:
            logger.info("Attempting to free memory...")
            clear_memory_func()

            # Re-check
            ram, vram = get_available_memory_gb()
            available = vram if device != DeviceType.CPU else ram

            if available < required_gb:
                logger.error(f"Still insufficient memory ({available:.1f}GB) for {model_name}")
                return False
            else:
                logger.info(f"Memory freed, now {available:.1f}GB available")

    return True
