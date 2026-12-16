"""Model checking endpoints."""

import logging
import threading
import time
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from media_engine.config import get_free_memory_gb
from media_engine.extractors import (
    unload_clip_model,
    unload_face_model,
    unload_qwen_model,
    unload_whisper_model,
    unload_yolo_model,
)

router = APIRouter(tags=["models"])
logger = logging.getLogger(__name__)

# Store for model check results
_model_check_results: dict[str, dict] = {}
_model_check_status: dict[str, str] = {}  # "running", "complete", "error"


MODEL_KEYS = ("qwen_2b", "whisper_large", "clip", "yolo", "faces", "diarization")

# Checked when no selection is given. Speaker diarization needs a Hugging
# Face token and accepted model terms, so it is only checked when asked for.
DEFAULT_MODEL_KEYS = ("qwen_2b", "whisper_large", "clip", "yolo", "faces")


class ModelCheckRequest(BaseModel):
    """Which models to check (and so download). Without a body: all of them."""

    models: list[str] | None = None
    clip_model: str | None = None


def _check_diarization() -> None:
    """Load the diarization pipeline; raise with a reason a person can act on."""
    from media_engine.config import get_settings

    settings = get_settings()
    if not settings.hf_token:
        raise RuntimeError("No Hugging Face token set")
    try:
        from pyannote.audio import Pipeline  # type: ignore[import-not-found]
    except ImportError as e:
        # Name what is missing: a dependency of pyannote-audio is as fatal
        raise RuntimeError(f"pyannote-audio could not be loaded: {e}") from e
    model = settings.diarization_model
    try:
        pipeline = Pipeline.from_pretrained(model, token=settings.hf_token)
    except Exception as e:
        text = str(e)
        if any(s in text for s in ("401", "403", "gated", "accept", "Unauthorized", "restricted")):
            raise RuntimeError(f"No access to {model}: accept its terms at https://huggingface.co/{model} with the account the token belongs to") from e
        raise
    if pipeline is None:
        raise RuntimeError(f"No access to {model}: accept its terms at https://huggingface.co/{model} with the account the token belongs to")


def _run_model_checks(
    check_id: str,
    models: set[str] | None = None,
    clip_model: str | None = None,
) -> None:
    """Background task to check which models can load.

    Args:
        models: Keys of the models to check (see MODEL_KEYS); None = all.
        clip_model: CLIP model to load instead of the configured one.
    """
    from media_engine.extractors.clip import get_clip_backend
    from media_engine.extractors.objects_qwen import _get_qwen_model

    def wanted(key: str) -> bool:
        return key in models if models is not None else key in DEFAULT_MODEL_KEYS

    results: dict[str, dict] = {}
    _model_check_status[check_id] = "running"

    try:
        # Test Qwen 2B (requires qwen extras: pip install media-engine[qwen])
        if wanted("qwen_2b"):
            try:
                import importlib.util

                if importlib.util.find_spec("transformers") is None:
                    results["qwen_2b"] = {
                        "canLoad": False,
                        "error": "transformers not installed. Install with: pip install media-engine[qwen]",
                        "loadTimeSeconds": 0,
                    }
                else:
                    logger.info("Testing Qwen 2B model...")
                    start = time.time()
                    try:
                        _get_qwen_model("Qwen/Qwen3.5-2B")
                        results["qwen_2b"] = {
                            "canLoad": True,
                            "error": None,
                            "loadTimeSeconds": round(time.time() - start, 1),
                        }
                        unload_qwen_model()
                    except Exception as e:
                        results["qwen_2b"] = {
                            "canLoad": False,
                            "error": str(e),
                            "loadTimeSeconds": round(time.time() - start, 1),
                        }
            except Exception as e:
                results["qwen_2b"] = {
                    "canLoad": False,
                    "error": str(e),
                    "loadTimeSeconds": 0,
                }

        # Test Whisper large-v3
        if wanted("whisper_large"):
            logger.info("Testing Whisper large-v3 model...")
            start = time.time()
            try:
                from media_engine.config import has_cuda, is_apple_silicon

                if is_apple_silicon():
                    # Create a tiny silent audio file to test model loading
                    import tempfile
                    import wave

                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                        temp_path = f.name
                        # Write a minimal valid WAV file (0.1 second of silence)
                        with wave.open(f.name, "w") as wav:
                            wav.setnchannels(1)
                            wav.setsampwidth(2)
                            wav.setframerate(16000)
                            wav.writeframes(b"\x00" * 3200)  # 0.1s of silence

                    try:
                        import mlx_whisper  # type: ignore[import-not-found]

                        # This will load the model and transcribe the silent audio
                        mlx_whisper.transcribe(
                            temp_path,
                            path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
                        )
                    finally:
                        import os

                        os.unlink(temp_path)
                elif has_cuda():
                    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

                    WhisperModel("large-v3", device="cuda")
                else:
                    import whisper  # type: ignore[import-not-found]

                    whisper.load_model("large-v3")
                results["whisper_large"] = {
                    "canLoad": True,
                    "error": None,
                    "loadTimeSeconds": round(time.time() - start, 1),
                }
                unload_whisper_model()
            except Exception as e:
                results["whisper_large"] = {
                    "canLoad": False,
                    "error": str(e),
                    "loadTimeSeconds": round(time.time() - start, 1),
                }

        # Test CLIP
        if wanted("clip"):
            logger.info("Testing CLIP model...")
            start = time.time()
            try:
                # Backends load their weights lazily (SigLIP on first use):
                # encode once, so the model is really downloaded and loads
                # with its tokenizer, not only constructed
                get_clip_backend(clip_model).encode_text("a photo")
                results["clip"] = {
                    "canLoad": True,
                    "error": None,
                    "loadTimeSeconds": round(time.time() - start, 1),
                }
                unload_clip_model()
            except Exception as e:
                results["clip"] = {
                    "canLoad": False,
                    "error": str(e),
                    "loadTimeSeconds": round(time.time() - start, 1),
                }

        # Test YOLO (the model the current settings would actually load)
        if wanted("yolo"):
            logger.info("Testing YOLO model...")
            start = time.time()
            try:
                import os

                from ultralytics import YOLO  # type: ignore[import-not-found]

                from media_engine.config import get_settings

                # Resolve to a writable directory — CWD is read-only inside a
                # macOS .app bundle and ultralytics would otherwise download to
                # CWD. Mirrors the resolution used in extractors/objects.py.
                weights_dir = os.path.join(
                    os.environ.get(
                        "TORCH_HOME",
                        os.path.join(os.path.expanduser("~"), ".cache", "torch"),
                    ),
                    "ultralytics",
                )
                os.makedirs(weights_dir, exist_ok=True)
                YOLO(os.path.join(weights_dir, get_settings().get_yolo_model()))
                results["yolo"] = {
                    "canLoad": True,
                    "error": None,
                    "loadTimeSeconds": round(time.time() - start, 1),
                }
                unload_yolo_model()
            except Exception as e:
                results["yolo"] = {
                    "canLoad": False,
                    "error": str(e),
                    "loadTimeSeconds": round(time.time() - start, 1),
                }

        # Test Face detection (DeepFace)
        if wanted("faces"):
            logger.info("Testing Face detection model...")
            start = time.time()
            try:
                from deepface import DeepFace  # type: ignore[import-not-found]

                DeepFace.build_model("Facenet")
                results["faces"] = {
                    "canLoad": True,
                    "error": None,
                    "loadTimeSeconds": round(time.time() - start, 1),
                }
                unload_face_model()
            except Exception as e:
                results["faces"] = {
                    "canLoad": False,
                    "error": str(e),
                    "loadTimeSeconds": round(time.time() - start, 1),
                }

        # Speaker diarization (pyannote): loads the pipeline with the token,
        # which downloads it once the model's terms are accepted
        if wanted("diarization"):
            logger.info("Testing speaker diarization model...")
            start = time.time()
            try:
                results["diarization"] = {
                    "canLoad": True,
                    "error": None,
                    "loadTimeSeconds": 0,
                }
                _check_diarization()
                results["diarization"]["loadTimeSeconds"] = round(time.time() - start, 1)
            except Exception as e:
                results["diarization"] = {
                    "canLoad": False,
                    "error": str(e),
                    "loadTimeSeconds": round(time.time() - start, 1),
                }

        _model_check_results[check_id] = {
            "results": results,
            "freeMemoryGb": get_free_memory_gb(),
        }
        _model_check_status[check_id] = "complete"
        logger.info(f"Model check {check_id} complete: {results}")

    except Exception as e:
        logger.error(f"Model check {check_id} failed: {e}")
        _model_check_status[check_id] = "error"
        _model_check_results[check_id] = {"error": str(e)}


@router.post("/check-models")
async def start_model_check(request: ModelCheckRequest | None = None):
    """Start checking which models can actually load (downloading them if needed).

    The optional body picks the models (keys in MODEL_KEYS) and the CLIP model;
    without one, every model is checked with the configured CLIP model.

    Returns immediately with a check_id. Poll GET /check-models/{check_id} for results.
    Takes 30-60 seconds to complete.
    """
    models = None
    clip_model = None
    if request is not None:
        if request.models is not None:
            unknown = sorted(set(request.models) - set(MODEL_KEYS))
            if unknown:
                raise HTTPException(status_code=400, detail=f"Unknown models: {', '.join(unknown)}")
            models = set(request.models)
        clip_model = request.clip_model

    check_id = str(uuid.uuid4())[:8]

    # Start background thread
    thread = threading.Thread(target=_run_model_checks, args=(check_id, models, clip_model), daemon=True)
    thread.start()

    return {"check_id": check_id, "status": "running"}


@router.get("/check-models/{check_id}")
async def get_model_check_result(check_id: str):
    """Get the result of a model check.

    Returns status: "running", "complete", or "error".
    When complete, includes models dict with load results.
    """
    status = _model_check_status.get(check_id, "not_found")

    if status == "not_found":
        raise HTTPException(status_code=404, detail=f"Check ID {check_id} not found")

    if status == "running":
        return {"check_id": check_id, "status": "running"}

    # Complete or error - return results
    result = _model_check_results.get(check_id, {})
    return {"check_id": check_id, "status": status, **result}
