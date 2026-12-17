"""Each file of a batch is described with its own LUT."""

from media_engine.batch.models import BatchRequest
from media_engine.batch.processor import file_lut_path


def test_each_file_gets_its_own_lut():
    request = BatchRequest(
        files=["/a/dji.mp4", "/a/sony.mp4"],
        lut_paths={"/a/dji.mp4": "/luts/dlog_to_rec709.cube"},
    )
    assert file_lut_path(request, "/a/dji.mp4") == "/luts/dlog_to_rec709.cube"
    assert file_lut_path(request, "/a/sony.mp4") is None


def test_the_batch_lut_is_the_fallback():
    request = BatchRequest(files=["/a/x.mp4"], lut_path="/luts/slog3.cube")
    assert file_lut_path(request, "/a/x.mp4") == "/luts/slog3.cube"
