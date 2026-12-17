"""DJI cameras report bt709 in the video stream whatever they record; the
colour mode is only in their own tags."""

from media_engine.extractors.metadata.dji import DJIExtractor, _color_from_tags
from media_engine.schemas import Codec, ColorSpace, Metadata, Resolution

# Format tags of an Osmo Pocket 4P clip recorded in D-Log (ffprobe)
POCKET_4P_TAGS = {
    "major_brand": "isom",
    "encoder": "DJI OsmoPocket4P",
    "com.dji.camera.CameraModel": "PP-041",
    "com.dji.camera.ColorGammaSxS": "D-Log",
    "com.dji.camera.LensType": "20mm F2",
}


def probe(tags, transfer="bt709"):
    return {
        "format": {"tags": tags},
        "streams": [{"codec_type": "video", "color_transfer": transfer, "tags": {"handler_name": "VideoHandler"}}],
    }


def lower(tags):
    return {k.lower(): v for k, v in tags.items()}


def test_the_camera_tag_names_the_log_curve():
    assert _color_from_tags(lower(POCKET_4P_TAGS)) == "D-Log"
    assert _color_from_tags(lower({**POCKET_4P_TAGS, "com.dji.camera.ColorGammaSxS": "D-Log M"})) == "D-Log M"


def test_normal_says_nothing_and_the_comment_still_counts():
    assert _color_from_tags(lower({**POCKET_4P_TAGS, "com.dji.camera.ColorGammaSxS": "Normal"})) is None
    assert _color_from_tags({"comment": "DE=D-Log, Type=Normal, HQ=Normal, Mode=P"}) == "D-Log"
    assert _color_from_tags({}) is None


def test_a_pocket_4p_clip_is_log_not_bt709():
    data = probe(POCKET_4P_TAGS)
    extractor = DJIExtractor()
    assert extractor.detect(data, "/footage/DJI_20261211120846_0001_D.MP4")
    base = Metadata(
        duration=3.9,
        resolution=Resolution(width=3840, height=2160),
        codec=Codec(video="hevc"),
        file_size=1,
        color_space=ColorSpace(transfer="bt709"),
    )
    meta = extractor.extract(data, "/footage/DJI_20261211120846_0001_D.MP4", base)
    assert meta.color_space is not None
    assert meta.color_space.transfer == "D-Log"
