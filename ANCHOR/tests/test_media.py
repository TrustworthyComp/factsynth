from pathlib import Path

from PIL import Image

from anchor.media import MediaProcessor


def test_ratio_mapping_uses_nearest_supported_ratio(tmp_path: Path):
    landscape = tmp_path / "wide.png"
    portrait = tmp_path / "portrait.png"
    square = tmp_path / "square.png"
    Image.new("RGB", (1920, 1080)).save(landscape)
    Image.new("RGB", (1080, 1920)).save(portrait)
    Image.new("RGB", (800, 800)).save(square)
    assert MediaProcessor.infer_ratio(landscape)[0] == "16:9"
    assert MediaProcessor.infer_ratio(portrait)[0] == "9:16"
    assert MediaProcessor.infer_ratio(square)[0] == "1:1"

