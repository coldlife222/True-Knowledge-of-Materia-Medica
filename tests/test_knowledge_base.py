from PIL import Image

from knowledge_base import KB_PATH, clear_cache, get_herb, image_quality, load_kb, quality_hint


def test_knowledge_base_complete():
    kb = load_kb()
    assert KB_PATH.endswith("herbs.json")
    assert len(kb["herbs"]) == 13
    for name, item in kb["herbs"].items():
        assert name and item.get("traits"), name
        assert item.get("source"), name


def test_get_herb_known_and_unknown():
    herb = get_herb("白术")
    assert herb["category"] == "根及根茎类"
    assert isinstance(herb["traits"], list) and herb["traits"]
    assert get_herb("不存在的药材") is None
    assert get_herb("") is None


def test_clear_cache_reloads():
    a = get_herb("白术")
    clear_cache()
    b = get_herb("白术")
    assert a == b


def test_image_quality_on_dataset_sample(sample_image_path):
    img = Image.open(sample_image_path).convert("RGB")
    ok, hints, metrics = image_quality(img)
    assert isinstance(ok, bool) and isinstance(hints, list)
    assert set(metrics) == {"width", "height", "laplacian_var", "mean_brightness"}
    assert metrics["width"] == img.width and metrics["height"] == img.height


def test_image_quality_flags_tiny_and_dark():
    tiny = Image.new("RGB", (100, 100), (10, 10, 10))
    ok, hints, _ = image_quality(tiny)
    assert ok is False
    assert any("分辨率" in h for h in hints)
    assert any("过暗" in h for h in hints)


def test_quality_hint_dark_image_warns():
    dark = Image.new("RGB", (256, 256), (20, 15, 10))
    res = quality_hint(dark)
    assert res["level"] == "注意"
    assert res["hints"] and "不能替代" in res["disclaimer"]
    assert res["metrics"]["dark_pixel_ratio"] == 1.0


def test_quality_hint_bright_image_normal():
    bright = Image.new("RGB", (256, 256), (245, 245, 245))
    res = quality_hint(bright)
    assert res["level"] == "正常"
    assert res["metrics"]["dark_pixel_ratio"] == 0.0


def test_quality_hint_deterministic(sample_image_path):
    img = Image.open(sample_image_path).convert("RGB")
    assert quality_hint(img) == quality_hint(img)
