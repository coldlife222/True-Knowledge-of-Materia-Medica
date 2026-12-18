import math

import numpy as np
import pytest
from PIL import Image

from errors import ModelNotReadyError
from predictor import Predictor


def test_info_contract(predictor):
    info = predictor.info()
    assert info["num_classes"] == 13
    assert info["input_size"] == 160
    assert info["arch"] == "mbv3_large"
    assert info["providers"] == ["CPUExecutionProvider"]
    assert info["size_mb"] > 0
    assert len(predictor.classes) == 13


def test_preprocess_shape_and_dtype(predictor):
    x = predictor.preprocess(Image.new("RGB", (300, 200), (128, 128, 128)))
    assert x.shape == (1, 3, 160, 160)
    assert x.dtype == np.float32
    assert np.isfinite(x).all()


def test_softmax_is_distribution(predictor):
    z = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    p = predictor.softmax(z)
    assert math.isclose(float(p.sum()), 1.0, rel_tol=1e-9)
    assert (p >= 0).all()


def test_predict_output_contract(predictor, sample_image_path):
    img = Image.open(sample_image_path).convert("RGB")
    res = predictor.predict(img, topk=3)
    assert len(res["topk"]) == 3
    assert res["top1"] == res["topk"][0]["name"]
    assert 0.0 <= res["top1_prob"] <= 1.0
    assert res["rejected"] == (res["top1_prob"] < res["tau"])
    assert res["tau"] == round(predictor.tau, 3)
    assert res["temperature"] == round(predictor.T, 3)
    assert res["latency_ms"] >= 0
    probs = [t["cal_prob"] for t in res["topk"]]
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) <= 1.0001


def test_predict_is_deterministic(predictor, sample_image_path):
    img = Image.open(sample_image_path).convert("RGB")
    a = predictor.predict(img)
    b = predictor.predict(img)
    assert a["topk"] == b["topk"]
    assert a["top1"] == b["top1"] and a["rejected"] == b["rejected"]


def test_topk_bounds(predictor, sample_image_path):
    img = Image.open(sample_image_path).convert("RGB")
    with pytest.raises(ValueError):
        predictor.predict(img, topk=0)
    with pytest.raises(ValueError):
        predictor.predict(img, topk=14)
    assert len(predictor.predict(img, topk=13)["topk"]) == 13


def test_tau_override_forces_rejection(sample_image_path):
    p = Predictor(tau_override=0.9999, warmup=False)
    img = Image.open(sample_image_path).convert("RGB")
    assert p.predict(img)["rejected"] is True


def test_invalid_tau_fails_fast():
    with pytest.raises(ModelNotReadyError):
        Predictor(tau_override=1.5, warmup=False)


def test_missing_model_fails_fast():
    with pytest.raises(ModelNotReadyError):
        Predictor(onnx_path="models/not_exists.onnx", warmup=False)


def test_topk_bool_rejected(predictor, sample_image_path):
    img = Image.open(sample_image_path).convert("RGB")
    with pytest.raises(ValueError):
        predictor.predict(img, topk=True)
