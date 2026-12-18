import io

from PIL import Image

from schemas import PredictResponse


def _files(data: bytes, name: str = "sample.jpg", ctype: str = "image/jpeg"):
    return {"file": (name, data, ctype)}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["classes"] == 13 and body["tau"] == 0.865
    assert r.headers.get("x-request-id")


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_predict_ok(client, sample_image_path):
    r = client.post("/predict", files=_files(sample_image_path.read_bytes()), headers={"X-Request-ID": "ci-test-1"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "ci-test-1"
    body = PredictResponse.model_validate(r.json())
    assert body.request_id == "ci-test-1"
    assert body.image.format == "JPEG"
    assert len(body.recognition.topk) == 3
    assert body.recognition.tau == 0.865
    assert body.knowledge.category is not None
    assert "不构成诊断" in body.disclaimer
    assert body.model.num_classes == 13


def test_predict_v1_topk(client, sample_image_path):
    r = client.post("/v1/predict?topk=5", files=_files(sample_image_path.read_bytes()))
    assert r.status_code == 200
    assert len(r.json()["recognition"]["topk"]) == 5


def test_topk_out_of_range(client, sample_image_path):
    data = sample_image_path.read_bytes()
    for k in (0, 6):
        r = client.post(f"/predict?topk={k}", files=_files(data))
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "VALIDATION_ERROR"
        assert r.json()["error"]["request_id"]


def test_missing_file_field(client):
    r = client.post("/predict")
    assert r.status_code == 422


def test_unsupported_content_type(client, sample_image_path):
    r = client.post("/predict", files=_files(sample_image_path.read_bytes(), "x.txt", "text/plain"))
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_corrupt_image(client):
    r = client.post("/predict", files=_files(b"not-an-image"))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_IMAGE"


def test_real_bmp_masquerading_as_jpeg(client):
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), (128, 128, 128)).save(buf, format="BMP")
    r = client.post("/predict", files=_files(buf.getvalue()))
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_tiny_image(client):
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), (128, 128, 128)).save(buf, format="JPEG")
    r = client.post("/predict", files=_files(buf.getvalue()))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_IMAGE"


def test_payload_too_large(client):
    big = b"\x00" * (8 * 1024 * 1024 + 1)
    r = client.post("/predict", files=_files(big))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_openapi_schema_available(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    schema = r.json()
    assert "/predict" in schema["paths"] and "/v1/predict" in schema["paths"]
    assert "PredictResponse" in schema["components"]["schemas"]


def test_invalid_request_id_is_replaced(client):
    r = client.get("/health", headers={"X-Request-ID": "bad id!!/x"})
    assert r.status_code == 200
    rid = r.headers["x-request-id"]
    assert rid != "bad id!!/x" and len(rid) == 16 and rid.isalnum()


def test_security_headers_present(client):
    r = client.get("/health")
    assert r.headers.get("x-content-type-options") == "nosniff"
