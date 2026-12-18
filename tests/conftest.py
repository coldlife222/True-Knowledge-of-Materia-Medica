import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def sample_image_path(root: Path) -> Path:
    files = sorted((root / "data" / "herb13" / "test" / "白术").glob("*.jpg"))
    if not files:
        pytest.skip("缺少 data/herb13 子集样例")
    return files[0]


@pytest.fixture(scope="session")
def predictor():
    from predictor import Predictor

    return Predictor(warmup=False)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from api import app

    with TestClient(app) as c:
        yield c
