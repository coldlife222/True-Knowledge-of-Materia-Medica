"""配置模块测试：默认值、环境变量覆盖与非法边界 fail-fast。"""
import pytest

from settings import Settings


def test_defaults_are_valid():
    s = Settings()
    assert s.max_topk == 5 and s.max_concurrency == 2
    assert s.max_upload_bytes == 8 * 1024 * 1024


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("BENCAO_MAX_TOPK", "3")
    monkeypatch.setenv("BENCAO_MAX_CONCURRENCY", "4")
    monkeypatch.setenv("BENCAO_LOG_JSON", "false")
    s = Settings.from_env()
    assert s.max_topk == 3 and s.max_concurrency == 4 and s.log_json is False


@pytest.mark.parametrize("kwargs", [
    {"max_upload_bytes": 10},
    {"max_image_pixels": 100},
    {"min_image_side": 4},
    {"max_topk": 0},
    {"max_topk": 11},
    {"max_concurrency": 0},
    {"intra_op_threads": -1},
])
def test_invalid_bounds_fail_fast(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
