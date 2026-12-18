"""交付一致性测试：文档中引用的核心数字必须与仓库实测产物一致。"""
import json


def test_calibration_files_are_consistent(root):
    a = json.loads((root / "models" / "calibration.json").read_text(encoding="utf-8"))
    b = json.loads((root / "outputs" / "mbv3_large_pair" / "calibration.json").read_text(encoding="utf-8"))
    assert a["classes"] == b["classes"] and len(a["classes"]) == 13
    assert a["input_size"] == 160
    assert abs(a["temperature_T"] - 0.5723370909690857) < 1e-6
    assert a["reject_tau"] == 0.865


def test_main_metrics_numbers(root):
    m = json.loads((root / "outputs" / "mbv3_large_pair" / "metrics.json").read_text(encoding="utf-8"))
    t = m["test"]
    assert t["n"] == 520
    assert round(t["top1"], 4) == 0.9038
    assert round(t["top3"], 4) == 0.9808
    assert round(t["ece_raw"], 4) == 0.2036
    assert round(t["ece_cal"], 4) == 0.0387
    assert t["coverage"] == 0.75 and t["reject_rate"] == 0.25
    assert round(t["selective_acc"], 4) == 0.9744


def test_baselines_exist(root):
    for name in ("mbv3_large_ce", "resnet18", "shufflenet_v2"):
        p = root / "outputs" / name / "metrics.json"
        assert p.exists(), name
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["test"]["n"] == 520
