import json

from minecd.config import Config
from minecd.run import run_all


def test_every_step_runs_on_made_up_mines(fake_data, tmp_path):
    cfg = Config(data_dir=str(fake_data), out_dir=str(tmp_path / "run"), encoder="resnet18", pretrained=False,
                 workers=0, batch_size=8).quick(max_train_patches=32, max_eval_patches=40, bootstrap_rounds=50)
    results = run_all(cfg, "cpu", manifest=None)
    assert results["official_test_set"] is False   # made-up mines must never look like a real result
    out = tmp_path / "run"
    for name in ("results.json", "test_mines.csv", "error_slices.csv", "model.onnx",
                 "serving_check.json", "training_log.csv", "data_audit.json"):
        assert (out / name).stat().st_size > 0
    assert (out / "missed_change.png").exists() or (out / "false_alarm.png").exists()
    assert set(json.loads((out / "results.json").read_text())["models"]) >= {"always changed", "pixel trees", "siamese u-net"}
