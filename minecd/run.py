"""The whole project in one command, step by step:

    python -m minecd.run --data data/minenetcd256 --out runs/first          # real run, needs a GPU
    python -m minecd.run --data data/minenetcd256 --out runs/check --quick  # does every step work?
"""
from pathlib import Path
import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from . import baselines, errors, metrics, serve
from .config import Config
from .data import MineChange, audit, build_index, download
from .train import eval_loader, load_best, predictor, train

MANIFEST = Path(__file__).parents[1] / "data" / "site_manifest.csv"


def step(title):
    print(f"\n=== {title} ({time.strftime('%H:%M')})", flush=True)


def check_data(cfg, manifest=MANIFEST):
    """Load the three splits and refuse to go on if a mine sits in two of them."""
    data = {s: MineChange(cfg.data_dir, s, augment=s == "train") for s in ("train", "val", "test")}
    index = pd.concat([build_index(d) for d in data.values()], ignore_index=True)
    facts = audit(index, manifest)
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    index.drop(columns=["before_md5", "after_md5"]).to_csv(out / "patch_index.csv", index=False)
    (out / "data_audit.json").write_text(json.dumps(facts, indent=2))
    print(json.dumps(facts, indent=2))
    if cfg.max_eval_patches:
        data["test"] = data["val"]   # the quick check never looks at the test mines
    return data, {s: index[index.split == s].changed.to_numpy() for s in data}


def score_baselines(cfg, data, changed):
    """Fit on training mines, choose thresholds on validation mines, score once on test mines."""
    val, test = eval_loader(data["val"], cfg), eval_loader(data["test"], cfg)
    blur = max((5, 15, 31), key=lambda k: metrics.run_model(baselines.Difference(k), val).best_threshold()[1])
    patches = 200 if cfg.max_train_patches else 4000
    methods = {"always changed": baselines.always,
               f"image difference (blur {blur})": baselines.Difference(blur),
               "pixel trees": baselines.PixelTrees().fit(data["train"], changed["train"], patches, cfg.seed)}
    tables = {}
    for name, method in methods.items():
        t0 = time.time()
        threshold, val_f1 = metrics.run_model(method, val).best_threshold()
        tables[name] = metrics.run_model(method, test, threshold)
        r = metrics.report(tables[name], cfg.metres_per_pixel)
        print(f"{name}: validation F1 {val_f1:.4f}, test F1 {r['f1']:.4f}, "
              f"threshold {threshold}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return tables


def score_network(cfg, data, device):
    model, threshold = load_best(cfg.out_dir, device)
    table = metrics.run_model(predictor(model, device), eval_loader(data["test"], cfg), threshold, device)
    return model, threshold, table


def write_results(cfg, tables, threshold, main="siamese u-net"):
    """results.json holds every number that the README and the resume may quote. They may be quoted only when
    official_test_set is true: the full 30 test mines, with patch counts that match the saved list."""
    out = Path(cfg.out_dir)
    span, samples = metrics.bootstrap_f1(tables, cfg.bootstrap_rounds, cfg.seed)
    checked = json.loads((out / "data_audit.json").read_text()).get("matches the saved mine list", False)
    results = dict(official_test_set=bool(checked and not cfg.max_eval_patches), config=json.loads((out / "config.json").read_text()),
                   threshold=threshold, machine=platform.platform(),
                   gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None, models={})
    for name, t in tables.items():
        results["models"][name] = dict(metrics.report(t, cfg.metres_per_pixel), f1_95_range=span[name])
        gap = samples[main] - samples[name]
        if name != main:
            results["models"][name]["network_minus_this_95_range"] = \
                np.nanpercentile(gap, [2.5, 97.5]).round(4).tolist()
    mines = metrics.by_site(tables[main], cfg.metres_per_pixel)
    mines.round(4).to_csv(out / "test_mines.csv")
    results["indian_test_mines"] = {s: {k: round(float(v), 4) for k, v in mines.loc[s].items()}
                                    for s in mines.index if s.startswith("India")}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    tables[main].to_csv(out / "test_patches.csv", index=False)
    print(pd.DataFrame({n: {k: m[k] for k in ("f1", "iou", "precision", "recall", "accuracy", "median_mine_f1",
          "median_abs_area_error_percent", "false_alarm_patches_percent")} for n, m in results["models"].items()}).T.to_string())
    print("\n95% range of F1 over mines:", span[main])
    print("\nMine by mine:\n", mines.round(3).to_string())
    return results


def study_errors(cfg, data, model, threshold, device):
    """Look for weak spots. While choices are still open this looks at validation mines only:
    picking a fix because it helps the test mines would turn them into training data."""
    out, ds = Path(cfg.out_dir), data[cfg.study_errors_on]
    table = metrics.run_model(predictor(model, device), eval_loader(ds, cfg), threshold, device)
    print("errors studied on:", cfg.study_errors_on)
    print(metrics.by_site(table, cfg.metres_per_pixel).round(3).to_string(), "\n")
    parts = errors.slices(table, errors.describe_patches(ds, table.row))
    parts.insert(0, "studied_on", cfg.study_errors_on)
    parts.to_csv(out / "error_slices.csv", index=False)
    print(parts.to_string(index=False))
    for title, rows in errors.picture_rows(table).items():
        if rows:
            errors.draw(ds, rows, predictor(model, device), threshold, title.capitalize(),
                        out / f"{title.replace(' ', '_')}.png", device)
    return parts


def export_and_check(cfg, data, table, model, threshold, device):
    """Export for CPU use, then prove that the served model gives the same answers."""
    out = Path(cfg.out_dir)
    path = out / "model.onnx"
    serve.export(model, threshold, path, cfg.metres_per_pixel, dict(encoder=cfg.encoder))
    detector = serve.Detector(path)
    rows = table.row.sample(min(16, len(table)), random_state=cfg.seed)
    gap = serve.parity(model, detector, data["test"], rows, device)
    a, b, _ = data["test"].raw(rows.iloc[0])
    detector.score(a, b)
    times = []
    for _ in range(20):
        t0 = time.perf_counter(); detector.score(a, b); times.append(1000 * (time.perf_counter() - t0))
    facts = dict(largest_score_gap_pytorch_vs_onnx=gap, patches_compared=len(rows),
                 cpu_ms_per_patch_median=round(float(np.median(times)), 1),
                 model_mb=round(path.stat().st_size / 1e6, 1), cpu=platform.processor() or platform.machine())
    (out / "serving_check.json").write_text(json.dumps(facts, indent=2))
    print(json.dumps(facts, indent=2))
    assert gap < 0.01, "the served model does not match the trained one"
    return facts


def run_all(cfg, device=None, manifest=MANIFEST):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    step("1. Check the data"); data, changed = check_data(cfg, manifest)
    step("2. Simple baselines"); tables = score_baselines(cfg, data, changed)
    step(f"3. Train the network on {device}"); train(cfg, data["train"], data["val"], changed["train"], device)
    step("4. Test on mines never seen"); model, threshold, table = score_network(cfg, data, device)
    tables["siamese u-net"] = table
    results = write_results(cfg, tables, threshold)
    step("5. Study the errors"); study_errors(cfg, data, model, threshold, device)
    step("6. Export for CPU serving"); export_and_check(cfg, data, table, model, threshold, device)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=Config.data_dir)
    p.add_argument("--out", default=Config.out_dir)
    p.add_argument("--encoder", default=Config.encoder)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    cfg = Config(data_dir=a.data, out_dir=a.out, encoder=a.encoder, epochs=a.epochs)
    if a.download:
        download(a.data)
    run_all(cfg.quick() if a.quick else cfg)
