"""Pack the package into one Kaggle notebook, so that there is a single file to upload."""
from pathlib import Path
import sys

import nbformat as nbf

ROOT = Path(__file__).parents[1]
FILES = ["minecd/__init__.py", "minecd/config.py", "minecd/preprocess.py", "minecd/data.py", "minecd/metrics.py",
         "minecd/baselines.py", "minecd/model.py", "minecd/train.py", "minecd/errors.py", "minecd/serve.py",
         "minecd/run.py", "data/site_manifest.csv"]
WHY = {
    "minecd/config.py": "Every setting of the run.",
    "minecd/preprocess.py": "Image preparation, shared by training and serving.",
    "minecd/data.py": "Reading the patches, the leak check and the sampler.",
    "minecd/metrics.py": "F1 pooled and mine by mine, area error, and the range from redrawing mines.",
    "minecd/baselines.py": "The simple methods that the network has to beat.",
    "minecd/model.py": "The Siamese U-Net.",
    "minecd/train.py": "The training loop. It can resume, and it stops before the session ends.",
    "minecd/errors.py": "Where the model fails, in numbers and pictures.",
    "minecd/serve.py": "ONNX export and the CPU version that the API uses.",
    "minecd/run.py": "The steps in order.",
}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("""# What changed at this mine?

A Siamese U-Net that marks the land that changed between two satellite images of a mine. It trains on 60 mines, is tuned on 10 and is tested on 30 mines that it has never seen, one of them in India.

**To run it on Kaggle**

1. In the right panel, set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
2. Press **Save Version**, choose **Save & Run All (Commit)** and close the tab. It runs on Kaggle's side.
3. When it's done, open the version, go to **Output** and download **results.zip**.

There is nothing to edit. A small check of every step runs first, so a problem shows early. Its scores mean nothing, and it never looks at the test mines.

Data: MineNetCD (Yu et al., IEEE TGRS 2024), CC BY 4.0, read from the Hugging Face Hub as MineNetCD256."""),
         code("""import importlib.util, os, subprocess, sys
missing = [p for p in ("onnx", "onnxruntime", "onnxscript", "huggingface_hub", "pyarrow") if importlib.util.find_spec(p) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
for folder in ("minecd", "data", "runs"):
    os.makedirs(folder, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "agg")
import torch
print("PyTorch", torch.__version__, "| GPU:", torch.cuda.get_device_name() if torch.cuda.is_available() else "none")""")]
cells.append(md("## The code\nEach cell below writes one file of the project."))
for f in FILES:
    if f in WHY:
        cells.append(md(f"**{f}**: {WHY[f]}"))
    cells.append(code(f"%%writefile {f}\n{(ROOT / f).read_text().rstrip()}"))
cells += [md("""## Get the data
1.96 GB from the Hugging Face Hub, no account needed."""),
          code("""import sys
sys.path.insert(0, ".")
from minecd import run
from minecd.config import Config
from minecd.data import download

DATA = os.environ.get("MINECD_DATA", "/tmp/minenetcd256")
REAL = "MINECD_DATA" not in os.environ      # the variable is set only when testing on made-up mines
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if REAL:
    assert DEVICE == "cuda", "Turn the GPU on: right panel, Accelerator, GPU T4 x2."
    download(DATA)
cfg = Config(data_dir=DATA, out_dir="runs/first")
if not REAL:
    cfg.encoder, cfg.pretrained, cfg.epochs, cfg.batch_size, cfg.workers = "resnet18", False, 1, 8, 2
    cfg.bootstrap_rounds = 100
assert run.MANIFEST.exists()
manifest = run.MANIFEST if REAL else None"""),
          md("## A quick check of every step\nA few hundred patches, one epoch. Ignore these scores."),
          code("""quick = cfg.quick(out_dir="runs/check") if REAL else cfg.quick(out_dir="runs/check", max_train_patches=16, max_eval_patches=16)
run.run_all(quick, DEVICE, manifest);"""),
          md("""## 1. Check the data
No mine may sit in two splits, and no image may appear twice. The counts must match the saved mine list."""),
          code("data, changed = run.check_data(cfg, manifest)"),
          md("""## 2. Simple baselines
Thresholds are chosen on the 10 validation mines. "Always changed" shows the F1 that costs nothing."""),
          code("tables = run.score_baselines(cfg, data, changed)"),
          md("## 3. Train the network\nThe best epoch and the threshold are chosen on validation mines."),
          code("run.train(cfg, data[\"train\"], data[\"val\"], changed[\"train\"], DEVICE);"),
          md("""## 4. Test on 30 mines never seen
These mines never decide anything about the model. The best score I found published for this test set is an F1 of about 0.70, from a much larger model trained on eight A100 GPUs."""),
          code("""model, threshold, table = run.score_network(cfg, data, DEVICE)
tables["siamese u-net"] = table
results = run.write_results(cfg, tables, threshold)"""),
          md("## 5. Study the errors\nOn the validation mines. Choosing a fix because it helps the test mines would make the test unfair."),
          code("""run.study_errors(cfg, data, model, threshold, DEVICE)
from IPython.display import Image, display
for name in ("missed_change", "false_alarm"):
    if os.path.exists(f"{cfg.out_dir}/{name}.png"):
        display(Image(f"{cfg.out_dir}/{name}.png"))"""),
          md("## 6. Export for CPU serving\nThe exported model must give the same scores as the trained one."),
          code("run.export_and_check(cfg, data, table, model, threshold, DEVICE);"),
          md("## 7. Pack the results\nDownload **results.zip** from the Output tab. The trained model, **model.onnx**, sits beside it."),
          code("""import shutil, zipfile
from pathlib import Path
out = Path(cfg.out_dir)
with zipfile.ZipFile("results.zip", "w", zipfile.ZIP_DEFLATED) as z:      # numbers and pictures only, small enough to send
    for f in sorted(out.iterdir()):
        if f.suffix in (".json", ".csv", ".png"):
            z.write(f, f.name)
for name in ("model.onnx", "model.json", "best.pt"):
    shutil.copy(out / name, name)
shutil.rmtree("runs/check", ignore_errors=True)
print("results.zip:", round(Path("results.zip").stat().st_size / 1e6, 1), "MB")""")]

nb = nbf.v4.new_notebook(cells=cells, metadata=dict(
    kernelspec=dict(name="python3", display_name="Python 3", language="python"),
    language_info=dict(name="python")))
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i}"
out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "mine-change-detection-kaggle.ipynb")
nbf.validate(nb)
nbf.write(nb, out)
print(out, len(cells), "cells")
