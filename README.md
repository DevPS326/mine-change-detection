# Mine change detection

Pixel-level land-change segmentation from two co-registered satellite images of a mine. A Siamese U-Net with a shared ResNet-34 encoder predicts a change mask; a CPU ONNX Runtime/FastAPI demo overlays it on the newer image and estimates the changed area.

[Live browser demo](https://mine-change-detection.vercel.app/) — runs the original SHA-256-verified ONNX model in the visitor's browser, with no inference API or key. Supports six validation samples and uploaded aligned 256 × 256 pairs. The initial model download is about 102 MB. [Hosted browser smoke test (local + production HTTPS)](https://github.com/DevPS326/mine-change-detection/actions/runs/52450345428): selected validation example F1 0.9244 (10,530 changed pixels), unchanged control 0 changed pixels, no page errors. See [browser verification evidence](evidence/browser_web_check.json). The browser version is distinct from the local FastAPI tiled-image demo.

This is a research prototype for prioritizing manual environmental inspection — not proof of illegal activity, vegetation loss, or a measured regulatory boundary.

![Actual CPU demo showing the older and newer images, estimated change overlay and dataset reference mask](docs/demo-screenshot.jpg)

[Browser smoke-test evidence](evidence/ui_check.json) · [Successful public-download and browser verification workflow](https://github.com/DevPS326/mine-change-detection/actions/runs/52216782934).

### Example prediction (validation F1 0.9244)

| Older image | Newer image | Model mask | Dataset reference |
|---|---|---|---|
| ![Older image](service/samples/success-southafrica-05-2364/before.png) | ![Newer image](service/samples/success-southafrica-05-2364/after.png) | ![Predicted change mask](service/samples/success-southafrica-05-2364/prediction.png) | ![Reference change mask](service/samples/success-southafrica-05-2364/label.png) |

Selected illustrative success; white pixels in the masks indicate change. The interactive demo overlays the predicted mask in red on the newer image.

## Results

The completed original training run ([Kaggle log; may require author access](https://www.kaggle.com/code/devpratapsingh326/notebookf6bdc11cd0/log?scriptVersionId=388767656)) reports the following **pooled change-class scores on the official 30-mine test split (19,355 patches)**. Numbers and limitations are transcribed in [evidence/full_run.json](evidence/full_run.json).

| Method | Test F1 | Change IoU |
|---|---:|---:|
| Always changed | 0.2239 | 0.1260 |
| Image difference | 0.2730 | 0.1581 |
| Boosted pixel trees | 0.3222 | 0.1920 |
| Siamese U-Net | **0.6862** | **0.5223** |

- Precision: 0.6451; recall: 0.7329; median per-mine F1: 0.7185.
- Whole-mine bootstrap 95% interval for pooled F1: 0.6388–0.7282 (not proof of equivalence).
- Median absolute mine-level area error: 18.4%; 15.92% of unchanged patches had more than 1% of pixels flagged.
- Validation selected epoch 14 of 20 (F1 0.7144) and threshold 0.38.
- Reference: the dataset authors' [UCD MineNetCD256 benchmark](https://github.com/AI4RS/UCD#minenetcd256) reports ChangeFFT F1 0.6963, 1.01 percentage points above this run. This is context, not a controlled head-to-head comparison or SOTA claim.

## Completed checkpoint audit

The inference-only audit reloaded the original best ResNet-34 checkpoint, used no test labels or predictions, performed no training or threshold tuning, and reproduced the stored validation F1 exactly. It covered all 4,613 validation patches across 10 mines at threshold 0.38.

| Check | Result |
|---|---:|
| Stored / reproduced validation F1 | 0.7144297 / 0.7144297 |
| Absolute reproduction delta | 0 |
| Identical-date inputs (A,A and B,B) flagged pixels | 0% for either |
| Forward vs reversed predicted mask IoU | 0.5031 |
| Pixel disagreement when reversing dates | 5.76% |
| Reversed-date validation F1 | 0.5894 |
| Exact train–test duplicate image hashes | 2 (one test patch) |

The same-date screen passed, but the temporal-symmetry screen failed. The test score remains on the original official split; it has not been recomputed after deduplication. The audit generated 50 validation cases for manual review; it did not establish a dataset-wide label error rate.

Evidence: [completed audit summary](evidence/audit_summary.json), [machine-printed JSON captured directly from the completed Kaggle audit cell](evidence/audit_console_capture.json), [raw visible console output](evidence/audit_console_output.txt), and [reproducible audit notebook](mine-change-detection-audit-v2.ipynb). The raw output is captured from the completed notebook; the original `audit-evidence.zip` was not available to extract.

## Architecture and evaluation

```mermaid
flowchart LR
  A["Older RGB image"] --> E["Shared ResNet-34 encoder"]
  B["Newer RGB image"] --> E
  E --> F["Multi-scale fusion: a, b, |a-b|"]
  F --> D["U-Net decoder + skip connections"]
  D --> P["Pixel probability"]
  P --> M["Threshold 0.38 → change mask"]
  M --> H["Overlay + area estimate"]
```

MineNetCD256 consists of 71,711 aligned RGB pairs (256×256 pixels, nominal 1.2 m/pixel). Sites, not random neighboring tiles, define splits.

| Split | Mines | Patches |
|---|---:|---:|
| Train | 60 | 47,743 |
| Validation | 10 | 4,613 |
| Test | 30 | 19,355 |

Training uses ImageNet initialization; all nonempty masks plus an equal-sized fresh draw of blank patches each epoch; geometric augmentation applied identically to both images and labels; independent color jitter for each date; BCE-with-logits + Dice loss. Epoch and threshold are selected on validation. The original test score is retained without retraining.

## Run the demo locally (CPU)

1. Install Python 3.10+ and dependencies:
   ```bash
   python -m pip install -r requirements-serve.txt
   ```
2. Download the original full-run `model.onnx` from [direct ONNX download (v1.0.0)](https://github.com/DevPS326/mine-change-detection/releases/download/v1.0.0/model.onnx) and place it at `artifacts/model.onnx`. The matching threshold/scale card is checked in at `artifacts/model.json`. Do not use the quick-check model. Verify SHA-256: `36986bfb487e9ce81aac315815a390c8d9a06ff592bf789c08ddd5790d376f22` (101,987,812 bytes). The Kaggle log is retained as a training reference; Kaggle access is not required for the demo. See the [public release](https://github.com/DevPS326/mine-change-detection/releases/tag/v1.0.0) and [successful model transfer workflow](https://github.com/DevPS326/mine-change-detection/actions/runs/52216533932).
3. Run:
   ```bash
   python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
   ```
4. Open http://127.0.0.1:8000 and select a validation sample, or upload two equally sized, aligned PNG/JPEG images (older first). Enter their verified metres per pixel. The red overlay is the estimated change mask; download the binary mask if needed.

The API refuses invalid inputs. The model file is deliberately excluded from Git (approximately 102 MB); SHA-256 for the model supplied by the author is in the evidence file. It is not an approximation based on RGB subtraction. The full Kaggle run measured a maximum PyTorch–ONNX score gap of 0.00743 over 16 patches, under the original 0.01 acceptance threshold, and median CPU latency 126.1 ms/256×256 patch on that machine. Actual latency depends on CPU and image size.

## Verified demo checks

The supplied trained ONNX model was loaded and tested through the local API on six real validation examples from three mines. The demo starts with a selected success case and also includes failures, a mixed case and an unchanged control. The dataset reference mask is visible alongside the prediction. [Demo check](evidence/demo_check.json) verifies mask dimensions, API/direct-model mask equality, changed pixel count, area, model readiness and rejection of malformed inputs. These are serving checks—not a new estimate of overall accuracy. The HTML and JavaScript were syntax checked. The original synthetic unit/integration suite passed 19/19 tests on CPU ([test summary](evidence/test_summary.json)).

| Validation example | Role | Sample F1 |
|---|---|---:|
| SouthAfrica_05, row 2364 | Selected success | 0.9244 |
| SouthAfrica_11, row 4302 | Selected success | 0.8859 |
| Chile_01, row 0 | Unchanged control (0% predicted change) | N/A |
| Chile_01, row 56 | Failure: small change | 0.0000 |
| Chile_01, row 8 | Failure: substantial change | 0.1687 |
| Chile_01, row 16 | Mixed: large change | 0.7535 |

The two added successes were intentionally selected by measured F1 ([selection record](evidence/showcase_selection.json)); they are not a representative performance estimate. The substantial-change example may have an annotation omission in the right-hand block; this has not been independently adjudicated, so the original reference remains unchanged.

The full checkpoint audit above establishes order sensitivity. Demo sample checks are illustrative, and the upload interface requires older-first/newer-second order.

## Reproduce the experiment

```bash
python -m pip install -r requirements.txt
python -m pytest
python -m minecd.run --download --quick --out runs/check
python -m minecd.run --data data/minenetcd256 --out runs/first
```

The quick run is a pipeline smoke test, not a benchmark. Use [the self-contained Kaggle notebook](mine-change-detection-kaggle.ipynb) with GPU and Internet for the original experiment. Training needs substantial memory, compute and the public dataset; the CPU demo does not need the full dataset.

## Limitations

- Zero cross-split mine identifiers, but the completed hash audit found two unique identical encoded images in one test patch shared with training. The score is on the official split, not a strictly deduplicated benchmark. No geographic near-duplicate audit was performed.
- Validation F1 for patches with nonzero change covering under 5% of pixels was only 0.1325 (198 patches), versus 0.8624 for patches with over 60% changed pixels (300 patches). Large color shifts also reduced F1.
- India_06 test F1 was 0.530 with estimated change area 68.7% larger than the labels; the model should not be used as a precise measurement instrument.
- RGB-only, nominal 1.2 m imagery; not validated across sensors, 10 m imagery, poorly aligned pairs, or new geographic regions. Both dates must be co-registered and at the same scale.
- Binary labels do not identify the cause or type of land change. Reference masks are imperfect; prediction is not a legal or environmental conclusion.
- Fusion includes ordered features a and b; full validation swap-mask IoU was 0.5031 and reversed-date F1 fell from 0.7144 to 0.5894. Preserve chronological input order.
- With unknown ground sampling distance, hectares are not meaningful. The demo labels all areas as estimates.

## Project layout

- `minecd/`: data loading, model, training, baselines, evaluation and ONNX serving.
- `service/`: browser demo and FastAPI endpoints; public validation samples.
- `artifacts/`: model metadata; place downloaded ONNX here.
- `evidence/`: verified run metrics and model checks.
- `tests/`: synthetic pipeline, metrics, API and deployment tests.

## Dataset and attribution

MineNetCD: Weikang Yu, Xiaokang Zhang, Richard Gloaguen, Xiao Xiang Zhu, and Pedram Ghamisi, IEEE TGRS (2024), [DOI 10.1109/TGRS.2024.3491715](https://doi.org/10.1109/TGRS.2024.3491715). [Dataset publication](https://rodare.hzdr.de/record/3251), [MineNetCD256 on Hugging Face](https://huggingface.co/datasets/HZDR-FWGEL/MineNetCD256). Sample images and labels are from the validation split of that dataset; see sample attribution and provenance. Dataset content is attributed to its original authors, not claimed as original imagery.

## License

Original project source code is licensed under [Apache License 2.0](LICENSE). Dataset imagery and labels remain subject to their original dataset terms. The trained model is supplied separately for reproducibility; the code license does not grant additional rights to third-party data or model components.
