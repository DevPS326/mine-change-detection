"""Run the exported model on a CPU, on images of any size, without PyTorch."""
from pathlib import Path
import json

import numpy as np

from .preprocess import to_input

TILE, OVERLAP = 256, 64
GREEN = 0.05   # excess-green level above which a pixel counts as plants


def export(model, threshold, path, metres_per_pixel, extra=None):
    """Write the ONNX file, and a small JSON beside it with the threshold and pixel size."""
    import torch
    model = model.cpu().eval()
    x = torch.randn(2, 3, TILE, TILE)
    names = dict(input_names=["before", "after"], output_names=["logits"])
    try:
        torch.onnx.export(model, (x, x), str(path), opset_version=17, dynamo=False, **names,
                          dynamic_axes={k: {0: "batch"} for k in ("before", "after", "logits")})
    except Exception:   # newer PyTorch versions drop the older exporter
        batch = {0: torch.export.Dim("batch", min=1, max=256)}
        torch.onnx.export(model, (x, x), str(path), dynamo=True, external_data=False, **names,
                          dynamic_shapes=(batch, batch))
    card = dict(threshold=threshold, metres_per_pixel=metres_per_pixel, **(extra or {}))
    Path(path).with_suffix(".json").write_text(json.dumps(card, indent=2))


def greenness(rgb):
    x = rgb.astype(np.float32)
    return (2 * x[..., 1] - x[..., 0] - x[..., 2]) / (x.sum(-1) + 1e-3)


class Detector:
    def __init__(self, onnx_path, threads=0):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        self.card = json.loads(Path(onnx_path).with_suffix(".json").read_text())

    def tiles(self, before, after):
        """Change score for a batch of 256x256 tiles, uint8 [N,256,256,3]."""
        logits = self.session.run(None, {"before": to_input(before), "after": to_input(after)})[0]
        return 1 / (1 + np.exp(-np.clip(logits[:, 0], -30, 30)))

    def score(self, before, after, batch=8):
        """Score a pair of any size. Tiles overlap and are averaged with more weight in the
        middle, because the network sees less context at the edge of a tile."""
        assert before.shape == after.shape, "the two images must have the same size"
        h, w = before.shape[:2]
        step = TILE - OVERLAP
        if (h, w) == (TILE, TILE):
            return self.tiles(before[None], after[None])[0]
        grow = lambda n: max(TILE, int(np.ceil(max(n - TILE, 0) / step)) * step + TILE)
        pad = ((0, grow(h) - h), (0, grow(w) - w), (0, 0))
        a, b = np.pad(before, pad, mode="symmetric"), np.pad(after, pad, mode="symmetric")
        ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).clip(max=OVERLAP) / OVERLAP
        weight = np.outer(ramp, ramp).astype(np.float32)
        total, norm = np.zeros(a.shape[:2], np.float32), np.zeros(a.shape[:2], np.float32)
        spots = [(y, x) for y in range(0, a.shape[0] - TILE + 1, step)
                 for x in range(0, a.shape[1] - TILE + 1, step)]
        cut = lambda img, part: np.stack([img[y:y + TILE, x:x + TILE] for y, x in part])
        for i in range(0, len(spots), batch):
            part = spots[i:i + batch]
            for (y, x), s in zip(part, self.tiles(cut(a, part), cut(b, part))):
                total[y:y + TILE, x:x + TILE] += s * weight
                norm[y:y + TILE, x:x + TILE] += weight
        return (total / norm)[:h, :w]

    def report(self, before, after, metres_per_pixel=None):
        """The change mask and its area. The plant split is a hint from colour, not a tested result."""
        size = metres_per_pixel or self.card["metres_per_pixel"]
        mask = self.score(before, after) >= self.card["threshold"]
        green_a, green_b = greenness(before) > GREEN, greenness(after) > GREEN
        hectares = lambda m: round(float(m.sum()) * size ** 2 / 10_000, 3)
        return mask, dict(changed_ha=hectares(mask), changed_percent=round(100 * float(mask.mean()), 2),
                          plants_lost_ha=hectares(mask & green_a & ~green_b),
                          plants_gained_ha=hectares(mask & ~green_a & green_b),
                          image_ha=hectares(np.ones_like(mask)), threshold=self.card["threshold"])


def parity(model, detector, ds, rows, device="cpu"):
    """Largest score difference between PyTorch and ONNX on real patches."""
    import torch
    from .train import predictor
    pairs = [ds.raw(i)[:2] for i in rows]
    a, b = np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
    ours = predictor(model.to(device), device)(torch.from_numpy(a).to(device),
                                               torch.from_numpy(b).to(device)).cpu().numpy()
    return float(np.abs(ours - detector.tiles(a, b)).max())
