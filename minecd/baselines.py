"""Simple methods the network has to beat, scored in exactly the same way.

1. always: call every pixel changed. The F1 anyone gets for free.
2. difference: subtract the two images and threshold.
3. pixel trees: boosted trees on hand-made colour and texture features of one pixel.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier


POOL = ThreadPoolExecutor(4)   # these methods run on the CPU, one patch per thread


def each_patch(fn, before, after):
    return np.stack(list(POOL.map(fn, before.cpu().numpy(), after.cpu().numpy())))


def always(before, after):
    return torch.ones(before.shape[:3], device=before.device)


def match_colours(a, b):
    """Shift and scale b so that its colours have the same mean and spread as a.

    Two dates differ in sun, season and sensor. Without this step a hazy day looks like
    change everywhere.
    """
    axes = (0, 1)
    scale = (a.std(axes) + 1e-3) / (b.std(axes) + 1e-3)
    return (b - b.mean(axes)) * scale + a.mean(axes)


class Difference:
    """Mean colour difference after colour matching, smoothed, squeezed to 0..1."""

    def __init__(self, blur=9):
        self.blur = blur

    def one(self, a, b):
        a, b = a.astype(np.float32) / 255, b.astype(np.float32) / 255
        d = np.abs(a - match_colours(a, b)).mean(2)
        return np.clip(cv2.blur(d, (self.blur, self.blur)) * 2.5, 0, 1)

    def __call__(self, before, after):
        return torch.from_numpy(each_patch(self.one, before, after)).to(before.device)


def greenness(rgb):
    """Excess green, a vegetation hint that needs only red, green and blue."""
    r, g, b = np.moveaxis(rgb, -1, 0)
    return (2 * g - r - b) / (r + g + b + 1e-3)


def local_std(x, k=9):
    return np.sqrt(np.maximum(cv2.blur(x * x, (k, k)) - cv2.blur(x, (k, k)) ** 2, 0))


FEATURES = ["r1", "g1", "b1", "r2", "g2", "b2", "dr", "dg", "db", "green1", "green2", "dgreen",
            "texture1", "texture2", "dtexture", "diff_blur9", "diff_blur31"]


def pixel_features(a, b):
    a, b = a.astype(np.float32) / 255, b.astype(np.float32) / 255
    b = match_colours(a, b)
    d = np.abs(a - b)
    ga, gb = greenness(a), greenness(b)
    ta, tb = local_std(a.mean(2)), local_std(b.mean(2))
    m = d.mean(2)
    extra = [ga, gb, gb - ga, ta, tb, tb - ta, cv2.blur(m, (9, 9)), cv2.blur(m, (31, 31))]
    return np.concatenate([a, b, d, np.stack(extra, 2)], 2)


class PixelTrees:
    """Looks at one pixel at a time. It scores every 4th pixel to keep the run short."""
    stride = 4

    def fit(self, ds, changed_fraction, patches, seed, pixels_per_patch=128):
        rng = np.random.default_rng(seed)
        changed = np.flatnonzero(changed_fraction > 0)
        blank = np.flatnonzero(changed_fraction == 0)
        half = patches // 2
        rows = np.concatenate([rng.choice(changed, min(half, len(changed)), replace=False),
                               rng.choice(blank, min(half, len(blank)), replace=False)])
        X, y = [], []
        for i in rows:
            a, b, m = ds.raw(i)
            pick = rng.integers(0, m.size, pixels_per_patch)
            X.append(pixel_features(a, b).reshape(-1, len(FEATURES))[pick])
            y.append(m.reshape(-1)[pick])
        self.trees = HistGradientBoostingClassifier(max_iter=150, random_state=seed)
        self.trees.fit(np.concatenate(X), np.concatenate(y))
        return self

    def __call__(self, before, after):
        s = self.stride
        F = each_patch(lambda a, b: pixel_features(a, b)[s // 2::s, s // 2::s], before, after)
        p = self.trees.predict_proba(F.reshape(-1, len(FEATURES)))[:, 1]
        p = torch.from_numpy(p.reshape(F.shape[:3]).astype(np.float32))
        return p.repeat_interleave(s, 1).repeat_interleave(s, 2).to(before.device)
