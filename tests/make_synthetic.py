"""Made-up mines in the same file format as MineNetCD256, only to test that the code runs.

Scores on these images say nothing about real mines and must never be reported.
"""
from pathlib import Path
import io
import sys

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

LAYOUT = {"train": {"Fake_01": 60, "Fake_02": 40, "Fake_03": 40}, "val": {"Fake_04": 30, "Fake_05": 20},
          "test": {"Fake_06": 40, "Fake_07": 30, "Fake_08": 30}}


def texture(rng, colour, size=256):
    small = rng.normal(0, 1, (size // 8, size // 8)).astype(np.float32)
    noise = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC) * 12
    return np.array(colour, np.float32) + noise[..., None] + rng.normal(0, 4, (size, size, 3))


def patch(rng):
    land = texture(rng, rng.choice([(70, 105, 60), (120, 110, 85)]))
    before, mask = land.copy(), np.zeros((256, 256), np.uint8)
    if rng.random() < 0.5:   # half the patches hold a new pit
        centre = rng.integers(20, 236, 2)
        angle = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        r = rng.uniform(25, 90) * rng.uniform(0.7, 1.2, 12)
        points = np.stack([centre[0] + r * np.cos(angle), centre[1] + r * np.sin(angle)], 1)
        cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    pit = texture(rng, (175, 160, 140))
    after = np.where(mask[..., None] > 0, pit, land + rng.normal(0, 5, (256, 256, 3)))
    after = after * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)   # another day, another light
    to_u8 = lambda x: np.clip(x, 0, 255).astype(np.uint8)
    return to_u8(before), to_u8(after), mask


def encode(img, kind):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, kind)
    return buf.getvalue()


def make(folder, seed=0):
    folder = Path(folder) / "data"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for split, mines in LAYOUT.items():
        rows = {k: [] for k in ("imageA", "imageB", "label", "domain")}
        for mine, n in mines.items():
            for i in range(n):
                a, b, m = patch(rng)
                rows["imageA"].append(dict(bytes=encode(a, "JPEG"), path=f"{i}.jpg"))
                rows["imageB"].append(dict(bytes=encode(b, "JPEG"), path=f"{i}.jpg"))
                rows["label"].append(dict(bytes=encode(m, "PNG"), path=f"{i}.png"))
                rows["domain"].append(mine)
        pq.write_table(pa.table(rows), folder / f"{split}-00000-of-00001-fake.parquet")


if __name__ == "__main__":
    make(sys.argv[1])
