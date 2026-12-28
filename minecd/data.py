"""Read MineNetCD256 and hand out (before, after, mask, mine) patches.

The authors split the data by mine: 60 mines train, 10 validate, 30 test. We keep that
split. Neighbouring patches of one mine look alike, so a random patch split would let the
model see a test mine during training and the score would be too good to be true.
"""
from pathlib import Path
import hashlib

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

HF_NAME = "HZDR-FWGEL/MineNetCD256"
SPLITS = ("train", "val", "test")
cv2.setNumThreads(0)   # the DataLoader workers already use every core


def download(data_dir):
    """Get the 1.96 GB of parquet files from the Hugging Face Hub (no account needed)."""
    from huggingface_hub import snapshot_download
    snapshot_download(HF_NAME, repo_type="dataset", local_dir=str(data_dir),
                      allow_patterns=["data/*.parquet"])


def split_files(data_dir, split):
    files = sorted(Path(data_dir).rglob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {split}-*.parquet under {data_dir}. Run download() first.")
    return files


def decode_rgb(buf):
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_mask(buf):
    """The label is a grey PNG: 0 is unchanged and 255 is changed."""
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE) > 127


class MineChange(Dataset):
    """One split, held in memory as compressed bytes and decoded on demand."""

    def __init__(self, data_dir, split, augment=False):
        table = pq.read_table([str(f) for f in split_files(data_dir, split)])
        column = lambda name: table.column(name).combine_chunks().field("bytes")
        self.before, self.after, self.label = map(column, ("imageA", "imageB", "label"))
        self.site = np.array(table.column("domain").to_pylist())
        self.sites = sorted(set(self.site))
        self.site_id = np.searchsorted(self.sites, self.site)
        self.split, self.augment = split, augment

    def __len__(self):
        return len(self.site)

    def raw(self, i):
        i = int(i)
        return (decode_rgb(self.before[i].as_buffer()), decode_rgb(self.after[i].as_buffer()),
                decode_mask(self.label[i].as_buffer()))

    def __getitem__(self, i):
        a, b, m = self.raw(i)
        if self.augment:   # the same flip and turn for both dates and the mask
            a, b, m = flip_and_turn(a, b, m, k=np.random.randint(4), mirror=np.random.rand() < 0.5)
        return (torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(m),
                int(self.site_id[i]), int(i))


def flip_and_turn(a, b, m, k, mirror):
    out = []
    for x in (a, b, m):
        x = np.rot90(x, k, axes=(0, 1))
        out.append((x[:, ::-1] if mirror else x).copy())
    return out


def build_index(ds, hash_images=True):
    """One row per patch: its mine, how much of it changed, and a fingerprint of each image."""
    rows = []
    for i in range(len(ds)):
        frac = float(decode_mask(ds.label[i].as_buffer()).mean())
        row = dict(split=ds.split, site=ds.site[i], row=i, changed=frac)
        if hash_images:
            row["before_md5"] = hashlib.md5(ds.before[i].as_buffer()).hexdigest()
            row["after_md5"] = hashlib.md5(ds.after[i].as_buffer()).hexdigest()
        rows.append(row)
    return pd.DataFrame(rows)


def audit(index, manifest_csv=None):
    """Checks that must pass before any score is believed. Returns facts for the report."""
    sites = {s: set(index[index.split == s].site) for s in SPLITS}
    hashes = {s: set(index[index.split == s].before_md5) | set(index[index.split == s].after_md5)
              for s in SPLITS}
    facts = {}
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        facts[f"mines in both {x} and {y}"] = len(sites[x] & sites[y])
        facts[f"identical images in {x} and {y}"] = len(hashes[x] & hashes[y])
    for s in SPLITS:
        part = index[index.split == s]
        facts[s] = dict(patches=len(part), mines=part.site.nunique(),
                        patches_with_change=int((part.changed > 0).sum()),
                        changed_pixels_percent=round(100 * part.changed.mean(), 2))
    if manifest_csv:
        want = pd.read_csv(manifest_csv).set_index(["split", "site"]).patches
        got = index.groupby(["split", "site"]).size()
        facts["matches the saved mine list"] = bool(want.sort_index().equals(got.sort_index()))
    assert not any(v for k, v in facts.items() if k.startswith("mines in both")), facts
    return facts


class BalancedSampler(Sampler):
    """Each epoch: every changed patch, plus a fresh random draw of unchanged ones.

    About 80% of training patches hold no change at all. Showing them all would cost
    most of the training time on empty masks. Validation and test are never resampled.
    """

    def __init__(self, changed_fraction, blank_per_change, seed, limit=0):
        changed_fraction = np.asarray(changed_fraction)
        self.changed = np.flatnonzero(changed_fraction > 0)
        self.blank = np.flatnonzero(changed_fraction == 0)
        self.n_blank = min(len(self.blank), int(len(self.changed) * blank_per_change))
        self.seed, self.limit, self.epoch = seed, limit, 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        pick = np.concatenate([self.changed, rng.choice(self.blank, self.n_blank, replace=False)])
        rng.shuffle(pick)
        return iter((pick[:self.limit] if self.limit else pick).tolist())

    def __len__(self):
        n = len(self.changed) + self.n_blank
        return min(n, self.limit) if self.limit else n


def evaluation_rows(ds, limit, seed):
    """All rows, or a fixed random sample for the quick check."""
    if not limit or limit >= len(ds):
        return np.arange(len(ds))
    return np.sort(np.random.default_rng(seed).choice(len(ds), limit, replace=False))
