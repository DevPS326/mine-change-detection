from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from minecd.data import BalancedSampler, MineChange, audit, build_index, flip_and_turn

MANIFEST = Path(__file__).parents[1] / "data" / "site_manifest.csv"


def test_no_mine_is_in_two_splits():
    m = pd.read_csv(MANIFEST)
    assert m.site.is_unique
    assert m.groupby("split").site.count().to_dict() == {"train": 60, "val": 10, "test": 30}
    assert m.groupby("split").patches.sum().to_dict() == {"train": 47743, "val": 4613, "test": 19355}


def test_audit_passes_and_catches_a_shared_mine(fake_data):
    index = pd.concat([build_index(MineChange(fake_data, s)) for s in ("train", "val", "test")])
    facts = audit(index)
    assert facts["identical images in train and test"] == 0
    leaked = index.copy()
    leaked.loc[leaked.site == "Fake_01", "site"] = "Fake_06"
    with pytest.raises(AssertionError):
        audit(leaked)


def test_audit_compares_with_the_saved_mine_list():
    m = pd.read_csv(MANIFEST)
    index = m.loc[m.index.repeat(m.patches), ["split", "site"]].reset_index(drop=True)
    index["changed"] = 0.0
    index["before_md5"] = index["after_md5"] = index.index.astype(str)
    assert audit(index, MANIFEST)["matches the saved mine list"] is True
    assert audit(index.iloc[1:], MANIFEST)["matches the saved mine list"] is False


def test_flip_keeps_images_and_mask_together():
    base = np.arange(16).reshape(4, 4)
    img = np.repeat(base[..., None], 3, 2)
    for k in range(4):
        for mirror in (False, True):
            a, b, m = flip_and_turn(img, img, base > 9, k, mirror)
            assert ((a[..., 0] > 9) == m).all() and (a == b).all()


def test_sampler_keeps_every_changed_patch():
    changed = np.r_[np.full(20, 0.3), np.zeros(100)]
    s = BalancedSampler(changed, 1.0, seed=1)
    one, two = list(s), list(s)
    assert len(one) == len(s) == 40 and set(range(20)) <= set(one) and set(range(20)) <= set(two)
    assert set(one) != set(two)   # the unchanged ones differ from epoch to epoch
