import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

from minecd.metrics import ScoreHistogram, bootstrap_f1, by_site, f1, summary


def test_histogram_agrees_with_sklearn():
    rng = np.random.default_rng(0)
    score = torch.from_numpy(rng.random((4, 32, 32)).astype(np.float32))
    mask = torch.from_numpy(rng.random((4, 32, 32)) < 0.3)
    h = ScoreHistogram(bins=200)
    h.update(score[:2], mask[:2]); h.update(score[2:], mask[2:])
    t, got = h.f1_by_threshold()
    for k in (0, 50, 137):
        said = (score * 200).long() >= k
        assert np.isclose(got[k], f1_score(mask.flatten(), said.flatten()))
    best_t, best = h.best_threshold()
    assert best == np.nanmax(got) and best_t in t


def test_summary_agrees_with_sklearn():
    y, p = np.array([1, 1, 1, 0, 0, 0, 0, 1]), np.array([1, 0, 1, 1, 0, 0, 0, 1])
    s = summary(((y == 1) & (p == 1)).sum(), ((y == 0) & (p == 1)).sum(),
                ((y == 1) & (p == 0)).sum(), ((y == 0) & (p == 0)).sum())
    assert np.isclose(s["f1"], f1_score(y, p))
    assert np.isclose(s["precision"], precision_score(y, p)) and np.isclose(s["recall"], recall_score(y, p))
    assert np.isclose(s["f1"], 2 * s["iou"] / (1 + s["iou"]))


def table(per_site):
    return pd.DataFrame([dict(site=s, row=i, tp=tp, fp=fp, fn=fn, tn=1000)
                         for i, (s, tp, fp, fn) in enumerate(per_site)])


def test_area_is_in_hectares():
    out = by_site(table([("A", 5000, 1944, 1944)]), metres_per_pixel=1.2)
    assert np.isclose(out.true_ha["A"], 6944 * 1.44 / 10_000) and np.isclose(out.area_error_percent["A"], 0)


def test_bootstrap_range_holds_the_score_and_shows_spread_between_mines():
    same = table([(f"M{i}", 80, 20, 20) for i in range(20)])
    mixed = table([(f"M{i}", *((150, 5, 5) if i % 2 else (10, 35, 35))) for i in range(20)])
    span, samples = bootstrap_f1({"same": same, "mixed": mixed}, 500, seed=0)
    pooled = f1(*mixed[["tp", "fp", "fn"]].sum())
    assert span["mixed"][0] < pooled < span["mixed"][1]
    assert np.ptp(span["same"]) < 1e-9 < np.ptp(span["mixed"])
    assert len(samples["mixed"]) == 500
