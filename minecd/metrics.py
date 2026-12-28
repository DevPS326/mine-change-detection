"""Scores for the change class, pooled over all mines and mine by mine.

F1 = 2TP / (2TP + FP + FN). Plain accuracy is not used to judge a model, because most
pixels never change: a model that always answers "no change" would look excellent.
"""
import numpy as np
import pandas as pd
import torch


def f1(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, dtype=float) for v in (tp, fp, fn))
    total = 2 * tp + fp + fn
    return np.divide(2 * tp, total, out=np.full(total.shape, np.nan), where=total > 0)


def summary(tp, fp, fn, tn):
    tp, fp, fn, tn = (float(v) for v in (tp, fp, fn, tn))
    div = lambda a, b: a / b if b else float("nan")
    return dict(f1=div(2 * tp, 2 * tp + fp + fn), iou=div(tp, tp + fp + fn),
                precision=div(tp, tp + fp), recall=div(tp, tp + fn),
                accuracy=div(tp + tn, tp + fp + fn + tn))


class ScoreHistogram:
    """Counts of predicted scores for changed and unchanged pixels.

    With these counts, the F1 at any threshold comes from one pass over the images.
    """

    def __init__(self, bins=200):
        self.bins = bins
        self.pos = np.zeros(bins, np.int64)
        self.neg = np.zeros(bins, np.int64)

    def update(self, score, mask):
        b = (score * self.bins).long().clamp(0, self.bins - 1)
        code = (b + self.bins * mask.long()).flatten()
        n = torch.bincount(code, minlength=2 * self.bins).cpu().numpy()
        self.neg += n[:self.bins]
        self.pos += n[self.bins:]

    def f1_by_threshold(self):
        """Threshold k/bins means: call a pixel changed when its score is k/bins or more."""
        tp = self.pos[::-1].cumsum()[::-1]
        fp = self.neg[::-1].cumsum()[::-1]
        return np.arange(self.bins) / self.bins, f1(tp, fp, self.pos.sum() - tp)

    def best_threshold(self):
        t, score = self.f1_by_threshold()
        k = int(np.nanargmax(score))
        return float(t[k]), float(score[k])


@torch.no_grad()
def run_model(predict, loader, threshold=None, device="cpu"):
    """Apply predict(before, after) -> score [N,H,W] to a loader.

    Without a threshold it returns a ScoreHistogram (used on validation mines). With one it
    returns a table with the pixel counts of every patch (used on test mines).
    """
    hist, rows = ScoreHistogram(), []
    for before, after, mask, site, row in loader:
        mask = mask.to(device)
        score = predict(before.to(device), after.to(device))
        if threshold is None:
            hist.update(score, mask)
            continue
        # same binning as ScoreHistogram, so the threshold means the same thing here
        said = (score * hist.bins).long().clamp(0, hist.bins - 1) >= round(threshold * hist.bins)
        cells = torch.stack([said & mask, said & ~mask, ~said & mask, ~said & ~mask], 1)
        counts = cells.flatten(2).sum(2).cpu().numpy()
        rows += [(int(s), int(r), *c) for s, r, c in zip(site, row, counts)]
    if threshold is None:
        return hist
    table = pd.DataFrame(rows, columns=["site_id", "row", "tp", "fp", "fn", "tn"])
    table["site"] = [loader.dataset_sites[i] for i in table.site_id]
    return table.drop(columns="site_id")


def by_site(table, metres_per_pixel):
    """One line per mine: F1 and the changed area in hectares, true and predicted."""
    t = table.groupby("site")[["tp", "fp", "fn", "tn"]].sum()
    out = pd.DataFrame({k: [summary(*r)[k] for r in t.to_numpy()]
                        for k in ("f1", "iou", "precision", "recall")}, index=t.index)
    hectares = metres_per_pixel ** 2 / 10_000
    out["true_ha"] = (t.tp + t.fn) * hectares
    out["predicted_ha"] = (t.tp + t.fp) * hectares
    out["area_error_percent"] = 100 * (out.predicted_ha - out.true_ha) / out.true_ha
    out["patches"] = table.groupby("site").size()
    return out.sort_values("f1")


def bootstrap_f1(tables, rounds, seed):
    """95% range of the pooled F1 if we had drawn a different set of test mines.

    Whole mines are redrawn, not pixels: pixels of one mine are not independent, and
    treating millions of them as separate evidence would give a falsely narrow range.
    All models see the same draws, so their difference can be compared fairly.
    """
    sites = sorted(set.intersection(*[set(t.site) for t in tables.values()]))
    counts = {name: t.groupby("site")[["tp", "fp", "fn"]].sum().loc[sites].to_numpy()
              for name, t in tables.items()}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sites), (rounds, len(sites)))
    samples = {name: f1(*c[draws].sum(1).T) for name, c in counts.items()}
    span = {n: tuple(np.nanpercentile(s, [2.5, 97.5]).round(4).tolist()) for n, s in samples.items()}
    return span, samples


def report(table, metres_per_pixel):
    """The headline numbers of one model on the test mines."""
    total = table[["tp", "fp", "fn", "tn"]].sum()
    sites = by_site(table, metres_per_pixel)
    blank = table[(table.tp + table.fn) == 0]
    per_patch = float(table[["tp", "fp", "fn", "tn"]].iloc[0].sum())
    out = {k: round(v, 4) for k, v in summary(*total).items()}
    out.update(
        test_mines=len(sites), test_patches=len(table),
        median_mine_f1=round(float(sites.f1.median()), 4),
        worst_mine=str(sites.index[0]), worst_mine_f1=round(float(sites.f1.iloc[0]), 4),
        median_abs_area_error_percent=round(float(sites.area_error_percent.abs().median()), 1),
        # an unchanged patch counts as a false alarm when over 1% of it is flagged
        false_alarm_patches_percent=round(100 * float((blank.fp > 0.01 * per_patch).mean()), 2))
    return out
