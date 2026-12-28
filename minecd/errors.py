"""Where and why the model fails: slices of the test score, and pictures of the worst cases."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .baselines import greenness
from .metrics import summary


def describe_patches(ds, rows):
    """Facts about each patch that might explain an error."""
    out = []
    for i in rows:
        a, b, m = ds.raw(i)
        a, b = a / 255.0, b / 255.0
        out.append(dict(row=int(i), changed=m.mean(),
                        colour_shift=np.abs(a.mean((0, 1)) - b.mean((0, 1))).mean(),
                        green_before=(greenness(a) > 0.05).mean()))
    return pd.DataFrame(out)


def slices(table, facts):
    """Pooled score inside groups of patches. A weak group shows what to fix next."""
    t = table.merge(facts, on="row")
    groups = {
        "size of change": pd.cut(t.changed, [0, .05, .25, .6, 1.0],
                                 labels=["under 5%", "5 to 25%", "25 to 60%", "over 60%"]),
        "colour shift between dates": pd.qcut(t.colour_shift.rank(method="first"), 3,
                                              labels=["small", "medium", "large"]),
        "green cover before": pd.cut(t.green_before, [-1, .1, .5, 1],
                                     labels=["bare", "mixed", "green"]),
    }
    rows = []
    for name, g in groups.items():
        for label, part in t.groupby(g, observed=True):
            s = summary(*part[["tp", "fp", "fn", "tn"]].sum())
            rows.append(dict(slice=name, group=label, patches=len(part),
                             **{k: round(s[k], 4) for k in ("f1", "precision", "recall")}))
    return pd.DataFrame(rows)


def picture_rows(table, n=6):
    """The patches with the most wrong pixels, no more than two from any one mine."""
    worst = lambda col: (table[table[col] > 0].sort_values(col, ascending=False)
                         .groupby("site").head(2).head(n).row.tolist())
    return {"missed change": worst("fn"), "false alarm": worst("fp")}


def draw(ds, rows, predict, threshold, title, path, device="cpu"):
    """Before, after, truth and prediction side by side. Red is missed, yellow is a false alarm."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(10, 2.6 * len(rows)), squeeze=False)
    for line, i in zip(axes, rows):
        a, b, m = ds.raw(i)
        score = predict(torch.from_numpy(a)[None].to(device), torch.from_numpy(b)[None].to(device))
        said = score[0].cpu().numpy() >= threshold
        show = (b * 0.45).astype(np.uint8)
        show[said & m] = (60, 200, 90)
        show[~said & m] = (230, 60, 60)
        show[said & ~m] = (240, 210, 60)
        for ax, img, name in zip(line, (a, b, m, show), ("before", "after", "truth", "prediction")):
            ax.imshow(img, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(name, fontsize=9)
        line[0].set_ylabel(ds.site[i], fontsize=8)
    fig.suptitle(f"{title}: green is right, red is missed, yellow is a false alarm", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return Path(path)
