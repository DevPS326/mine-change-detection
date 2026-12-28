"""Copy the measured numbers of a real run into the README and print the resume line.

    python scripts/write_results.py runs/first

It refuses a run that was not scored on the full, checked set of 30 test mines, so a made-up or
partial number can't slip into the README.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).parents[1]
START, END = "<!-- results start -->", "<!-- results end -->"
MAIN = "siamese u-net"


def table(r):
    lines = ["| Model | F1 | 95% range over mines | IoU | Median mine F1 | Median area error | Unchanged patches flagged |",
             "|---|---|---|---|---|---|---|"]
    for name, m in r["models"].items():
        lines.append(f"| {name} | {m['f1']:.3f} | {m['f1_95_range'][0]:.3f} to {m['f1_95_range'][1]:.3f} | {m['iou']:.3f} | "
                     f"{m['median_mine_f1']:.3f} | {m['median_abs_area_error_percent']:.0f}% | {m['false_alarm_patches_percent']:.1f}% |")
    return "\n".join(lines)


def resume_line(r, serving):
    net = r["models"][MAIN]
    simple = {n: m for n, m in r["models"].items() if n != MAIN}
    best = max(simple, key=lambda n: simple[n]["f1"])
    return (f"Trained a Siamese U-Net (PyTorch) to detect land change at mines from satellite image pairs: F1 {net['f1']:.2f} on "
            f"{net['test_mines']} unseen mines ({net['test_patches']:,} patches, 95% range {net['f1_95_range'][0]:.2f} to "
            f"{net['f1_95_range'][1]:.2f}) vs. {simple[best]['f1']:.2f} for the best simple baseline ({best}); served with ONNX and "
            f"FastAPI at {serving['cpu_ms_per_patch_median']:.0f} ms per 256x256 patch on CPU.")


def main(run):
    run = Path(run)
    r = json.loads((run / "results.json").read_text())
    if not r["official_test_set"]:
        sys.exit("Not a full run on the 30 checked test mines, so nothing was written.")
    text = (ROOT / "README.md").read_text()
    head, rest = text.split(START); _, tail = rest.split(END)
    facts = [table(r), f"\nTest set: {r['models'][MAIN]['test_mines']} mines, {r['models'][MAIN]['test_patches']:,} patches. "
             f"Worst mine: {r['models'][MAIN]['worst_mine']} at F1 {r['models'][MAIN]['worst_mine_f1']:.3f}."]
    for site, m in r["indian_test_mines"].items():
        facts.append(f"{site}: F1 {m['f1']:.3f}, {m['predicted_ha']:.0f} ha predicted against {m['true_ha']:.0f} ha labelled.")
    (ROOT / "README.md").write_text(head + START + "\n" + "\n".join(facts) + "\n" + END + tail)
    print(resume_line(r, json.loads((run / "serving_check.json").read_text())))


if __name__ == "__main__":
    main(sys.argv[1])
