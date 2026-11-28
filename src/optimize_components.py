"""Explore box-guided component filters using held-out case scores."""
import csv
import io
import itertools
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy import ndimage
import torch


def metrics(pred, gt):
    tp = int(np.count_nonzero(pred & gt))
    p, g = int(pred.sum()), int(gt.sum())
    return (2 * tp / (p + g), tp / (p + g - tp), tp / p if p else 0, tp / g)


def main():
    root = Path(__file__).parent / "cohort10"
    cases = json.loads((root / "cases.json").read_text())
    rules = ("all", "largest", "closest", "closest_three", "largest_three")
    configs = list(itertools.product((0.5, 0.999, 0.99999, 0.9999999, 1.0), rules))
    scores = np.empty((len(cases), len(configs), 4))
    with tarfile.open(root / "ras_results.tar.gz") as archive:
        for i, case in enumerate(cases):
            group = "results" if case == "R01-003" else "remaining-results"
            with archive.extractfile(f"{group}/{case}/prob.npy") as stream:
                prob = np.load(io.BytesIO(stream.read()), allow_pickle=False)
            part = root / "inputs" / case
            gt = torch.load(part / f"{case}_seg.pt", weights_only=True).numpy().squeeze() > 0
            box = np.asarray(torch.load(part / f"{case}_bbx.pt", weights_only=False)).squeeze() > 0
            region, = ndimage.find_objects(box.astype(np.uint8))
            prob, gt = prob[region], gt[region]
            center = (np.array(prob.shape) - 1) / 2
            for j, (threshold, rule) in enumerate(configs):
                pred = prob >= threshold
                if rule != "all" and pred.any():
                    labels, count = ndimage.label(pred)
                    ids = np.arange(1, count + 1)
                    if rule.startswith("largest"):
                        order = np.argsort(-np.bincount(labels[pred])[1:], kind="stable")
                    else:
                        centers = np.array(ndimage.center_of_mass(pred, labels, ids))
                        distance = np.linalg.norm((centers - center) / np.maximum(center, 1), axis=1)
                        order = np.argsort(distance, kind="stable")
                    keep = 3 if rule.endswith("three") else 1
                    pred = np.isin(labels, ids[order[:keep]])
                scores[i, j] = metrics(pred, gt)

    fields = ("dice", "iou", "precision", "recall")
    baseline = configs.index((0.999, "all"))
    rows = []
    for i, case in enumerate(cases):
        chosen = int(np.argmax(np.delete(scores, i, axis=0)[:, :, 0].mean(axis=0)))
        threshold, rule = configs[chosen]
        rows.append(dict(case=case, threshold=threshold, rule=rule,
                         **dict(zip(fields, scores[i, chosen]))))
    held_out = np.array([[row[field] for field in fields] for row in rows])
    summary = {
        "previous": dict(zip(fields, scores[:, baseline].mean(axis=0))),
        "component_experiment": dict(zip(fields, held_out.mean(axis=0))),
        "median_dice": float(np.median(held_out[:, 0])),
        "zero_dice": int(np.sum(held_out[:, 0] == 0)),
    }
    with (root / "component_loo.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (root / "component_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
