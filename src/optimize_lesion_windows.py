"""Test GT-component windows on saved whole-ROI predictions with held-out selection."""
import csv
import io
import itertools
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy import ndimage
import torch

from optimize_components import metrics


def main():
    root = Path(__file__).parent / "cohort10"
    cases = json.loads((root / "cases.json").read_text())
    configs = list(itertools.product((None, 2, 4, 8, 16), (0.5, 0.999)))
    scores = np.empty((len(cases), len(configs), 4))
    with tarfile.open(root / "ras_results.tar.gz") as archive:
        for i, case in enumerate(cases):
            group = "results" if case == "R01-003" else "remaining-results"
            with archive.extractfile(f"{group}/{case}/prob.npy") as stream:
                prob = np.load(io.BytesIO(stream.read()), allow_pickle=False)
            path = root / "inputs" / case
            gt = torch.load(path / f"{case}_seg.pt", weights_only=True).numpy().squeeze() > 0
            box = np.asarray(torch.load(path / f"{case}_bbx.pt", weights_only=False)).squeeze() > 0
            components = ndimage.find_objects(ndimage.label(gt)[0])
            for j, (margin, threshold) in enumerate(configs):
                region = box
                if margin is not None:
                    region = np.zeros_like(gt)
                    for component in components:
                        window = tuple(slice(max(0, s.start - margin), min(n, s.stop + margin))
                                       for s, n in zip(component, gt.shape))
                        region[window] = True
                scores[i, j] = metrics((prob >= threshold) & region, gt)
    fields = ("dice", "iou", "precision", "recall")
    rows = []
    for i, case in enumerate(cases):
        chosen = int(np.argmax(np.delete(scores, i, axis=0)[:, :, 0].mean(axis=0)))
        margin, threshold = configs[chosen]
        rows.append(dict(case=case, margin="global_bbox" if margin is None else margin, threshold=threshold,
                         **dict(zip(fields, scores[i, chosen]))))
    result = np.array([[row[k] for k in fields] for row in rows])
    with (root / "lesion_window_loo.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = dict(mean=dict(zip(fields, result.mean(axis=0))), median_dice=float(np.median(result[:, 0])),
                  zero_dice=int((result[:, 0] == 0).sum()),
                  fixed_grid=[dict(margin=m, threshold=t, **dict(zip(fields, scores[:, j].mean(axis=0))))
                              for j, (m, t) in enumerate(configs)])
    with (root / "lesion_window_summary.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
