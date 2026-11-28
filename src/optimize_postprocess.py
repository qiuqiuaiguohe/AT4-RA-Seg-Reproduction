"""Evaluate fixed and leave-one-case-out postprocessing on saved probabilities."""
import csv
import io
import itertools
import json
from pathlib import Path
import tarfile

import numpy as np
import torch


def main():
    root = Path(__file__).parent / "cohort10"
    cases = json.loads((root / "cases.json").read_text())
    configs = list(itertools.product((False, True), (0.5, 0.7, 0.9, 0.95, 0.99, 0.999)))
    scores = np.zeros((len(cases), len(configs)))
    with tarfile.open(root / "ras_results.tar.gz") as archive:
        for i, case in enumerate(cases):
            group = "results" if case == "R01-003" else "remaining-results"
            with archive.extractfile(f"{group}/{case}/prob.npy") as stream:
                probability = np.load(io.BytesIO(stream.read()), allow_pickle=False)
            path = root / "inputs" / case
            gt = torch.load(path / f"{case}_seg.pt", weights_only=True).numpy().squeeze() > 0
            box = np.asarray(torch.load(path / f"{case}_bbx.pt", weights_only=False)).squeeze() > 0
            for j, (clip, threshold) in enumerate(configs):
                pred = probability >= threshold
                if clip:
                    pred &= box
                scores[i, j] = 2 * (pred & gt).sum() / (pred.sum() + gt.sum())

    result = []
    clip_default = configs.index((True, 0.5))
    for i, case in enumerate(cases):
        train = np.delete(scores, i, axis=0)
        chosen = int(np.argmax(train.mean(axis=0)))
        clip, threshold = configs[chosen]
        result.append(dict(case=case, baseline_dice=scores[i, 0],
                           fixed_bbox_dice=scores[i, clip_default], loo_dice=scores[i, chosen],
                           loo_threshold=threshold, loo_bbox_clip=clip))
    with (root / "postprocess_loo.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    summary = {
        "fixed_grid": [dict(bbox_clip=clip, threshold=t, mean_dice=float(scores[:, j].mean()))
                       for j, (clip, t) in enumerate(configs)],
        "loo_mean_dice": float(np.mean([r["loo_dice"] for r in result])),
    }
    (root / "postprocess_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for row in result:
        print(row)


if __name__ == "__main__":
    main()
