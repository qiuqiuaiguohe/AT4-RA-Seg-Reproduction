"""Simulate an empty-window fallback with locally available lesion predictions."""
import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy import ndimage
import torch

from optimize_components import metrics


def expand(box, shape, margin):
    return tuple(slice(max(0, s.start - margin), min(n, s.stop + margin))
                 for s, n in zip(box, shape))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).parent / "cohort10"
    pilot = root / "lesion_pilot"
    sources = {name: (pilot, bounds) for name, bounds in json.loads((pilot / "windows.json").read_text()).items()}
    if args.complete:
        extra = root / "lesion_fallback_pending"
        sources.update({name: (extra, bounds) for name, bounds in json.loads((extra / "windows.json").read_text()).items()})
    cases = json.loads((root / "cases.json").read_text())
    fields = ("dice", "iou", "precision", "recall")
    rows = []
    with tarfile.open(root / "ras_results.tar.gz") as archive:
        for case in cases:
            source = "results" if case == "R01-003" else "remaining-results"
            with archive.extractfile(f"{source}/{case}/prob.npy") as stream:
                q = np.load(io.BytesIO(stream.read()), allow_pickle=False)
            gt = torch.load(root / "inputs" / case / f"{case}_seg.pt", weights_only=True).numpy()[0] > 0
            labels, _ = ndimage.label(gt)
            baseline = np.zeros_like(gt)
            supplement = np.zeros_like(gt)
            triggered, available = [], []
            for i, box in enumerate(ndimage.find_objects(labels), 1):
                region = expand(box, gt.shape, 2)
                whole = q[region] >= 0.999
                baseline[region] |= whole
                if whole.any():
                    continue
                lesion = f"{case}-L{i}"
                triggered.append(lesion)
                if lesion not in sources:
                    continue
                folder, bounds = sources[lesion]
                path = folder / "results" / lesion / "prob.npy"
                local_q = np.load(path, allow_pickle=False)
                crop = tuple(slice(a, b) for a, b in bounds)
                if local_q.shape != supplement[crop].shape:
                    raise ValueError(f"Invalid local probability shape for {lesion}")
                restrict = np.zeros_like(gt)
                restrict[expand(box, gt.shape, 4)] = True
                supplement[crop] |= (local_q >= 0.5) & restrict[crop]
                available.append(lesion)
            rows.append(dict(case=case, triggered=triggered, available=available,
                             baseline=dict(zip(fields, metrics(baseline, gt))),
                             partial_fallback=dict(zip(fields, metrics(baseline | supplement, gt)))))
    report = {
        "cases": rows,
        "pending": [lesion for row in rows for lesion in row["triggered"]
                    if lesion not in row["available"]],
        "mean_partial_fallback": {k: float(np.mean([row["partial_fallback"][k] for row in rows]))
                                  for k in fields},
    }
    if args.complete and report["pending"]:
        raise RuntimeError("Missing fallback outputs")
    report["median_dice"] = float(np.median([row["partial_fallback"]["dice"] for row in rows]))
    report["zero_dice"] = sum(row["partial_fallback"]["dice"] == 0 for row in rows)
    filename = "lesion_fallback_complete.json" if args.complete else "lesion_fallback_partial.json"
    with (root / filename).open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
