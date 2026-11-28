"""Prepare and score a three-case, box-guided local ROI control."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CASES = ("R01-006", "R01-015", "R01-029")


def resize(volume, shape, mode):
    options = {"align_corners": False} if mode == "trilinear" else {}
    return F.interpolate(volume[None, None].float(), shape, mode=mode, **options)[0, 0]


def load_case(root, case):
    folder = root / case
    ct = torch.load(folder / f"{case}_ct.pt", weights_only=True)[0]
    gt = torch.load(folder / f"{case}_seg.pt", weights_only=True)[0]
    box = torch.as_tensor(torch.load(folder / f"{case}_bbx.pt", weights_only=False))[0]
    return ct, gt, box


def prepare(root, dest, cases):
    dest.mkdir(exist_ok=False, parents=True)
    windows = {}
    for case in cases:
        ct, gt, box = load_case(root, case)
        points = torch.where(box)
        bounds = []
        for values in points:
            low, high = int(values.min()), int(values.max()) + 1
            # Keep local context and cap the zoom at 2x along every axis.
            width = min(256, max(128, high - low + 48))
            start = max(0, min(256 - width, (low + high - width) // 2))
            bounds.append((start, start + width))
        windows[case] = bounds
        crop = tuple(slice(a, b) for a, b in bounds)
        shape = (256,) * 3
        folder = dest / "inputs" / case
        folder.mkdir(parents=True)
        for name, volume, mode in (("ct", ct, "trilinear"),
                                   ("seg", gt, "nearest-exact"),
                                   ("bbx", box, "nearest-exact")):
            output = resize(volume[crop], shape, mode)[None]
            if not output.any():
                raise ValueError(f"{case} empty {name}")
            torch.save(output.numpy() if name == "bbx" else output,
                       folder / f"{case}_{name}.pt")
        print(case, bounds, flush=True)
    (dest / "windows.json").write_text(json.dumps(windows, indent=2) + "\n")


def score(root, dest, results, cases):
    windows = json.loads((dest / "windows.json").read_text())
    rows = []
    for case in cases:
        bounds = windows[case]
        _, gt, _ = load_case(root, case)
        gt = gt.numpy() > 0
        q = torch.from_numpy(np.load(results / case / "prob.npy", allow_pickle=False))
        if q.shape != gt.shape or not torch.isfinite(q).all():
            raise ValueError(f"Invalid probability grid for {case}")
        crop = tuple(slice(a, b) for a, b in bounds)
        pred = np.zeros(gt.shape, dtype=bool)
        pred[crop] = resize(q, tuple(b - a for a, b in bounds), "trilinear").numpy() >= 0.5
        n, g, tp = int(pred.sum()), int(gt.sum()), int((pred & gt).sum())
        rows.append(dict(case=case, pred_voxels=n, gt_voxels=g, tp=tp,
                         dice=2 * tp / (n + g), iou=tp / (n + g - tp),
                         precision=tp / n if n else 0., recall=tp / g))
    with (dest / ("mapped_metrics_" + results.name + ".json")).open("x") as stream:
        json.dump(rows, stream, indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, help="Score CUDA outputs on the original grid")
    parser.add_argument("--all", action="store_true", help="Use the full ten-case cohort")
    parser.add_argument("--case", action="append", help="Override the default case list")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cohort = Path(__file__).resolve().parent / "cohort10"
    dest = cohort / ("local_roi_cohort10" if args.all else "local_roi_control")
    cases = args.case or (json.loads((cohort / "cases.json").read_text()) if args.all else CASES)
    if args.results:
        score(cohort / "inputs", dest, args.results, cases)
    else:
        prepare(cohort / "inputs", dest, cases)
