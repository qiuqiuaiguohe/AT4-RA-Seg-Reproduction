"""Run the frozen RA-Seg model on a prepared case or cohort and save metrics."""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from models.ra_seg import RA_Seg


def load(path, trusted_numpy=False):
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = not trusted_numpy
    return torch.load(path, **options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    cases = args.case or sorted(path.name for path in args.inputs.iterdir() if path.is_dir())
    model = RA_Seg(spatial_dims=3, in_channels=1, out_channels=1,
                   channels=[64, 128, 256, 512, 512], strides=[2, 2, 2, 2])
    model.load_state_dict(load(args.weights))
    model = model.cuda().eval()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with torch.inference_mode():
        for case in cases:
            source = args.inputs / case
            ct = load(source / f"{case}_ct.pt")
            gt = load(source / f"{case}_seg.pt").numpy().squeeze() > 0
            box = torch.as_tensor(load(source / f"{case}_bbx.pt", trusted_numpy=True))
            probability = model(ct[None].cuda(), box[None].float().cuda())[0].cpu().numpy().squeeze()
            pred = probability >= 0.5
            tp, p, g = int((pred & gt).sum()), int(pred.sum()), int(gt.sum())
            result = {"case": case, "tp": tp, "pred_voxels": p, "gt_voxels": g,
                      "dice": 2 * tp / (p + g), "iou": tp / (p + g - tp),
                      "precision": tp / p if p else 0.0, "recall": tp / g}
            case_dir = args.output / case
            case_dir.mkdir(exist_ok=False)
            np.save(case_dir / "prob.npy", probability)
            np.save(case_dir / "seg.npy", pred)
            (case_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
            results.append(result)
            print(json.dumps(result), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
