"""Generate a single-case preprocessing comparison without running RA-Seg."""

import io
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pydicom
import SimpleITK as sitk
import torch
import torchio as tio
from lungmask import mask


def overlay(ax, ct, gt, axis, index):
    ax.imshow(np.take(ct, index, axis=axis), cmap="gray", vmin=0, vmax=1)
    plane = np.take(gt, index, axis=axis)
    if plane.any():
        ax.contour(plane, levels=[0.5], colors=["cyan"], linewidths=0.8)
    ax.axis("off")


def main():
    home = Path.home()
    root = home / "medai_data"
    ct_case = root / "NSCLC_EGFR/nsclc_radiogenomics/R01-003"
    ct_dir, = ct_case.glob("*/CT_*668993209202739148457939869868")
    seg_case = root / "NSCLC_EGFR_SEG/nsclc_radiogenomics/R01-003"
    seg_path, = seg_case.rglob("7d2d3e0d-5739-46ec-a89e-cbf03ce84ebf.dcm")
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(ct_dir))
    reader.SetFileNames(files)
    image = reader.Execute()
    ct = sitk.GetArrayFromImage(image).astype(np.float32)
    indices = {
        pydicom.dcmread(path, stop_before_pixels=True).SOPInstanceUID: index
        for index, path in enumerate(files)
    }
    seg = pydicom.dcmread(seg_path)
    gt = np.zeros(ct.shape, dtype=np.uint8)
    mapped = 0
    for frame, pixels in zip(seg.PerFrameFunctionalGroupsSequence, seg.pixel_array):
        if frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber == 2:
            source = frame.DerivationImageSequence[0].SourceImageSequence[0]
            gt[indices[source.ReferencedSOPInstanceUID]] = pixels[::-1] > 0
            mapped += 1
    if mapped != 125 or gt.sum() != 1869:
        raise ValueError(f"Unexpected source SEG: {mapped} frames, {gt.sum()} voxels")

    torch.set_num_threads(2)
    checkpoint = home / ".cache/torch/hub/checkpoints/unet_r231-d5d2fc3d.pth"
    lung = mask.apply(image, mask.get_model("R231", modelpath=str(checkpoint)), force_cpu=True)
    coords = np.where(lung > 0)
    roi = tuple(slice(int(values.min()), int(values.max())) for values in coords)
    gt_crop = gt[roi]
    ct_crop = ct[roi]
    ct_transform = tio.Compose([
        tio.Resample((1, 1, 1.5), image_interpolation="bspline"),
        tio.Resize((256, 256, 256), image_interpolation="bspline"),
        tio.Clamp(out_min=-200, out_max=250),
        tio.RescaleIntensity(out_min_max=(0, 1)),
    ])
    ct_out = ct_transform(ct_crop[None].copy())
    gt_out = tio.Resize((256, 256, 256), image_interpolation="nearest")(
        gt_crop[None].astype(np.float32)
    )
    bounds = tuple(slice(int(v.min()), int(v.max()) + 1) for v in np.where(gt_out[0] > 0))
    bbox = np.zeros(gt_out.shape, dtype=np.float32)
    bbox[(0, *bounds)] = 1

    baseline = {}
    backup = home / "Downloads/R01-003_results_backup.tar.gz"
    if backup.exists():
        with tarfile.open(backup) as archive:
            for name in ("ct", "seg"):
                with archive.extractfile(f"backup_round2/R01-003_{name}.pt") as entry:
                    baseline[name] = torch.load(io.BytesIO(entry.read()), map_location="cpu", weights_only=True).numpy()

    dest = Path(__file__).resolve().parent / "R01-003_author_array"
    dest.mkdir(exist_ok=False)
    case = dest / "inputs" / "R01-003"
    case.mkdir(parents=True)
    for name, array in (("ct", torch.from_numpy(ct_out)), ("seg", torch.from_numpy(gt_out)), ("bbx", bbox)):
        torch.save(array, case / f"R01-003_{name}.pt")

    studies = [
        ("Native lung crop", np.clip((ct_crop + 200) / 450, 0, 1), gt_crop),
        ("Author array path", ct_out[0], gt_out[0]),
    ]
    if baseline:
        studies.insert(1, ("Round 2 backup", baseline["ct"][0], baseline["seg"][0]))
    figure, axes = plt.subplots(len(studies), 3, figsize=(10, 3.3 * len(studies)))
    for row, (title, scan, label) in enumerate(studies):
        for axis, plane in enumerate(("Axial", "Coronal", "Sagittal")):
            index = int(np.argmax(label.sum(axis=tuple(a for a in range(3) if a != axis))))
            overlay(axes[row, axis], scan, label, axis, index)
            axes[row, axis].set_title(f"{title} | {plane} {index}", fontsize=9)
    figure.tight_layout()
    figure.savefig(dest / "overlay.png", dpi=150)
    plt.close(figure)
    metrics = {
        "torchio_version": tio.__version__,
        "crop_zyx_exclusive": [[s.start, s.stop] for s in roi],
        "native_gt_voxels": int(gt.sum()),
        "cropped_gt_voxels": int(gt_crop.sum()),
        "resized_gt_voxels": int(gt_out.sum()),
        "bbox_voxels": int(bbox.sum()),
    }
    if baseline:
        metrics["gt_voxel_differences_vs_round2"] = int(np.count_nonzero(gt_out != baseline["seg"]))
        metrics["mean_absolute_ct_difference_vs_round2"] = float(np.abs(ct_out - baseline["ct"]).mean())
    (dest / "comparison.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
