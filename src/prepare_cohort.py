"""Select and prepare nine additional cases for the R01-003 comparison cohort."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pydicom
import SimpleITK as sitk
import torch
import torchio as tio
from lungmask import mask


def frame_value(seg, frame, sequence, field):
    group = getattr(frame, sequence, None)
    if group is None:
        group = getattr(seg.SharedFunctionalGroupsSequence[0], sequence)
    return np.asarray(getattr(group[0], field), dtype=float)


def match_seg(seg, series):
    nodules = {s.SegmentNumber for s in seg.SegmentSequence
               if s.SegmentLabel.strip().casefold() == "nodule"}
    if not nodules or seg.SegmentationType != "BINARY":
        raise ValueError("No binary Nodule segment")
    mappings = []
    for index, frame in enumerate(seg.PerFrameFunctionalGroupsSequence):
        if frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber not in nodules:
            continue
        uid = frame.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
        ct = series[uid]
        if (seg.Rows, seg.Columns) != (ct.Rows, ct.Columns):
            raise ValueError("Different frame dimensions")
        direction = frame_value(seg, frame, "PlaneOrientationSequence", "ImageOrientationPatient")
        origin = frame_value(seg, frame, "PlanePositionSequence", "ImagePositionPatient")
        spacing = frame_value(seg, frame, "PixelMeasuresSequence", "PixelSpacing")
        if not np.allclose(spacing, ct.PixelSpacing, atol=1e-4, rtol=0):
            raise ValueError("Different pixel spacing")
        expected = np.asarray(ct.ImageOrientationPatient, dtype=float)
        flip = np.allclose(direction, expected * [1, 1, 1, -1, -1, -1], atol=1e-5)
        if flip:
            origin = origin + direction[3:] * spacing[0] * (seg.Rows - 1)
            direction[3:] *= -1
        if not np.allclose(direction, expected, atol=1e-5, rtol=0) or not np.allclose(
            origin, ct.ImagePositionPatient, atol=0.01, rtol=0
        ):
            raise ValueError("SEG frame geometry needs a different mapping")
        mappings.append((index, uid, bool(flip)))
    if not mappings or len({series[uid].SeriesInstanceUID for _, uid, _ in mappings}) != 1:
        raise ValueError("Nodule frames must reference one local CT series")
    return mappings


def candidates():
    base = Path.home() / "medai_data"
    ct_root = base / "NSCLC_EGFR/nsclc_radiogenomics"
    for case in sorted((base / "NSCLC_EGFR_SEG/nsclc_radiogenomics").glob("R*")):
        if case.name == "R01-003":
            continue
        ct_files = {}
        for path in (ct_root / case.name).rglob("*.dcm"):
            ct = pydicom.dcmread(path, stop_before_pixels=True)
            if ct.Modality == "CT":
                ct_files[ct.SOPInstanceUID] = (ct, path)
        series = {uid: ct for uid, (ct, _) in ct_files.items()}
        matches = []
        for path in sorted(case.rglob("*.dcm")):
            try:
                seg = pydicom.dcmread(path)
                mappings = match_seg(seg, series)
                if any(seg.pixel_array[index].any() for index, _, _ in mappings):
                    matches.append((path, seg, mappings))
            except (ValueError, KeyError, AttributeError, IndexError) as error:
                print(f"{case.name} {path.name}: {error}", flush=True)
        if len(matches) == 1:
            path, seg, mappings = matches[0]
            yield case.name, path, seg, mappings, ct_files
        elif matches:
            print(f"{case.name}: multiple eligible SEG objects", flush=True)


def prepare(seg, mappings, ct_files, model):
    _, first_uid, _ = mappings[0]
    header, path = ct_files[first_uid]
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(path.parent), str(header.SeriesInstanceUID))
    reader.SetFileNames(files)
    image = reader.Execute()
    ct = sitk.GetArrayFromImage(image).astype(np.float32)
    indices = {pydicom.dcmread(path, stop_before_pixels=True).SOPInstanceUID: i
               for i, path in enumerate(files)}
    gt = np.zeros(ct.shape, dtype=np.uint8)
    for index, uid, flip in mappings:
        pixels = seg.pixel_array[index]
        gt[indices[uid]] |= (pixels[::-1] if flip else pixels) > 0
    lung = mask.apply(image, model, force_cpu=True, tqdm_disable=True)
    coords = np.where(lung > 0)
    roi = tuple(slice(int(v.min()), int(v.max())) for v in coords)
    native = int(gt.sum())
    if not native or int(gt[roi].sum()) != native:
        raise ValueError("Lung ROI does not retain all annotated voxels")
    normalize = tio.Compose([
        tio.Resample((1, 1, 1.5), image_interpolation="bspline"),
        tio.Resize((256,) * 3, image_interpolation="bspline"),
        tio.Clamp(out_min=-200, out_max=250),
        tio.RescaleIntensity(out_min_max=(0, 1)),
    ])
    ct_out = normalize(ct[roi][None].copy())
    gt_out = tio.Resize((256,) * 3, image_interpolation="nearest")(gt[roi][None].astype(np.float32))
    if not gt_out.any():
        raise ValueError("Resized SEG is empty")
    box = np.zeros_like(gt_out)
    slices = tuple(slice(int(v.min()), int(v.max()) + 1) for v in np.where(gt_out[0]))
    box[(0, *slices)] = 1
    return (ct_out, gt_out, box), {
        "native_gt": native, "cropped_gt": native, "resized_gt": int(gt_out.sum()),
        "bbox_voxels": int(box.sum()), "crop_zyx_exclusive": [[s.start, s.stop] for s in roi],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    dest = Path(__file__).resolve().parent / "cohort10"
    if not args.scan:
        dest.mkdir(exist_ok=False)
        (dest / ".gitignore").write_text("inputs/\n")
        source = dest.parent / "R01-003_author_array/inputs/R01-003"
        shutil.copytree(source, dest / "inputs/R01-003")
        checkpoint = Path.home() / ".cache/torch/hub/checkpoints/unet_r231-d5d2fc3d.pth"
        model = mask.get_model("R231", modelpath=str(checkpoint))
    selected = []
    for name, path, seg, mappings, ct_files in candidates():
        record = {"case": name, "seg_file": path.name, "mapped_frames": len(mappings),
                  "flipped_frames": sum(flip for _, _, flip in mappings)}
        print(record, flush=True)
        if not args.scan:
            try:
                arrays, metrics = prepare(seg, mappings, ct_files, model)
            except ValueError as error:
                print(f"{name}: {error}", flush=True)
                continue
            record.update(metrics)
            case = dest / "inputs" / name
            case.mkdir()
            for key, array in zip(("ct", "seg", "bbx"), arrays):
                torch.save(array if key == "bbx" else torch.from_numpy(array),
                           case / f"{name}_{key}.pt")
            (dest / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(record, flush=True)
        selected.append(name)
        if len(selected) == 9:
            break
    if len(selected) != 9:
        raise RuntimeError(f"Only {len(selected)} additional cases qualified")
    if not args.scan:
        (dest / "cases.json").write_text(json.dumps(["R01-003", *selected], indent=2) + "\n")


if __name__ == "__main__":
    main()
