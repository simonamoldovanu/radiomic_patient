"""BUSBRA 2D ROI radiomics, aggregated by Case. Python 3.10/3.11 recommended."""
import argparse
import logging
from pathlib import Path
from zipfile import ZipFile
from contextlib import contextmanager
import numpy as np
import pandas as pd
from PIL import Image
import SimpleITK as sitk
from radiomics import featureextractor

FAMILIES = {"shape2D": "GF", "firstorder": "FOF", "glrlm": "GLRLM",
            "glszm": "GLSZM", "ngtdm": "NGTDM", "gldm": "GLDM"}

@contextmanager
def dataset(path):
    if path.is_file():
        with ZipFile(path) as archive:
            matches = [n for n in archive.namelist()
                       if n.rsplit("/", 1)[-1] == "bus_data.csv"]
            if len(matches) != 1:
                raise ValueError("Expected exactly one bus_data.csv")
            prefix = matches[0][:-len("bus_data.csv")]
            yield lambda name: archive.open(prefix + name)
    else:
        root = path if (path / "bus_data.csv").exists() else path / "BUSBRA"
        yield lambda name: (root / name).open("rb")

def load_png(open_file, name, mask=False):
    with open_file(name) as stream, Image.open(stream) as im:
        if mask:
            a = np.asarray(im.convert("L")) > 0
            return a.astype(np.uint8)
        return np.asarray(im.convert("L"), dtype=np.float32)

def make_extractor(bin_width):
    ext = featureextractor.RadiomicsFeatureExtractor(
        binWidth=bin_width, force2D=True, force2Ddimension=0,
        normalize=False, distances=[1], gldm_a=0,
        minimumROIDimensions=2, label=1, additionalInfo=False)
    ext.disableAllFeatures()
    ext.disableAllImageTypes()
    ext.enableImageTypeByName("Original")
    for family in FAMILIES:
        ext.enableFeatureClassByName(family)
    return ext

def extract_one(open_file, image_id, ext):
    image = load_png(open_file, f"Images/{image_id}.png")
    mask_id = image_id.replace("bus_", "mask_", 1)
    mask = load_png(open_file, f"Masks/{mask_id}.png", mask=True)
    if image.shape != mask.shape or image.ndim != 2:
        raise ValueError("Image/mask dimensions do not match")
    if not mask.any() or mask.all():
        raise ValueError("Mask is empty or covers entire image")
    # Native 2D SimpleITK images; no artificial 3D stacking of views.
    im = sitk.GetImageFromArray(image)
    roi = sitk.GetImageFromArray(mask)
    im.SetSpacing((1.0, 1.0))  # pixel units, not calibrated millimetres
    roi.CopyInformation(im)
    raw = ext.execute(im, roi)
    features = {}
    for key, value in raw.items():
        parts = key.split("_", 2)
        if len(parts) == 3 and parts[0] == "original" and parts[1] in FAMILIES:
            number = float(np.asarray(value).item())
            if not np.isfinite(number):
                raise ValueError(f"Non-finite feature: {key}")
            features[f"{FAMILIES[parts[1]]}_{parts[2]}"] = number
    if not all(any(k.startswith(f + "_") for k in features) for f in FAMILIES.values()):
        raise ValueError("At least one requested feature family is missing")
    return features

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("dataset", nargs="?", type=Path, default=script_dir,
                        help="BUSBRA.zip or extracted folder (default: script folder)")
    parser.add_argument("--output", type=Path,
                        default=script_dir / "patient_radiomics.csv")
    parser.add_argument("--bin-width", type=float, default=16)
    parser.add_argument("--aggregation", choices=["mean", "mean-std"], default="mean")
    parser.add_argument("--skip-failed-cases", action="store_true",
                        help="Exclude entire cases if any view fails; default: abort")
    args = parser.parse_args()
    if not np.isfinite(args.bin_width) or args.bin_width <= 0:
        parser.error("--bin-width must be positive and finite")
    if args.dataset.is_dir():
        root = args.dataset if (args.dataset / "bus_data.csv").is_file() else args.dataset / "BUSBRA"
        for name in ("bus_data.csv", "Images", "Masks"):
            if not (root / name).exists():
                parser.error(f"Missing dataset component: {root / name}")
    elif not args.dataset.is_file():
        parser.error(f"Dataset not found: {args.dataset}")
    print(f"Dataset: {args.dataset}", flush=True)
    print(f"Output: {args.output}", flush=True)
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    ext = make_extractor(args.bin_width)
    rows, failures = [], []
    expected = None
    with dataset(args.dataset) as open_file:
        with open_file("bus_data.csv") as stream:
            meta = pd.read_csv(stream, dtype={"ID": str, "Case": str})
        required = ["ID", "Case", "Pathology"]
        if not set(required).issubset(meta.columns):
            raise ValueError("Missing required metadata columns")
        if meta[required].isna().any().any() or meta.ID.duplicated().any():
            raise ValueError("Missing metadata or duplicate image IDs")
        if (meta.groupby("Case").Pathology.nunique() != 1).any():
            raise ValueError("Conflicting pathology labels within a case")
        if not set(meta.Pathology).issubset({"benign", "malignant"}):
            raise ValueError("Unexpected pathology labels")
        for i, record in enumerate(meta[required].itertuples(index=False), 1):
            try:
                features = extract_one(open_file, record.ID, ext)
                if expected is None:
                    expected = set(features)
                if set(features) != expected:
                    raise ValueError("Feature schema differs across images")
                rows.append({"Case": record.Case, "ID": record.ID, **features})
            except Exception as exc:
                failures.append({"Case": record.Case, "ID": record.ID, "Error": str(exc)})
            if i % 50 == 0 or i == len(meta):
                print(f"Processed {i}/{len(meta)} images", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    error_path = args.output.with_name(args.output.stem + "_errors.csv")
    pd.DataFrame(failures, columns=["Case", "ID", "Error"]).to_csv(error_path, index=False)
    if failures and not args.skip_failed_cases:
        raise RuntimeError(f"{len(failures)} failed images; see {error_path}. No new patient CSV written.")
    if not rows:
        raise RuntimeError("No successful images")
    views = pd.DataFrame(rows)
    bad_cases = {r["Case"] for r in failures}
    views = views.loc[~views.Case.isin(bad_cases)]
    if views.empty:
        raise RuntimeError("No complete cases")
    columns = sorted(expected)
    grouped = views.groupby("Case", sort=False)
    patient = grouped[columns].mean()
    if args.aggregation == "mean-std":
        patient = patient.add_suffix("_mean").join(
            grouped[columns].std(ddof=0).add_suffix("_std"))
    patient.insert(0, "n_images", grouped.size())
    labels = meta.groupby("Case").Pathology.first()
    patient.insert(0, "Pathology", labels.reindex(patient.index))
    patient.insert(1, "Label", patient.Pathology.map({"benign": 0, "malignant": 1}))
    assert patient.index.is_unique
    assert len(patient) == meta.Case.nunique() - len(bad_cases)
    patient.to_csv(args.output, index_label="Case")
    print(f"Saved {len(patient)} cases, {len(columns)} base features to {args.output}")
    print(patient.Pathology.value_counts().to_string())

if __name__ == "__main__":
    main()
