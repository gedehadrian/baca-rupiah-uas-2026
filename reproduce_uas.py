"""Latih ulang seluruh varian UAS dari bundel dataset yang sama."""

import argparse
import csv
import json
from pathlib import Path

from train_models import fit_detector


def reproduce(data, output):
    root = data.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (root / "sources.csv").open(encoding="utf-8", newline="") as handle:
        training_rows = [row for row in csv.DictReader(handle) if row["split"] == "train"]
    training_rows.sort(key=lambda row: row["file"])
    names = (root / "data.yaml").read_text(encoding="utf-8").split("names:\n", 1)[1]
    limits = (
        ("m1", 816, False, 640, 0),
        ("round1_backgrounds", 816, True, 640, 0),
        ("round2_size", 816, False, 512, 0),
        ("round3_rotation", 816, False, 640, 12),
        ("public_supplement", 1203, True, 512, 0),
        ("uas_public", len(training_rows), True, 512, 0),
    )
    for name, limit, negatives, size, rotation in limits:
        listing = output / f"{name}.txt"
        filenames = [(root / "images" / "train" / row["file"]).as_posix()
                     for row in training_rows[:limit] if negatives or row["source"] != "public_negatif"]
        listing.write_text("\n".join(filenames) + "\n", encoding="utf-8")
        spec = output / f"{name}.yaml"
        spec.write_text(
            f"path: {json.dumps(root.as_posix())}\n"
            f"train: {json.dumps(listing.as_posix())}\nval: images/val\ntest: images/test\nnames:\n{names}",
            encoding="utf-8",
        )
        for seed in (42, 91):
            fit_detector(spec, output / "runs", f"{name}_seed{seed}", size, rotation, seed, 6, 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reproduksi_uas"))
    args = parser.parse_args()
    reproduce(args.dataset, args.output)
