"""Siapkan split UAS dan set demo yang terpisah dari set training."""

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from extend_training_dataset import capture_group
from prepare_dataset import (
    PRIMARY, PUBLIC, NOMINALS, PUBLIC_CLASSES, annotations, entries, image_hash,
    original_key, spread, write_sample,
)

DEMO_GROUP = ("date", "20250512")
FIELDS = ("split", "file", "source", "archive", "archive_entry", "public_source")


def select(public, primary, existing, needed, validation_groups):
    seen = {original_key(entry) for entry in entries(primary)}
    seen.update(original_key(row["archive_entry"]) for row in existing)
    archives = {PRIMARY: primary, PUBLIC: public}
    fingerprints = [image_hash(archives[row["archive"]], row["archive_entry"]) for row in existing]
    demo = {nominal: [] for nominal in ("1000", "2000")}
    additions = []
    candidates = entries(public)
    random.Random(7).shuffle(candidates)
    for entry in candidates:
        group = capture_group(entry)
        if group in validation_groups:
            continue
        key = original_key(entry)
        if key in seen:
            continue
        boxes = annotations(public, entry, PUBLIC_CLASSES)
        if not boxes:
            continue
        nominal = boxes[0][0]
        is_demo = group == DEMO_GROUP
        if is_demo:
            if len(boxes) != 1 or nominal not in demo or len(demo[nominal]) >= 45:
                continue
        elif not entry.startswith("train/") or not any(needed[b[0]] > 0 for b in boxes):
            continue
        seen.add(key)
        fingerprint = image_hash(public, entry)
        if any((fingerprint ^ old).bit_count() <= 8 for old in fingerprints):
            continue
        fingerprints.append(fingerprint)
        if is_demo:
            demo[nominal].append((public, entry, boxes))
        else:
            additions.append((entry, boxes))
            needed.subtract(Counter(box[0] for box in boxes))
        if all(len(rows) >= 45 for rows in demo.values()) and all(n <= 0 for n in needed.values()):
            break
    if any(len(rows) < 15 for rows in demo.values()):
        raise ValueError("Set demo tidak memiliki 15 foto unik per nominal demo.")
    demo_samples = [row for rows in demo.values() for row in spread(rows, 15)]
    return additions, demo_samples


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def build(base, labelled, output, demo_dir):
    if output.exists() or demo_dir.exists():
        raise FileExistsError("Pilih folder baru untuk dataset UAS dan demo.")
    with (base / "sources.csv").open(encoding="utf-8", newline="") as handle:
        existing = list(csv.DictReader(handle))
    selected = [row for row in existing if row["split"] != "test" or row["source"] == "tim_kandidat"]
    if sum(row["split"] == "test" for row in selected) != 150:
        raise ValueError("Set test proyek harus berisi 150 foto kandidat tim.")

    counts = {split: {"images": 0, "objects": Counter(), "sources": Counter()}
              for split in ("train", "val", "test")}
    for row in selected:
        split = row["split"]
        label_name = Path(row["file"]).with_suffix(".txt")
        labels = (base / "labels" / split / label_name).read_text(encoding="utf-8")
        counts[split]["objects"].update(NOMINALS[int(line.split()[0])] for line in labels.splitlines())
        counts[split]["sources"][row["source"]] += 1
        counts[split]["images"] += 1

    totals = sum((split["objects"] for split in counts.values()), Counter())
    needed = {nominal: max(0, 300 - totals[nominal]) for nominal in NOMINALS}
    needed = Counter(needed)
    validation_groups = {capture_group(row["archive_entry"]) for row in selected if row["split"] == "val"}
    with ZipFile(labelled / PRIMARY) as primary, ZipFile(labelled / PUBLIC) as public:
        additions, demo_samples = select(public, primary, existing, needed, validation_groups)
        still_needed = {n: k for n, k in needed.items() if k > 0}
        if still_needed:
            raise ValueError(f"Objek tambahan kelas target kurang: {still_needed}")
        for kind in ("images", "labels"):
            for split in counts:
                (output / kind / split).mkdir(parents=True)
            (demo_dir / kind / "demo").mkdir(parents=True)
        for row in selected:
            split, filename = row["split"], row["file"]
            label_name = Path(filename).with_suffix(".txt")
            shutil.copyfile(base / "images" / split / filename, output / "images" / split / filename)
            shutil.copyfile(base / "labels" / split / label_name, output / "labels" / split / label_name)
        add_rows = [
            write_sample(public, entry, boxes, "train", output, "public_roboflow", i)
            for i, (entry, boxes) in enumerate(additions, counts["train"]["images"] + 1)
        ]
        demo_rows = [
            write_sample(public, entry, boxes, "demo", demo_dir, "public_roboflow", i)
            for i, (_, entry, boxes) in enumerate(demo_samples, 1)
        ]
    write_manifest(output / "sources.csv", ([row[field] for field in FIELDS] for row in selected))
    with (output / "sources.csv").open("a", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(add_rows)
    write_manifest(demo_dir / "sources.csv", demo_rows)
    counts["train"]["images"] += len(additions)
    counts["train"]["sources"]["public_roboflow"] += len(additions)
    counts["train"]["objects"].update(b[0] for _, boxes in additions for b in boxes)
    summary = {
        "split": counts, "added_images": len(additions), "demo_images": len(demo_rows),
        "demo_source_date": DEMO_GROUP[1],
        "public_images_removed_from_formal_test": 50,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    names = "\n".join(f"  {index}: idr_{nominal}" for index, nominal in enumerate(NOMINALS))
    (output / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names}\n", encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/dataset_uang_rupiah"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset_uas"))
    parser.add_argument("--demo", type=Path, default=Path("artifacts/demo_uas"))
    args = parser.parse_args()
    build(args.base.resolve(), args.input.resolve(), args.output.resolve(), args.demo.resolve())
