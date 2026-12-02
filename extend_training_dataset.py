"""Tambahkan foto publik ke train dengan mempertahankan validasi dan test."""

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from prepare_dataset import (
    NOMINALS, PRIMARY, PUBLIC, PUBLIC_CLASSES, annotations, entries, image_hash,
    original_key, original_name, public_session, write_sample,
)


def capture_group(entry):
    session = public_session(entry)
    if session:
        return ("date", session[0])
    name = original_name(entry)
    date = re.match(r"(?:whatsapp-image-|img-)(20\d{2}-?\d{2}-?\d{2})", name)
    if date:
        return ("date", date[1].replace("-", ""))
    return ("series", re.sub(r"[-_]?\d+[-_]*$", "", name))


def select_samples(labelled, rows, deficits):
    held_groups = {
        capture_group(row["archive_entry"])
        for row in rows
        if row["split"] in {"val", "test"} and row["source"] == "public_roboflow"
    }
    seen = {original_key(row["archive_entry"]) for row in rows}
    duplicate_images = 0
    additions = []
    with ZipFile(labelled / PRIMARY) as primary, ZipFile(labelled / PUBLIC) as public:
        seen.update(original_key(entry) for entry in entries(primary))
        archives = {PRIMARY: primary, PUBLIC: public}
        hashes = [
            image_hash(archives[row["archive"]], row["archive_entry"])
            for row in rows
        ]
        candidates = [entry for entry in entries(public) if entry.startswith("train/")]
        random.Random(42).shuffle(candidates)
        for entry in candidates:
            if not any(count > 0 for count in deficits.values()):
                break
            key = original_key(entry)
            if key in seen or capture_group(entry) in held_groups:
                continue
            boxes = annotations(public, entry, PUBLIC_CLASSES)
            if not boxes or not any(deficits[box[0]] > 0 for box in boxes):
                continue
            seen.add(key)
            candidate_hash = image_hash(public, entry)
            if any((candidate_hash ^ other).bit_count() <= 8 for other in hashes):
                duplicate_images += 1
                continue
            hashes.append(candidate_hash)
            additions.append((entry, boxes))
            deficits.subtract(Counter(box[0] for box in boxes))
    return additions, duplicate_images


def build(base, labelled, output, minimum):
    if output.exists():
        raise FileExistsError(output)
    with (base / "sources.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    original_counts = Counter()
    for split in summary["split"].values():
        original_counts.update(split["objects"])
    deficits = Counter({nominal: max(0, minimum - original_counts[nominal]) for nominal in NOMINALS})
    additions, duplicates = select_samples(labelled, rows, deficits)
    if not additions:
        raise ValueError("Tidak ada foto tambahan yang lolos penyaringan.")

    for directory in ("images", "labels"):
        shutil.copytree(base / directory, output / directory, ignore=shutil.ignore_patterns("*.cache"))
    output_path = json.dumps(output.as_posix())
    data = (base / "data.yaml").read_text(encoding="utf-8")
    (output / "data.yaml").write_text(
        re.sub(r"^path: .*", f"path: {output_path}", data, count=1, flags=re.MULTILINE),
        encoding="utf-8",
    )
    with (output / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows([row[field] for field in fields] for row in rows)
        with ZipFile(labelled / PUBLIC) as public:
            first_number = summary["split"]["train"]["images"] + 1
            for number, (entry, boxes) in enumerate(additions, first_number):
                writer.writerow(write_sample(public, entry, boxes, "train", output, "public_roboflow", number))

    added_counts = Counter(box[0] for _, boxes in additions for box in boxes)
    train = summary["split"]["train"]
    train["images"] += len(additions)
    train["sources"]["public_roboflow"] = train["sources"].get("public_roboflow", 0) + len(additions)
    train["objects"] = dict(Counter(train["objects"]) + added_counts)
    summary["supplement"] = {
        "archive": PUBLIC,
        "images": len(additions),
        "object_counts": dict(added_counts),
        "total_objects": dict(original_counts + added_counts),
        "target_objects_per_class": minimum,
        "remaining": {nominal: count for nominal, count in deficits.items() if count > 0},
        "skipped_near_duplicates": duplicates,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["supplement"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/dataset_mixed_test"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset_uang_rupiah"))
    parser.add_argument("--minimum", type=int, default=300)
    args = parser.parse_args()
    build(args.base.resolve(), args.input.resolve(), args.output.resolve(), args.minimum)
