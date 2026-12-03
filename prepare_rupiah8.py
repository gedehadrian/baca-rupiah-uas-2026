"""Extend the five-class dataset with bounded samples of the three larger notes."""

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from prepare_dataset import (
    NOMINALS, PRIMARY, PRIMARY_CLASSES, PUBLIC, PUBLIC_CLASSES, annotations,
    entries, original_key, original_name, public_session, spread, write_sample,
)

CLASSES = (*NOMINALS, "50000", "75000", "100000")
EXTRA = CLASSES[len(NOMINALS):]


def load_rows(base):
    with (base / "sources.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def dated_split(nominal, entry):
    filename = original_name(entry)
    if nominal == "50000":
        return "test" if "124902" in filename else "train"
    if nominal == "100000":
        return "test"
    second = int(re.search(r"img20261116125(\d{3})", filename)[1])
    if second >= 259:
        return "test"
    return "val" if second == 254 else "train"


def prepared_candidates(input_dir, archive, already):
    audit = {row["zip_entry"]: row for row in json.loads(
        (input_dir / "dataset_audit.json").read_text(encoding="utf-8"))}
    groups = defaultdict(list)
    for entry in entries(archive):
        key = original_key(entry)
        if key in already:
            continue
        boxes = annotations(archive, entry, PRIMARY_CLASSES, CLASSES)
        if not boxes or len({box[0] for box in boxes}) != 1 or boxes[0][0] not in EXTRA:
            continue
        source = audit[entry]["status"]
        if source not in {"raw_match_dated", "public_match"}:
            continue
        nominal = boxes[0][0]
        if source == "public_match":
            primary_family = {"50000": "uang-rupiah-50k", "100000": "uang-rupoah-100k"}
            prefix = primary_family.get(nominal)
            if not prefix or not original_name(entry).startswith(prefix):
                continue
        split = dated_split(nominal, entry) if source == "raw_match_dated" else "train"
        origin = "tim_kandidat" if source == "raw_match_dated" else "public_roboflow"
        groups[split, nominal, origin].append((archive, entry, boxes))
        already.add(key)
    limits = {"train": 160, "val": 20, "test": 15}
    for (split, _, origin), samples in sorted(groups.items()):
        count = min(limits[split], len(samples))
        for archive, entry, boxes in spread(samples, count):
            yield split, origin, archive, entry, boxes


def public_validation(archive, already):
    groups = defaultdict(list)
    for entry in entries(archive):
        session = public_session(entry)
        key = original_key(entry)
        if not session or session[0] not in {"20260202", "20260123"} or key in already:
            continue
        boxes = annotations(archive, entry, PUBLIC_CLASSES, CLASSES)
        if not boxes:
            continue
        expected = "50000" if session[0] == "20260202" else "100000"
        if any(box[0] != expected for box in boxes):
            continue
        groups[expected].append((archive, entry, boxes))
        already.add(key)
    for samples in groups.values():
        for archive, entry, boxes in spread(samples, min(20, len(samples))):
            yield "val", "public_roboflow", archive, entry, boxes


def crop_box(image, box):
    x, y, w, h = box
    return image.crop(((x - w / 2) * image.width, (y - h / 2) * image.height,
                       (x + w / 2) * image.width, (y + h / 2) * image.height))


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def output_sample(output, split, number, image, box):
    name = f"{split}_{number:04d}"
    image.thumbnail((960, 960), Image.Resampling.LANCZOS)
    image.save(output / "images" / split / (name + ".jpg"), quality=91)
    spec = " ".join(f"{value:.7f}" for value in box)
    (output / "labels" / split / (name + ".txt")).write_text(
        f"{CLASSES.index('75000')} {spec}\n", encoding="utf-8")
    return name + ".jpg"


def contextualize(banknote, backgrounds, rng):
    width, height = rng.choice(((640, 480), (480, 640), (640, 640)))
    background = rng.choice(backgrounds)
    canvas = ImageOps.fit(background, (width, height), method=Image.Resampling.LANCZOS)
    canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 2.6)))
    note = banknote.rotate(rng.choice((0, 90, 180, 270)), expand=True)
    note = ImageOps.contain(note, (round(width * rng.uniform(.37, .89)),
                                  round(height * rng.uniform(.37, .89))))
    note = ImageEnhance.Brightness(note).enhance(rng.uniform(.62, 1.3))
    note = ImageEnhance.Color(note).enhance(rng.uniform(.65, 1.25))
    x = rng.randint(0, width - note.width)
    y = rng.randint(0, height - note.height)
    canvas.paste(note, (x, y))
    return canvas, ((x + note.width / 2) / width, (y + note.height / 2) / height,
                    note.width / width, note.height / height)


def build(base, labelled, output, reference):
    if output.exists():
        raise FileExistsError(output)
    fields, original = load_rows(base)
    rows = [[r[field] for field in fields] for r in original]
    used = {original_key(r["archive_entry"]) for r in original}
    next_file = Counter({split: max(int(Path(r["file"]).stem.split("_")[1])
                                   for r in original if r["split"] == split)
                         for split in ("train", "val", "test")})
    for kind in ("images", "labels"):
        shutil.copytree(base / kind, output / kind, ignore=shutil.ignore_patterns("*.cache"))
    with ZipFile(labelled / PRIMARY) as primary, ZipFile(labelled / PUBLIC) as public:
        local = prepared_candidates(base.parent, primary, used)
        candidates = [*local, *public_validation(public, used)]
        for split, source, archive, entry, boxes in candidates:
            next_file[split] += 1
            rows.append(write_sample(archive, entry, boxes, split, output, source,
                                     next_file[split], CLASSES))
    backgrounds = [
        read_image(base / "images" / "train" / row["file"])
        for row in original if row["source"] == "public_negatif"
    ]
    augmentation_sources = []
    for split, name, source, archive, entry, _ in rows[len(original):]:
        if split != "train" or source != "tim_kandidat":
            continue
        label = (output / "labels" / split / Path(name).with_suffix(".txt")).read_text().split()
        if label[0] != str(CLASSES.index("75000")):
            continue
        photo = read_image(output / "images" / split / name)
        augmentation_sources.append((crop_box(photo, list(map(float, label[1:]))), archive, entry, ""))

    references = json.loads((reference / "references.json").read_text(encoding="utf-8"))
    for item in references:
        photo = read_image(reference / item["file"])
        split = item["split"]
        if split == "test":
            next_file[split] += 1
            name = output_sample(output, split, next_file[split], photo, item["bbox"])
            rows.append([split, name, "foto_independen", "", item["file"], item["source"]])
        else:
            crop = crop_box(photo, item["bbox"])
            augmentation_sources.append((crop, "", item["file"], item["source"]))

    rng = random.Random(28)
    for photo, archive, entry, link in augmentation_sources:
        for repetition in range(24 if link else 9):
            canvas, box = contextualize(photo, backgrounds, rng)
            next_file["train"] += 1
            name = output_sample(output, "train", next_file["train"], canvas, box)
            rows.append(["train", name, "augmentasi_75000", archive,
                         f"{entry}#augmentasi-{repetition + 1}", link])

    with (output / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)
    (output / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n" +
        "".join(f"  {i}: idr_{nominal}\n" for i, nominal in enumerate(CLASSES)), encoding="utf-8")
    summary = {}
    for split in ("train", "val", "test"):
        labels = (output / "labels" / split).glob("*.txt")
        counts = Counter(CLASSES[int(line.split()[0])]
                         for label in labels for line in label.read_text().splitlines())
        summary[split] = {"photos": sum(r[0] == split for r in rows), "objects": dict(counts),
                          "augmented": sum(r[0] == split and r[2] == "augmentasi_75000" for r in rows)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/dataset_uas"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset_rupiah8"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/rupiah75_reference"))
    args = parser.parse_args()
    build(args.base.resolve(), args.input.resolve(), args.output.resolve(), args.reference.resolve())
