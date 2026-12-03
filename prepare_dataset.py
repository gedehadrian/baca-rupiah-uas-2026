"""Buat dataset deteksi dari ekspor Roboflow dengan pembagian yang tercatat."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageEnhance, ImageOps

PRIMARY = "Indonesian Rupiah Banknotes.v1i.yolov8.zip"
PUBLIC = "Uang rupiah.v4i.yolov8.zip"
NOMINALS = ("1000", "2000", "5000", "10000", "20000")
PRIMARY_CLASSES = ("1000", "10000", "100000", "2000", "20000", "5000", "50000", "75000")
PUBLIC_CLASSES = ("100 koin", "1000", "1000 koin", "10000", "100000", "200 koin",
                  "2000", "20000", "500 koin", "5000", "50000")
HOLDOUTS = {
    "1000": r"^17952",  # Date is checked below. Epoch names carry the capture time.
    "2000": r"^17951",
    "5000": r"^img_20261120_18",
    "10000": r"^17961",
    "20000": r"^(img|mvimg)_20261202_21",
}
HOLDOUT_DATES = dict(zip(NOMINALS, ("20261121", "20261120", "20261120", "20261201", "20261202")))
PUBLIC_SOURCE = "https://universe.roboflow.com/project-lca4e/uang-rupiah-oyrxk-qkrud/dataset/4"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def original_name(entry):
    name = PurePosixPath(entry).stem.casefold().split(".rf.")[0]
    return re.sub(r"([_.-](jpe?g|png|webp))+$", "", name)


def original_key(entry):
    return re.sub(r"[^a-z0-9]", "", original_name(entry))


def entries(archive):
    return sorted(name for name in archive.namelist()
                  if "/images/" in name and name.lower().endswith(IMAGE_EXTENSIONS))


def annotations(archive, entry, classes, target_classes=NOMINALS):
    label = entry.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    result = []
    for line in archive.read(label).decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        index, *coordinates = line.split()
        nominal = classes[int(index)]
        if nominal not in target_classes:
            return None
        numbers = list(map(float, coordinates))
        if len(numbers) == 4:
            x, y, width, height = numbers
            x1, x2 = x - width / 2, x + width / 2
            y1, y2 = y - height / 2, y + height / 2
        elif len(numbers) >= 6 and len(numbers) % 2 == 0:
            x_positions, y_positions = numbers[::2], numbers[1::2]
            x1, x2 = min(x_positions), max(x_positions)
            y1, y2 = min(y_positions), max(y_positions)
        else:
            raise ValueError(f"Expected a box or a polygon in {label}")
        x1, y1, x2, y2 = max(0., x1), max(0., y1), min(1., x2), min(1., y2)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"Invalid bounding box in {label}: {line}")
        result.append((nominal, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return result


def public_session(entry):
    name = original_name(entry)
    match = re.match(r"(?:img_|pxl_)?(20\d{6})[_-]?(\d{2})", name)
    return (match.group(1), match.group(2)) if match else None


def validation_block(entry):
    name = original_name(entry)
    whatsapp = re.search(r"whatsapp-image-(\d{4}-\d\d-\d\d)-at-(\d\d-\d\d)-(\d\d)", name)
    if whatsapp:
        date, minute, second = whatsapp.groups()
        return (date, minute, int(second) // 8)
    index = re.search(r"-(\d+)-?$", name)
    return (name[:index.start()], int(index.group(1)) // 18) if index else (name,)


def image_hash(archive, entry):
    with archive.open(entry) as handle, Image.open(handle) as original:
        thumbnail = ImageOps.exif_transpose(original).convert("L").resize(
            (17, 16), Image.Resampling.LANCZOS)
    pixels = ImageEnhance.Contrast(thumbnail).enhance(1.5).tobytes()
    result = 0
    for y in range(16):
        for x in range(16):
            i = y * 17 + x
            result = (result << 1) | int(pixels[i] > pixels[i + 1])
    return result


def spread(items, count):
    items = sorted(items, key=lambda row: original_name(row[1]))
    return [items[i * len(items) // count] for i in range(count)]


def write_sample(archive, entry, boxes, split, output, source, number, target_classes=NOMINALS):
    filename = f"{split}_{number:04d}"
    with archive.open(entry) as handle, Image.open(handle) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((960, 960), Image.Resampling.LANCZOS)
        image.save(output / "images" / split / (filename + ".jpg"), quality=92)
    label = output / "labels" / split / (filename + ".txt")
    label.write_text("".join(
        f"{target_classes.index(nominal)} {x:.8f} {y:.8f} {width:.8f} {height:.8f}\n"
        for nominal, x, y, width, height in boxes
    ), encoding="utf-8")
    return [split, filename + ".jpg", source, Path(archive.filename).name, entry,
            PUBLIC_SOURCE if source == "public_roboflow" else ""]


def build(args):
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    by_entry = {r["zip_entry"]: r for r in audit}
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    selected = defaultdict(list)
    held = defaultdict(list)
    audit_counts = Counter(r["status"] for r in audit)
    used = set()
    test_hashes = []
    with ZipFile(args.input / PRIMARY) as main, ZipFile(args.input / PUBLIC) as public:
        for entry in entries(main):
            row = by_entry[entry]
            key = original_key(entry)
            if key in used or row["status"] == "raw_match_undated":
                continue
            boxes = annotations(main, entry, PRIMARY_CLASSES)
            if boxes is None:
                continue
            status = row["status"]
            if status == "raw_match_dated":
                if not boxes:
                    continue
                denom = boxes[0][0]
                if row["date"] == HOLDOUT_DATES[denom] and re.search(HOLDOUTS[denom], row["original"]):
                    held[denom].append((main, entry, boxes, "tim_kandidat"))
                else:
                    selected["train"].append((main, entry, boxes, "tim_kandidat"))
            elif status == "public_match" and boxes:
                selected["train"].append((main, entry, boxes, "public_roboflow"))
            elif status == "public_neg" and not boxes:
                selected["train"].append((main, entry, boxes, "public_negatif"))
            else:
                continue
            used.add(key)

        for nominal in NOMINALS:
            candidates = sorted(held[nominal], key=lambda row: original_name(row[1]))
            if len(candidates) < 30:
                raise ValueError(f"Only {len(candidates)} holdout candidates for Rp{nominal}")
            selected["test"].extend(spread(candidates, 30))

        # Dev and train use the upper archive. Public sequences in that archive
        # use filename blocks because they lack a capture-session manifest.
        validation_blocks = set()
        by_block = defaultdict(list)
        for item in selected["train"]:
            _, entry, boxes, source = item
            if source == "public_roboflow":
                by_block[validation_block(entry)].append(item)
        for nominal in NOMINALS:
            candidates = [
                (block, [item for item in rows if item[2][0][0] == nominal])
                for block, rows in by_block.items()
            ]
            block, samples = max(candidates, key=lambda pair: len(pair[1]))
            if len(samples) < 4:
                raise ValueError(f"Insufficient upper-archive validation data for Rp{nominal}")
            validation_blocks.add(block)
        training = []
        for item in selected["train"]:
            _, entry, _, source = item
            split = "val" if source == "public_roboflow" and validation_block(entry) in validation_blocks else "train"
            (selected["val"] if split == "val" else training).append(item)
        selected["train"] = training

        # Hash chosen upper-archive samples so lower-archive crops and
        # recompressions can be excluded in addition to identical names.
        upper_hashes = [image_hash(archive, entry)
                        for split in ("train", "val", "test")
                        for archive, entry, _, _ in selected[split]]
        buckets = defaultdict(list)
        known_main_keys = {original_key(n) for n in entries(main)}
        for entry in entries(public):
            group = public_session(entry)
            key = original_key(entry)
            if not group or key in known_main_keys or key in used:
                continue
            boxes = annotations(public, entry, PUBLIC_CLASSES)
            if not boxes or len({b[0] for b in boxes}) != 1:
                continue
            buckets[boxes[0][0]].append((public, entry, boxes, "public_roboflow"))
            used.add(key)

        for nominal in NOMINALS:
            samples = []
            candidates = buckets[nominal]
            for item in spread(candidates, min(len(candidates), 100)):
                candidate_hash = image_hash(public, item[1])
                if any((candidate_hash ^ other).bit_count() <= 4
                       for other in upper_hashes + test_hashes):
                    continue
                test_hashes.append(candidate_hash)
                samples.append(item)
                if len(samples) == 10:
                    break
            if len(samples) != 10:
                raise ValueError(f"Only {len(samples)} new public test images for Rp{nominal}")
            selected["test"].extend(samples)
        for split in selected:
            (output / "images" / split).mkdir(parents=True, exist_ok=True)
            (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        counts = {}
        with (output / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("split", "file", "source", "archive", "archive_entry", "public_source"))
            for split, items in selected.items():
                counts[split] = {
                    "images": len(items),
                    "objects": dict(Counter(b[0] for _, _, boxes, _ in items for b in boxes)),
                    "sources": dict(Counter(source for _, _, _, source in items)),
                }
                for number, (archive, entry, boxes, source) in enumerate(items, 1):
                    writer.writerow(write_sample(archive, entry, boxes, split, output, source, number))

    names = "\n".join(f"  {index}: idr_{nominal}" for index, nominal in enumerate(NOMINALS))
    spec = f"path: {json.dumps(output.as_posix())}\ntrain: images/train\nval: images/val\n"
    (output / "data.yaml").write_text(spec + f"test: images/test\nnames:\n{names}\n", encoding="utf-8")
    team_files = [
        (output / "images" / "test" / f"test_{index:04d}.jpg").as_posix()
        for index, item in enumerate(selected["test"], 1) if item[3] == "tim_kandidat"
    ]
    (output / "team_test.txt").write_text("\n".join(team_files) + "\n", encoding="utf-8")
    team_list = json.dumps((output / "team_test.txt").as_posix())
    (output / "team_test.yaml").write_text(
        spec + f"test: {team_list}\nnames:\n{names}\n", encoding="utf-8")
    summary = {"source_audit": audit_counts, "split": counts}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=Path("artifacts/dataset_audit.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset_mixed_test"))
    build(parser.parse_args())
