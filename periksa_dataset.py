"""Periksa pasangan gambar/label, kotak dan duplikat pada dataset YOLO."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from prepare_dataset import NOMINALS, original_key


def check(directory, splits):
    with (directory / "sources.csv").open(encoding="utf-8", newline="") as handle:
        source = {(row["split"], row["file"]): row for row in csv.DictReader(handle)}
    seen_names = {}
    seen_contents = {}
    report = {}
    for split in splits:
        photos = {p.stem: p for p in (directory / "images" / split).glob("*.jpg")}
        labels = {p.stem: p for p in (directory / "labels" / split).glob("*.txt")}
        if photos.keys() != labels.keys() or not photos:
            raise ValueError(f"Gambar dan label tidak berpasangan di {split}.")
        objects = Counter()
        empty = 0
        for key, photo in photos.items():
            row = source[split, photo.name]
            for identity, index in (
                (original_key(row["archive_entry"]), seen_names),
                (hashlib.sha256(photo.read_bytes()).digest(), seen_contents),
            ):
                if identity in index and index[identity] != split:
                    raise ValueError(f"Duplikat lintas split: {photo.name}, {index[identity]}, {split}")
                index[identity] = split
            with Image.open(photo) as image:
                image.verify()
            lines = labels[key].read_text(encoding="utf-8").splitlines()
            empty += int(not lines)
            for line in lines:
                cls, x, y, w, h = map(float, line.split())
                if not (
                    cls.is_integer() and 0 <= cls < len(NOMINALS)
                    and w > 0 and h > 0
                    and -1e-7 <= x - w / 2 < x + w / 2 <= 1 + 1e-7
                    and -1e-7 <= y - h / 2 < y + h / 2 <= 1 + 1e-7
                ):
                    raise ValueError(f"Kotak/kelas di luar batas: {labels[key]}: {line}")
                objects[NOMINALS[int(cls)]] += 1
        report[split] = {"images": len(photos), "empty": empty, "objects": dict(objects)}
    if len(source) != sum(part["images"] for part in report.values()):
        raise ValueError("Jumlah sumber pada manifest tidak cocok dengan jumlah gambar.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check(args.dataset, ("train", "val", "test"))
    if args.demo:
        result.update(check(args.demo, ("demo",)))
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
