"""Cocokkan nama asli ekspor proyek dengan arsip publik dan folder unggahan."""

import argparse
import datetime
import json
import re
from pathlib import Path
from zipfile import ZipFile

from prepare_dataset import PRIMARY, PUBLIC, entries, original_key, original_name


def capture_date(entry):
    name = original_name(entry)
    calendar = re.search(r"(?<!\d)(2026\d{4})[_-]?\d{6}", name)
    if calendar:
        return calendar.group(1)
    epoch = re.search(r"(?<!\d)(1[789]\d{11})(?!\d)", name)
    if not epoch:
        return "unknown"
    utc7 = datetime.timezone(datetime.timedelta(hours=7))
    return datetime.datetime.fromtimestamp(int(epoch.group(1)) / 1000, tz=utc7).strftime("%Y%m%d")


def audit(labelled, uploads, output):
    originals = {}
    for path in uploads.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".heic"}:
            originals.setdefault(original_key(path.name), set()).add(path.parent.name)
    with ZipFile(labelled / PUBLIC) as public:
        public_names = {original_key(name) for name in entries(public)}
    rows = []
    with ZipFile(labelled / PRIMARY) as main:
        for entry in entries(main):
            key = original_key(entry)
            date = capture_date(entry)
            groups = originals.get(key, set())
            status = "unmatched"
            if key in public_names:
                status = "public_match"
            elif "dataset_negatif" in groups:
                status = "public_neg"
            elif groups:
                status = "raw_match_dated" if date != "unknown" else "raw_match_undated"
            label = entry.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            classes = [int(line.split()[0])
                       for line in main.read(label).decode("utf-8-sig").splitlines() if line.strip()]
            rows.append({
                "zip_entry": entry, "key": key, "original": original_name(entry), "date": date,
                "status": status, "raw_groups": sorted(groups), "classes": classes,
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labelled", type=Path, required=True)
    parser.add_argument("--uploads", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset_audit.json"))
    args = parser.parse_args()
    audit(args.labelled, args.uploads, args.output)
