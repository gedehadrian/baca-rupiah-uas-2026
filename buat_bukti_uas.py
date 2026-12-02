"""Buat galeri, tabel peninjauan dan grafik dari keluaran evaluasi UAS."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
RESULTS = ART / "hasil_uas"
FIGURES = RESULTS / "figures"
FONT = Path("C:/Windows/Fonts/arial.ttf")
BOLD = Path("C:/Windows/Fonts/arialbd.ttf")
CLS = ("idr_1000", "idr_2000", "idr_5000", "idr_10000", "idr_20000", "latar")
PROBLEMS = {"benar": "Benar", "terlewat": "Objek terlewat", "salah_kelas": "Salah kelas",
            "kotak": "Kotak tidak pas", "deteksi_palsu": "Deteksi palsu"}


def label(name):
    if name.startswith("idr_"):
        return "Rp" + f"{int(name.split('_')[1]):,}".replace(",", ".")
    return name


def text(draw, position, value, size, color="#17213a", bold=False):
    draw.text(position, value, fill=color, font=ImageFont.truetype(BOLD if bold else FONT, size))


def marked_photo(path, truth, preds, width, height):
    image = Image.open(path).convert("RGB")
    thumb = ImageOps.contain(image, (width, height))
    factor = thumb.width / image.width
    canvas = Image.new("RGB", (width, height), "#e7ebf2")
    origin = ((width - thumb.width) // 2, (height - thumb.height) // 2)
    canvas.paste(thumb, origin)
    draw = ImageDraw.Draw(canvas)
    for box, color in [(b, "#60f3c6") for b in truth] + [(b, "#ffbd55") for b in preds]:
        x1, y1, x2, y2 = box["xyxy"]
        rect = (origin[0] + x1 * factor, origin[1] + y1 * factor,
                origin[0] + x2 * factor, origin[1] + y2 * factor)
        draw.rectangle(rect, outline=color, width=4)
    return canvas


def sheet(rows, model, photos, name, columns=2):
    width, image_height, item_height = 500, 300, 392
    canvas = Image.new("RGB", (columns * width, math.ceil(len(rows) / columns) * item_height), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (row, explanation) in enumerate(rows):
        left, top = (i % columns) * width, (i // columns) * item_height
        pane = marked_photo(photos / row["file"], row["truth"], row[model]["guesses"], width - 16, image_height)
        canvas.paste(pane, (left + 8, top + 4))
        text(draw, (left + 10, top + 311), row["file"] + "   " + explanation, 21, bold=True)
        gt = ", ".join(label(b["class"]) for b in row["truth"])
        preds = ", ".join(label(b["class"]) for b in row[model]["guesses"][:3]) or "tanpa deteksi"
        text(draw, (left + 10, top + 341), f"Rujukan {gt}", 19)
        text(draw, (left + 10, top + 366), f"Prediksi {preds}", 18)
    canvas.save(FIGURES / name, quality=92)


def charts(experiments, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    ticks = ["1.000", "2.000", "5.000", "10.000", "20.000", "Latar"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), layout="constrained")
    for name, axis in zip(("M0", "M2"), axes):
        cm = test["summary"][name]["matrix"]
        values = np.array([[cm[t].get(p, 0) for p in CLS] for t in CLS])
        axis.imshow(values, cmap="Blues", vmin=0, vmax=max(30, values.max()))
        axis.set(title=name, xlabel="Prediksi nominal (Rp)", ylabel="Rujukan nominal (Rp)")
        axis.set_xticks(range(6), ticks, rotation=45, fontsize=8)
        axis.set_yticks(range(6), ticks, fontsize=8)
        for i in range(6):
            for j in range(6):
                if values[i, j]:
                    axis.text(j, i, str(values[i, j]), ha="center", va="center",
                              color="white" if values[i, j] > 17 else "#17213a", fontsize=9)
    fig.savefig(FIGURES / "confusion.png", dpi=190, bbox_inches="tight")
    plt.close(fig)
    chosen = experiments["M2"]
    folder = Path(chosen["weights"]).parents[1]
    with (folder / "results.csv").open(encoding="utf-8", newline="") as handle:
        series = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in series]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    for metric, column, color in (("mAP50", "metrics/mAP50(B)", "#10658d"),
                                  ("mAP50–95", "metrics/mAP50-95(B)", "#266342")):
        axes[0].plot(epochs, [float(row[column]) for row in series], "o-", color=color, label=metric)
    axes[0].set(xlabel="Epoch", ylabel="Skor validasi", ylim=(0, 1.03), xticks=epochs)
    axes[0].grid(alpha=0.22)
    axes[0].legend()
    for term, color in (("train/box_loss", "#193572"), ("val/box_loss", "#9b3d19")):
        axes[1].plot(epochs, [float(row[term]) for row in series], "o-", color=color, label=term)
    axes[1].set(xlabel="Epoch", ylabel="Box loss", xticks=epochs)
    axes[1].grid(alpha=0.22)
    axes[1].legend(fontsize=8)
    fig.savefig(FIGURES / "training.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def evidence():
    FIGURES.mkdir(exist_ok=True)
    test = json.loads((RESULTS / "test_details.json").read_text())
    demo = json.loads((RESULTS / "demo_details.json").read_text())
    experiment = json.loads((RESULTS / "experiments.json").read_text())
    test_files = ART / "dataset_uas" / "images" / "test"
    demo_files = ART / "demo_uas" / "images" / "demo"

    def variety(field):
        selected = []
        for target in CLS[:-1]:
            same = [row for row in test["images"] if row["truth"][0]["class"] == target]
            groups = [row for row in same if any(m["type"] == "salah_kelas" for m in row[field]["matches"])]
            other = [row for row in same if row not in groups]
            selected.extend((groups[:1] + other[:1]) if groups and other else same[:2])
        return selected

    m0_examples = [(row, "Salah kelas" if any(m["type"] == "salah_kelas" for m in row["M0"]["matches"])
                    else "Terlewat") for row in variety("M0")]
    for i in range(2):
        sheet(m0_examples[i * 5: (i + 1) * 5], "M0", test_files, f"m0_{i + 1}.jpg", 3)
    failures = []
    used = set()
    for category, quota in (("kotak", 5), ("salah_kelas", 7), ("deteksi_palsu", 3), ("terlewat", 20)):
        selected = 0
        for row in test["images"]:
            if selected == quota or len(failures) == 20:
                break
            if row["file"] in used or not any(m["type"] == category for m in row["M2"]["matches"]):
                continue
            failures.append((row, PROBLEMS[category]))
            used.add(row["file"])
            selected += 1
    for i in range(math.ceil(len(failures) / 5)):
        sheet(failures[i * 5:(i + 1) * 5], "M2", test_files, f"m2_{i + 1}.jpg", 3)
    (RESULTS / "failure_examples.json").write_text(json.dumps(
        [{"file": row["file"], "category": category, "matches": row["M2"]["matches"]}
         for row, category in failures], indent=2), encoding="utf-8")

    demo_rows = []
    for row in demo["images"]:
        item = {"foto": row["file"], "nominal_rujukan": label(row["truth"][0]["class"])}
        for name in ("M0", "M2"):
            entries = row[name]["matches"]
            tp = sum(match["type"] == "benar" for match in entries)
            item.update({f"{name}_benar": tp, f"{name}_terlewat": len(row["truth"]) - tp,
                         f"{name}_salah": len(row[name]["guesses"]) - tp})
        demo_rows.append(item)
    with (RESULTS / "demo_counts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=demo_rows[0].keys())
        writer.writeheader()
        writer.writerows(demo_rows)
    for i in range(3):
        chunk = [(row, "Benar" if demo_rows[i * 10 + j]["M2_benar"] else "Gagal")
                 for j, row in enumerate(demo["images"][i * 10:(i + 1) * 10])]
        sheet(chunk, "M2", demo_files, f"demo_review_{i+1}.jpg", 5)
    charts(experiment, test)
    print("Demo", Counter({field: sum(row[field] for row in demo_rows)
                           for field in list(demo_rows[0].keys())[2:]}))


if __name__ == "__main__":
    evidence()
