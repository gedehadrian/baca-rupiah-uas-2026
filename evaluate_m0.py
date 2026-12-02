"""Jalankan model COCO pada foto uji dan catat prediksi aslinya."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO


def evaluate(dataset, output, weights):
    with (dataset / "sources.csv").open(encoding="utf-8", newline="") as handle:
        rows = {row["file"]: row for row in csv.DictReader(handle) if row["split"] == "test"}
    sources = [str((dataset / "images" / "test" / name).resolve()) for name in rows]
    model = YOLO(str(weights))
    details = []
    for result in model.predict(sources, stream=True, batch=8, imgsz=640,
                                conf=0.25, device="cpu", verbose=False):
        filename = Path(result.path).name
        boxes = [{"coco_class": model.names[int(cls)], "score": confidence,
                  "xyxy": xyxy}
                 for cls, confidence, xyxy in zip(
                     result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
        details.append({"file": filename, "source": rows[filename]["source"], "boxes": boxes,
                        "inference_ms": result.speed["inference"]})
    if len(details) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} images, got {len(details)}")
    summary = {}
    subsets = {
        "test_gabungan": details,
        "test_tim_kandidat": [d for d in details if d["source"] == "tim_kandidat"],
    }
    for subset, results in subsets.items():
        if not results:
            continue
        stats = Counter(box["coco_class"] for result in results for box in result["boxes"])
        summary[subset] = {
            "images": len(results),
            "images_with_coco_detections": sum(bool(d["boxes"]) for d in results),
            "coco_boxes": dict(stats),
            "mean_cpu_inference_ms": sum(d["inference_ms"] for d in results) / len(results),
            "target_recall": 0,
            "mapping": "COCO tidak memiliki kelas uang kertas atau nominal Rupiah.",
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "m0_coco_predictions.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    (output / "m0_coco_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "artifacts" / "dataset_mixed_test")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "training_mixed_test")
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "weights" / "yolo26n.pt")
    args = parser.parse_args()
    evaluate(args.dataset, args.output, args.weights)
