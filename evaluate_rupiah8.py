"""Evaluate the expanded model and prepare versioned ONNX assets."""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from evaluasi_uas import bbox_iou
from prepare_rupiah8 import CLASSES, EXTRA, load_rows
from train_models import ROOT, YOLO, export_browser_model, np

LABELS = tuple(f"idr_{nominal}" for nominal in CLASSES)


def load_truth(path, height, width):
    truth = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, cx, cy, w, h = map(float, line.split())
        truth.append((int(cls), [(cx - w/2) * width, (cy - h/2) * height,
                                 (cx + w/2) * width, (cy + h/2) * height]))
    return truth


def validation_thresholds(model, dataset, output):
    results = model.val(data=str(dataset / "data.yaml"), imgsz=640, split="val", device=0,
                        workers=0, plots=False, project=str(output), name="validasi")
    thresholds = {}
    for i, index in enumerate(results.box.ap_class_index):
        curve = results.box.f1_curve[i]
        # Use the lower edge of the near-optimal F1 region, with a speech floor.
        floor = 0.70 if CLASSES[int(index)] == "75000" else 0.60
        viable = np.flatnonzero(curve >= float(curve.max()) * 0.98)
        operating = float(results.box.px[viable[0]]) if curve.max() and len(viable) else floor
        thresholds[LABELS[int(index)]] = float(np.clip(operating, floor, 0.90))
    return thresholds


def evaluate_test(model, dataset, thresholds, output):
    metrics = model.val(data=str(dataset / "data.yaml"), imgsz=640, split="test", device=0,
                        workers=0, plots=False, project=str(output), name="uji")
    ap = {CLASSES[int(index)]: [float(value) for value in metrics.box.class_result(i)]
          for i, index in enumerate(metrics.box.ap_class_index)}
    _, manifest = load_rows(dataset)
    sources = {row["file"]: row for row in manifest if row["split"] == "test"}
    counts = defaultdict(Counter)
    examples = []
    paths = sorted((dataset / "images" / "test").glob("*.jpg"))
    for result in model.predict([str(p) for p in paths], stream=True, batch=16, device=0,
                                imgsz=640, rect=False, conf=0.25, verbose=False):
        filename = Path(result.path).name
        truth = load_truth(dataset / "labels" / "test" / Path(filename).with_suffix(".txt"),
                           *result.orig_shape)
        if len(truth) != 1:
            raise ValueError(f"Test satu lembar diharapkan: {filename}")
        target, box = truth[0]
        nominal = CLASSES[target]
        predictions = [
            {"class": LABELS[int(cls)], "score": conf, "iou": bbox_iou(box, xyxy)}
            for cls, conf, xyxy in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                      result.boxes.xyxy.tolist())
        ]
        counts[nominal]["photos"] += 1
        counts[nominal]["visual_correct"] += int(any(
            p["class"] == LABELS[target] and p["iou"] >= 0.5 for p in predictions))
        strong = [p for p in predictions[:12] if p["score"] >= thresholds.get(p["class"], 0.60)]
        voice = strong[0]["class"] if len(strong) == 1 else None
        counts[nominal]["spoken_correct"] += int(voice == LABELS[target] and strong[0]["iou"] >= 0.5)
        counts[nominal]["spoken_wrong"] += int(voice is not None and
                                                (voice != LABELS[target] or strong[0]["iou"] < 0.5))
        counts[nominal]["asked_retry"] += int(voice is None)
        examples.append({"file": filename, "truth": LABELS[target], "spoken": voice,
                         "predictions": predictions, "source": sources[filename]["source"]})
    report = {"map50": float(metrics.box.map50), "map": float(metrics.box.map),
              "thresholds": thresholds, "per_class": counts, "ap": ap, "examples": examples}
    (output / "evaluasi.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(report, examples=None), indent=2), flush=True)
    return report


def export(weights, thresholds):
    assets = ROOT / "web" / "public" / "models"
    config_path = assets / "models.json"
    legacy_path = assets / "uas.json"
    if not legacy_path.exists():
        shutil.copyfile(config_path, legacy_path)
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    revision = hashlib.sha256(weights.read_bytes()).hexdigest()[:10]
    config = export_browser_model(weights, f"m2_rupiah8_{revision}", assets, 640)
    config["speechThresholds"] = thresholds
    config_path.write_text(json.dumps({"revision": f"rupiah8-{revision}",
                                      "m0": legacy["m0"], "m2": config}, indent=2),
                           encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "training_rupiah8" /
                        "expanded_seed42" / "weights" / "best.pt")
    args = parser.parse_args()
    dataset = ROOT / "artifacts" / "dataset_rupiah8"
    output = ROOT / "artifacts" / "hasil_rupiah8"
    output.mkdir(exist_ok=True)
    model = YOLO(str(args.weights))
    if tuple(model.names.values()) != LABELS:
        raise ValueError("Urutan delapan kelas berbeda dari dataset.")
    thresholds = validation_thresholds(model, dataset, output)
    report = evaluate_test(model, dataset, thresholds, output)
    if args.export:
        if any(c["visual_correct"] == 0 for c in report["per_class"].values()):
            raise ValueError("Ada kelas tanpa deteksi benar pada set uji.")
        if any(report["per_class"][nominal]["spoken_correct"] == 0 for nominal in EXTRA):
            raise ValueError("Ada pecahan baru tanpa pembacaan audio benar pada set uji.")
        export(args.weights, thresholds)
