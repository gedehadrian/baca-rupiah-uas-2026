"""Pilih M2 pada validasi dan evaluasi model pada test serta set demo."""

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from train_models import ROOT, YOLO, np, export_browser_model
from prepare_dataset import NOMINALS

METRICS = ("precision", "recall", "map50", "map")
LABELS = tuple(f"idr_{n}" for n in NOMINALS)


def score_model(weights, dataset, size, split, project, name):
    result = YOLO(str(weights)).val(
        data=str(dataset), split=split, imgsz=size, device=0, workers=0,
        plots=False, verbose=False, project=str(project), name=name,
    )
    overall = dict(zip(METRICS, map(float, (result.box.mp, result.box.mr, result.box.map50, result.box.map))))
    classes = {
        LABELS[int(index)]: dict(zip(METRICS, map(float, result.box.class_result(pos))))
        for pos, index in enumerate(result.box.ap_class_index)
    }
    payload = {"overall": overall, "classes": classes, "inference_ms": float(result.speed["inference"])}
    if split == "val":
        peak_index = int(np.argmax(np.mean(result.box.f1_curve, axis=0)))
        peak = float(result.box.px[peak_index])
        payload.update(f1_peak=peak, speech_threshold=float(np.clip(peak, 0.60, 0.92)))
    return payload


def bbox_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area - intersection) if intersection else 0


def classify(truth, guesses):
    available = set(range(len(guesses)))
    matched = []
    for target in truth:
        overlaps = {i: bbox_iou(target["xyxy"], guesses[i]["xyxy"]) for i in sorted(available)}
        choice = next((i for i in sorted(overlaps, key=overlaps.get, reverse=True)
                       if overlaps[i] >= 0.5 and guesses[i]["class"] == target["class"]), None)
        if choice is None and overlaps:
            choice = max(overlaps, key=overlaps.get)
            if overlaps[choice] < 0.1:
                choice = None
        if choice is None:
            matched.append({"truth": target, "prediction": None, "iou": 0, "type": "terlewat"})
            continue
        available.remove(choice)
        prediction = guesses[choice]
        iou = overlaps[choice]
        problem = ("kotak" if iou < 0.5 else
                   "salah_kelas" if prediction["class"] != target["class"] else "benar")
        matched.append({"truth": target, "prediction": prediction, "iou": iou, "type": problem})
    for i in sorted(available):
        matched.append({"truth": None, "prediction": guesses[i], "iou": 0, "type": "deteksi_palsu"})
    return matched


def ground_truth(path, width, height):
    truth = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, x, y, w, h = map(float, line.split())
        truth.append({"class": LABELS[int(cls)],
                      "xyxy": [(x - w / 2) * width, (y - h / 2) * height,
                               (x + w / 2) * width, (y + h / 2) * height]})
    return truth


def predict_set(base, split, models, output):
    paths = sorted((base / "images" / split).glob("*.jpg"))
    details = {p.name: {"file": p.name} for p in paths}
    summaries = {}
    for name, (weights, size, threshold) in models.items():
        detector = YOLO(str(weights))
        inference = []
        counts = Counter()
        matrix = {label: Counter() for label in (*LABELS, "latar")}
        visible_coco = 0
        for result in detector.predict(
            [str(p) for p in paths], stream=True, batch=8, imgsz=size, conf=threshold,
            device=0, verbose=False,
        ):
            photo = Path(result.path)
            height, width = result.orig_shape
            labels = base / "labels" / split / photo.with_suffix(".txt").name
            truth = ground_truth(labels, width, height)
            guesses = [{"class": detector.names[int(cls)], "xyxy": xyxy, "confidence": conf}
                       for cls, xyxy, conf in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist(),
                                                  result.boxes.conf.tolist())]
            visible_coco += int(name == "M0" and bool(guesses))
            matches = classify(truth, guesses)
            counts.update(match["type"] for match in matches)
            for match in matches:
                target = match["truth"]["class"] if match["truth"] else "latar"
                predicted = match["prediction"]["class"] if match["prediction"] else "latar"
                if predicted not in LABELS or match["type"] == "kotak":
                    predicted = "latar"
                if (target, predicted) != ("latar", "latar"):
                    matrix[target][predicted] += 1
                if match["type"] == "kotak" and match["prediction"]["class"] in LABELS:
                    matrix["latar"][match["prediction"]["class"]] += 1
            inference.append(float(result.speed["inference"]))
            record = details[photo.name]
            record["truth"] = truth
            record[name] = {"guesses": guesses, "matches": matches}
        summaries[name] = {
            "threshold": threshold, "images": len(inference), "counts": dict(counts),
            "matrix": matrix, "mean_gpu_ms": float(np.mean(inference)),
            "median_gpu_ms": float(np.median(inference)), "images_with_coco": visible_coco,
            "size_pt": weights.stat().st_size,
        }
    saved = {"summary": summaries, "images": list(details.values())}
    (output / f"{split}_details.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return saved


def evaluate(data, demo, output, publish_assets, reproduced_runs=None):
    old = ROOT / "artifacts" / "training_mixed_test"
    extra = ROOT / "artifacts" / "uas_runs"
    output.mkdir(parents=True, exist_ok=False)
    table = []
    for experiment, name, size, source_dir in (
        ("M1", "m1", 640, old / "runs"),
        ("Latar negatif", "round1_backgrounds", 640, old / "runs"),
        ("Ukuran 512", "round2_size", 512, old / "runs"),
        ("Rotasi 12 derajat", "round3_rotation", 640, old / "runs"),
        ("Tambahan publik awal", "public_supplement", 512,
         ROOT / "artifacts" / "training_uang_rupiah_gpu" / "runs"),
        ("Tambahan publik akhir", "uas_public", 512, extra),
    ):
        for seed in (42, 91):
            run = f"{name}_seed{seed}"
            historical_runs = extra if seed == 91 and name in ("round1_backgrounds", "round3_rotation") else source_dir
            folder = (reproduced_runs or historical_runs) / run
            weights = folder / "weights" / "best.pt"
            result = score_model(weights, data / "data.yaml", size, "val", output / "validasi", run)
            cfg = f"{size} px, 6 epoch, batch 8"
            table.append({"experiment": experiment, "seed": seed, "size": size, "config": cfg,
                          "weights": weights.as_posix(), "validation": result})
            results = output / "results"
            results.mkdir(exist_ok=True)
            shutil.copyfile(folder / "results.csv", results / f"{run}.csv")
            shutil.copyfile(folder / "args.yaml", results / f"{run}.yaml")
            print(f"VAL {run} {result['overall']['map']:.5f}", flush=True)

    candidates = {row["experiment"] for row in table if row["experiment"] != "M1"}
    validation_means = {name: float(np.mean([r["validation"]["overall"]["map"]
                                            for r in table if r["experiment"] == name]))
                        for name in sorted(candidates)}
    winner = max(validation_means, key=validation_means.get)
    m1 = max((r for r in table if r["experiment"] == "M1"), key=lambda r: r["validation"]["overall"]["map"])
    m2 = max((r for r in table if r["experiment"] == winner), key=lambda r: r["validation"]["overall"]["map"])
    (output / "experiments.json").write_text(
        json.dumps({"runs": table, "validation_means": validation_means, "M1": m1, "M2": m2}, indent=2),
        encoding="utf-8",
    )

    m0_weights = ROOT / "artifacts" / "weights" / "yolo26n.pt"
    final_weights = output / "weights"
    final_weights.mkdir()
    shutil.copyfile(m0_weights, final_weights / "M0_yolo26n.pt")
    for name, selected in (("M1", m1), ("M2", m2)):
        shutil.copyfile(selected["weights"], final_weights / f"{name}_best.pt")
    zero = dict.fromkeys(METRICS, 0.0)
    metrics = {"M0": {"overall": zero, "classes": dict.fromkeys(LABELS, zero),
                      "reason": "COCO tidak menyediakan kelas nominal Rupiah."}}
    models = {"M0": (m0_weights, 640, 0.25)}
    for name, selected in (("M1", m1), ("M2", m2)):
        weights = final_weights / f"{name}_best.pt"
        metrics[name] = score_model(weights, data / "data.yaml", selected["size"], "test", output / "test", name)
        models[name] = (weights, selected["size"], selected["validation"]["speech_threshold"])
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predict_set(data, "test", models, output)
    demo_models = {name: (*models[name][:2], 0.25) for name in ("M0", "M2")}
    predict_set(demo, "demo", demo_models, output)

    if publish_assets:
        assets = ROOT / "web" / "public" / "models"
        assets.mkdir(parents=True, exist_ok=True)
        config = {"m0": export_browser_model(models["M0"][0], "m0", assets, 640),
                  "m2": export_browser_model(models["M2"][0], "m2", assets, m2["size"])}
        config["m2"]["speechThreshold"] = models["M2"][2]
        # Version the model URL so existing browser caches cannot select old weights.
        revision = f"uas-{int(m2['validation']['overall']['map'] * 1e6)}"
        config["m2"]["url"] += f"?v={revision}"
        config["revision"] = revision
        (assets / "models.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"M2 {winner}, seed {m2['seed']}", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts" / "dataset_uas")
    parser.add_argument("--demo", type=Path, default=ROOT / "artifacts" / "demo_uas")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "hasil_uas")
    parser.add_argument("--runs", type=Path, help="Folder runs yang dihasilkan reproduce_uas.py")
    parser.add_argument("--web-assets", action="store_true")
    args = parser.parse_args()
    evaluate(args.data.resolve(), args.demo.resolve(), args.output.resolve(), args.web_assets,
             args.runs.resolve() if args.runs else None)
