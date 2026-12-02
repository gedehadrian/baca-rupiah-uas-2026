"""Latih dan evaluasi model demo Rupiah dengan GPU laptop."""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch
import numpy as np
from ultralytics import YOLO


def export_browser_model(weight, model_id, output, imgsz):
    model = YOLO(str(weight))
    export = model.export(format="onnx", imgsz=imgsz, opset=17, device="cpu", simplify=False)
    shutil.copyfile(export, output / f"{model_id}.onnx")
    return {
        "url": f"/models/{model_id}.onnx",
        "size": imgsz,
        "names": [str(model.names[key]) for key in sorted(model.names)],
    }


def fit_detector(data, output, run_name, size, rotation, seed, epochs, batch):
    initial = ROOT / "artifacts" / "weights" / "yolo26n.pt"
    best = output / run_name / "weights" / "best.pt"
    if not best.is_file():
        YOLO(str(initial)).train(
            data=str(data), project=str(output), name=run_name, exist_ok=True,
            imgsz=size, epochs=epochs, device=0, batch=batch, workers=0,
            amp=True, plots=False, seed=seed, degrees=rotation, close_mosaic=0,
            verbose=False,
        )
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def train_public_supplement(args):
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = dataset / "data.yaml"
    (output / "dataset_summary.json").write_bytes((dataset / "summary.json").read_bytes())
    scores = []
    weights = []
    for seed in (42, 91):
        run_name = f"public_supplement_seed{seed}"
        best = fit_detector(data, output / "runs", run_name, 512, 0.0, seed,
                            args.epochs, args.batch)
        result = YOLO(str(best)).val(
            data=str(data), split="val", imgsz=512, device=0, workers=0,
            plots=False, verbose=False, project=str(output / "validation"), name=run_name,
        )
        scores.append({
            "seed": seed, "imgsz": 512, "epochs": args.epochs,
            "precision": float(result.box.mp), "recall": float(result.box.mr),
            "map50": float(result.box.map50), "map": float(result.box.map),
            "weights": best.relative_to(output).as_posix(),
        })
        weights.append(best)
        (output / "validation.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        print(f"VALIDATION {run_name} mAP50-95={result.box.map:.4f}", flush=True)
    winner = max(range(len(scores)), key=lambda index: scores[index]["map"])
    shutil.copyfile(weights[winner], output / "best.pt")
    (output / "selected.json").write_text(json.dumps(scores[winner], indent=2), encoding="utf-8")


def train(args):
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    web_models = ROOT / "web" / "public" / "models"
    web_models.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia untuk training lokal.")
    with (dataset / "sources.csv").open(encoding="utf-8", newline="") as handle:
        baseline = [row["file"] for row in csv.DictReader(handle)
                    if row["split"] == "train" and row["source"] != "public_negatif"]
    (output / "baseline_images.txt").write_text(
        "\n".join((dataset / "images" / "train" / image).as_posix() for image in baseline) + "\n",
        encoding="utf-8",
    )
    settings = (dataset / "data.yaml").read_text(encoding="utf-8")
    baseline_path = json.dumps((output / "baseline_images.txt").as_posix())
    if "train: images/train\n" not in settings:
        raise ValueError("Dataset harus dibuat dengan prepare_dataset.py.")
    (output / "baseline.yaml").write_text(
        settings.replace("train: images/train\n", f"train: {baseline_path}\n", 1),
        encoding="utf-8")
    initial = ROOT / "artifacts" / "weights" / "yolo26n.pt"
    runs = output / "runs"
    scores = []
    variants = [
        ("m1", output / "baseline.yaml", 640, 0.0),
        ("round1_backgrounds", dataset / "data.yaml", 640, 0.0),
        ("round2_size", output / "baseline.yaml", 512, 0.0),
        ("round3_rotation", output / "baseline.yaml", 640, 12.0),
    ]

    def run(entry, seed):
        name, data, size, rotation = entry
        run_name = f"{name}_seed{seed}"
        best = fit_detector(data, runs, run_name, size, rotation, seed, args.epochs, args.batch)
        result = YOLO(str(best)).val(data=str(data), split="val", imgsz=size,
                                    device=0, workers=0, plots=False, verbose=False)
        scores.append(dict(name=name, seed=seed, imgsz=size, degrees=rotation,
                           with_backgrounds=data.name=="data.yaml",
                           precision=float(result.box.mp), recall=float(result.box.mr),
                           map50=float(result.box.map50), map=float(result.box.map),
                           weights=str(best.relative_to(output))))
        (output / "experiments.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        print(f"VALIDATION {run_name} mAP50-95={result.box.map:.4f}", flush=True)
        return scores[-1], best

    m0 = export_browser_model(initial, "m0", web_models, 640)
    config_path = web_models / "models.json"
    config_path.write_text(json.dumps({"m0": m0}, indent=2), encoding="utf-8")
    baseline_score, m1 = run(variants[0], 42)
    shutil.copyfile(m1, output / "m1_best.pt")
    if args.baseline_only:
        return
    candidates = [run(variant, 42) for variant in variants[1:]]
    selected, m2 = max(candidates, key=lambda item: item[0]["map"])
    winning_variant = next(v for v in variants if v[0] == selected["name"])
    # Hold out the test set until both models have been picked from validation.
    run(variants[0], 91)
    run(winning_variant, 91)
    shutil.copyfile(m2, output / "m2_best.pt")
    shutil.copyfile(initial, output / "m0_yolo26n.pt")
    m2_config = export_browser_model(m2, "m2", web_models, selected["imgsz"])
    final_val = YOLO(str(m2)).val(data=str(winning_variant[1]), split="val",
                                 imgsz=selected["imgsz"], device=0, workers=0,
                                 plots=False, verbose=False)
    mean_f1 = np.mean(final_val.box.f1_curve, axis=0)
    peak = int(np.argmax(mean_f1))
    m2_config["speechThreshold"] = float(np.clip(final_val.box.px[peak], 0.60, 0.92))
    config_path.write_text(json.dumps({"m0": m0, "m2": m2_config}, indent=2), encoding="utf-8")

    evaluations = {
        "M0": {"target_classes": 0, "reason": "COCO tidak memiliki label nominal Rupiah."}
    }
    for title, weights, size in (("M1", m1, baseline_score["imgsz"]),
                                 ("M2", m2, selected["imgsz"])):
        model = YOLO(str(weights))
        sets = [("test_gabungan", dataset / "data.yaml")]
        if (dataset / "team_test.yaml").is_file():
            sets.append(("test_tim_kandidat", dataset / "team_test.yaml"))
        evaluations[title] = {}
        for label, data in sets:
            result = model.val(data=str(data), split="test", imgsz=size, device=0,
                               workers=0, plots=False, verbose=False)
            scores_by_class = {}
            for pos, label_index in enumerate(result.box.ap_class_index):
                p, r, ap50, ap = result.box.class_result(pos)
                scores_by_class[model.names[int(label_index)]] = [float(v) for v in (p, r, ap50, ap)]
            evaluations[title][label] = {
                "precision": float(result.box.mp), "recall": float(result.box.mr),
                "map50": float(result.box.map50), "map": float(result.box.map),
                "inference_ms": float(result.speed["inference"]),
                "classes": scores_by_class,
            }
    (output / "evaluations.json").write_text(json.dumps(evaluations, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "artifacts" / "dataset_mixed_test")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "training_mixed_test")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--baseline-only", action="store_true")
    modes.add_argument("--public-supplement", action="store_true")
    args = parser.parse_args()
    if args.public_supplement:
        train_public_supplement(args)
    else:
        train(args)
