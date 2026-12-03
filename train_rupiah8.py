"""Latih model delapan nominal dari bobot hasil eksperimen lima nominal."""

import argparse
from pathlib import Path

from train_models import ROOT, YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "artifacts/dataset_rupiah8/data.yaml")
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/training_rupiah8")
    args = parser.parse_args()
    YOLO(str(args.initial.resolve())).train(
        data=str(args.dataset.resolve()), device=0, project=str(args.output.resolve()),
        name="expanded_seed42", epochs=12, imgsz=640, batch=16, workers=0, amp=True, seed=42,
        optimizer="AdamW", lr0=.002, degrees=4.0, fliplr=0, mosaic=.6, close_mosaic=3,
        verbose=False, plots=False,
    )


if __name__ == "__main__":
    main()
