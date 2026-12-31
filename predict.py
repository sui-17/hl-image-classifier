"""Minimal inference CLI for the frozen HL classifier.

Usage:
    python predict.py <image_path_or_folder> [--model models/current.npz]

Outputs one line per image: path, predicted class, margin, confidence.
`margin` = score(zentai) - score(normal); positive favors zentai.
`confidence` = sigmoid(margin) mapped to the predicted class (monotone, uncalibrated).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def _iter_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise SystemExit(f"Path not found: {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="image file or folder")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "models" / "current.npz"))
    args = ap.parse_args()

    target = Path(args.target)
    images = _iter_images(target)
    if not images:
        raise SystemExit(f"No images found under: {target}")

    classes = ("normal", "zentai")
    for img in images:
        pred, margin = model.predict_one(img, args.model)
        p_zentai = 1.0 / (1.0 + math.exp(-margin))
        confidence = p_zentai if pred == 1 else 1.0 - p_zentai
        print(f"{img}\t{classes[pred]}\tmargin={margin:.4f}\tconfidence={confidence:.4f}")


if __name__ == "__main__":
    main()
