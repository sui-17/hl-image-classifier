"""Read-only evaluation harness for data/dev.

Calls model.fit(train_dir, model_path) then model.predict_one(img_path, model_path)
on every image under data/dev/<class>/. Never touches data/test_sealed/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import model as model_mod

ROOT = Path(__file__).resolve().parent
CLASSES = ("normal", "zentai")


def _collect(dev_dir: Path) -> list[tuple[str, int, Path]]:
    items = []
    for ci, cname in enumerate(CLASSES):
        d = dev_dir / cname
        if not d.is_dir():
            raise SystemExit(f"Missing dev class dir: {d}")
        for p in sorted(x for x in d.iterdir() if x.is_file()):
            items.append((cname, ci, p))
    return items


def _metrics(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "confusion": {"TP": tp, "TN": tn, "FP": fp, "FN": fn}, "n": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir", default=str(ROOT / "data" / "fit"))
    ap.add_argument("--dev-dir", default=str(ROOT / "data" / "dev"))
    ap.add_argument("--model", default=str(ROOT / "models" / "current.npz"))
    ap.add_argument("--preds", default=str(ROOT / "dev_preds.json"))
    ap.add_argument("--no-fit", action="store_true")
    args = ap.parse_args()

    fit_dir = Path(args.fit_dir).resolve()
    dev_dir = Path(args.dev_dir).resolve()
    if "test_sealed" in str(dev_dir) or "test_sealed" in str(fit_dir):
        raise SystemExit("Refusing to touch data/test_sealed/")
    model_path = Path(args.model).resolve()
    preds_path = Path(args.preds).resolve()

    if not args.no_fit:
        model_mod.fit(fit_dir, model_path)

    items = _collect(dev_dir)
    if not items:
        raise SystemExit("No dev images found")

    # Warm up model loading + first feature extraction (not counted in timing).
    _ = model_mod.predict_one(items[0][2], model_path)

    records = []
    times_ms = []
    y_true: list[int] = []
    y_pred: list[int] = []
    fp_names: list[str] = []
    fn_names: list[str] = []
    for cname, ci, p in items:
        t0 = time.perf_counter()
        pred, score = model_mod.predict_one(p, model_path)
        ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(ms)
        y_true.append(ci)
        y_pred.append(pred)
        rel = f"{cname}/{p.name}"
        if ci == 0 and pred == 1:
            fp_names.append(rel)
        if ci == 1 and pred == 0:
            fn_names.append(rel)
        records.append({"path": rel, "class": cname, "label": ci, "pred": int(pred),
                        "pred_class": CLASSES[int(pred)], "score": float(score),
                        "correct": bool(pred == ci), "ms": ms})

    metrics = _metrics(y_true, y_pred)
    # Previous predictions, if any, for corrected / broken / still-wrong counts.
    comparison = None
    if preds_path.exists():
        try:
            old = json.loads(preds_path.read_text(encoding="utf-8"))
            old_map = {r["path"]: bool(r["correct"]) for r in old.get("predictions", [])}
            new_map = {r["path"]: r["correct"] for r in records}
            common = sorted(set(old_map) & set(new_map))
            if common:
                comparison = {
                    "n_common": len(common),
                    "corrected": sum(1 for k in common if (not old_map[k]) and new_map[k]),
                    "broken": sum(1 for k in common if old_map[k] and (not new_map[k])),
                    "still_wrong": sum(1 for k in common if (not old_map[k]) and (not new_map[k])),
                    "still_right": sum(1 for k in common if old_map[k] and new_map[k]),
                    "old_accuracy": sum(old_map[k] for k in common) / len(common),
                    "new_accuracy": sum(new_map[k] for k in common) / len(common),
                }
        except Exception as exc:
            comparison = {"error": f"{type(exc).__name__}: {exc}"}

    t = np.asarray(times_ms, dtype=np.float64)
    timing = {"mean_ms": float(t.mean()), "p95_ms": float(np.percentile(t, 95)),
              "median_ms": float(np.median(t))}
    model_bytes = model_path.stat().st_size if model_path.exists() else None
    out = {
        "model_path": str(model_path),
        "model_bytes": model_bytes,
        "metrics": metrics,
        "timing": timing,
        "fp": fp_names,
        "fn": fn_names,
        "comparison_to_previous": comparison,
        "predictions": records,
    }
    preds_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"model_bytes: {model_bytes}")
    print(f"accuracy={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
          f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f}")
    print(f"confusion: {metrics['confusion']}")
    print(f"timing_ms: mean={timing['mean_ms']:.3f} p95={timing['p95_ms']:.3f} median={timing['median_ms']:.3f}")
    print(f"FP ({len(fp_names)}): {fp_names}")
    print(f"FN ({len(fn_names)}): {fn_names}")
    if comparison is not None:
        print("comparison_to_previous:", comparison)
    print("saved predictions ->", preds_path)


if __name__ == "__main__":
    main()
