"""Evaluate the fine-tuned bird detector and compare it with the COCO-pretrained baseline.

Both models are scored on the same split of `data/bird.yaml`:
  * fine-tuned: `weights/best.pt` (single class `bird`);
  * baseline:   `yolo26n.pt` restricted to COCO class `bird` (id 14) and mapped to class 0.

Usage:
    python evaluate.py                         # val split, fine-tuned vs baseline
    python evaluate.py --no-baseline --imgsz 800
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

from train import ROOT, select_device

COCO_BIRD_ID = 14


class CocoBirdValidator(DetectionValidator):
    """Keep only COCO `bird` predictions; `single_cls` then scores them as class 0.

    Ultralytics' own `classes=[14]` also filters dataset labels (ours are all class 0), leaving no ground truth,
    so the filter is applied to predictions only.
    """

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        outputs = super().postprocess(preds)
        return [{k: v[p["cls"] == COCO_BIRD_ID] for k, v in p.items()} for p in outputs]


@dataclass
class EvalResult:
    name: str
    precision: float
    recall: float
    map50: float
    map50_95: float
    best_f1: float
    best_f1_conf: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the bird detector against the COCO baseline.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "bird.yaml",
                        help="Dataset yaml (default: data/bird.yaml)")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt",
                        help="Fine-tuned weights (default: weights/best.pt)")
    parser.add_argument("--baseline", default="yolo26n.pt", help="COCO-pretrained baseline (default: yolo26n.pt)")
    parser.add_argument("--no-baseline", action="store_true", help="Skip the baseline evaluation")
    parser.add_argument("--split", default="val", choices=("train", "val"), help="Split to score (default: val)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", default="auto", help="auto | mps | cpu | 0 (default: auto)")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"dataset yaml not found: {args.data} (run `python prepare_data.py` first)")
    if not args.weights.is_file():
        parser.error(f"weights not found: {args.weights} (run `python train.py` first)")
    return args


def evaluate(name: str, model_path: str, args: argparse.Namespace, device: str,
             validator: type[DetectionValidator] | None = None) -> EvalResult:
    """Run Ultralytics validation on the bird split, always scoring as a single class."""
    metrics = YOLO(model_path).val(
        validator=validator,
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        single_cls=True,
        plots=False,
        project=str(ROOT / "runs" / "eval"),
        name=name,
        exist_ok=True,
        verbose=False,
    )
    box = metrics.box
    f1 = np.asarray(box.f1_curve).reshape(-1)  # F1 over 1000 confidence thresholds in [0, 1]
    best = int(f1.argmax())
    return EvalResult(
        name=name,
        precision=float(box.mp),
        recall=float(box.mr),
        map50=float(box.map50),
        map50_95=float(box.map),
        best_f1=float(f1[best]),
        best_f1_conf=best / (len(f1) - 1),
    )


def print_table(results: list[EvalResult], split: str, imgsz: int, device: str) -> None:
    print(f"\n=== Bird detection on `{split}` (imgsz={imgsz}, device={device}) ===")
    print("| model | P | R | mAP50 | mAP50-95 | best F1 @ conf |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r.name} | {r.precision:.3f} | {r.recall:.3f} | {r.map50:.3f} | {r.map50_95:.3f} "
              f"| {r.best_f1:.3f} @ {r.best_f1_conf:.2f} |")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    results = [evaluate("fine-tuned", str(args.weights), args, device)]
    if not args.no_baseline:
        results.append(evaluate("baseline-coco", args.baseline, args, device, validator=CocoBirdValidator))
    print_table(results, args.split, args.imgsz, device)


if __name__ == "__main__":
    main()
