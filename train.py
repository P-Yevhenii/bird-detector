"""Fine-tune YOLO26n on the single-class `bird` dataset built by prepare_data.py.

The pretrained COCO checkpoint `yolo26n.pt` is downloaded by Ultralytics on first use.
After training, the best checkpoint is copied to `weights/best.pt`.

Usage:
    python train.py                                   # full training with defaults (MPS on Apple Silicon)
    python train.py --epochs 50 --batch 8 --imgsz 800
    python train.py --epochs 1 --device cpu --fraction 0.1 --weights-out /tmp/smoke.pt   # smoke test
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def select_device(requested: str) -> str:
    """Resolve `auto` to the best available device: mps -> cuda -> cpu."""
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26n to detect birds.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "bird.yaml",
                        help="Dataset yaml from prepare_data.py (default: data/bird.yaml)")
    parser.add_argument("--model", default="yolo26n.pt",
                        help="Starting checkpoint (default: yolo26n.pt, COCO-pretrained)")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs (default: 100)")
    parser.add_argument("--patience", type=int, default=30,
                        help="Early stopping: epochs without val improvement (default: 30)")
    # Ultralytics `optimizer=auto` picks AdamW lr=0.002 for short runs: on this small dataset it wipes out
    # the COCO-pretrained bird features after warmup (val mAP50 0.70 -> 0.37), so fine-tune gently instead.
    parser.add_argument("--optimizer", default="AdamW",
                        help="Optimizer: AdamW | SGD | auto ... (default: AdamW)")
    parser.add_argument("--lr0", type=float, default=0.0005, help="Initial learning rate (default: 0.0005)")
    parser.add_argument("--no-cos-lr", dest="cos_lr", action="store_false",
                        help="Use linear LR decay instead of cosine")
    parser.add_argument("--imgsz", type=int, default=640, help="Train image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size (default: 16, fits 16 GB unified memory on MPS)")
    parser.add_argument("--device", default="auto",
                        help="auto | mps | cpu | 0 (CUDA index) (default: auto = mps -> cuda -> cpu)")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="Share of the train set to use, for quick checks (default: 1.0)")
    parser.add_argument("--project", type=Path, default=ROOT / "runs",
                        help="Directory for training runs (default: runs)")
    parser.add_argument("--name", default="bird_yolo26n", help="Run name inside --project (default: bird_yolo26n)")
    parser.add_argument("--weights-out", type=Path, default=ROOT / "weights" / "best.pt",
                        help="Where to copy the best checkpoint (default: weights/best.pt)")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if not 0.0 < args.fraction <= 1.0:
        parser.error("--fraction must be in (0, 1]")
    if not args.data.is_file():
        parser.error(f"dataset yaml not found: {args.data} (run `python prepare_data.py` first)")
    return args


def print_environment(device: str) -> None:
    print(f"Python {platform.python_version()} | torch {torch.__version__} | ultralytics {ultralytics.__version__}")
    print(f"Platform: {platform.platform()} | processor: {platform.processor() or 'n/a'}")
    print(f"Device: {device}")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    print_environment(device)

    model = YOLO(args.model)
    started = time.perf_counter()
    metrics = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        cos_lr=args.cos_lr,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        fraction=args.fraction,
        project=str(args.project.resolve()),
        name=args.name,
        single_cls=True,
        plots=True,
    )
    elapsed_min = (time.perf_counter() - started) / 60

    trainer = model.trainer
    best = Path(trainer.best)
    if not best.is_file():
        sys.exit(f"Training finished but best checkpoint is missing: {best}")
    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.weights_out)

    print("\n=== Training summary ===")
    print(f"Run directory : {trainer.save_dir}")
    print(f"Best weights  : {best}")
    print(f"Copied to     : {args.weights_out}")
    print(f"Epochs run    : {trainer.epoch + 1} / {args.epochs}")
    print(f"Wall time     : {elapsed_min:.1f} min on {device}")
    if metrics is not None:
        box = metrics.box
        print(f"Val (best.pt) : P={box.mp:.3f} R={box.mr:.3f} mAP50={box.map50:.3f} mAP50-95={box.map:.3f}")


if __name__ == "__main__":
    main()
