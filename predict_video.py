"""Detect birds in a video and write a copy with bounding boxes drawn on every frame.

Frames are read with OpenCV, passed through the fine-tuned YOLO26n model one by one and written back
with the original resolution and frame rate. Each box is labelled with the class name and confidence,
e.g. `bird 0.87`.

Usage:
    python predict_video.py                                   # examples/input.mp4 -> runs/predict/output.mp4
    python predict_video.py --input birds.mp4 --output birds_out.mp4 --conf 0.25
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from train import ROOT, select_device

BOX_COLOR = (0, 200, 0)  # BGR green
TEXT_COLOR = (0, 0, 0)
DEFAULT_FPS = 30.0
PROGRESS_EVERY = 25  # frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the bird detector on a video file.")
    parser.add_argument("--input", type=Path, default=ROOT / "examples" / "input.mp4",
                        help="Input video (default: examples/input.mp4)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "predict" / "output.mp4",
                        help="Output video with boxes, .mp4 (default: runs/predict/output.mp4)")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt",
                        help="Model weights (default: weights/best.pt)")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Confidence threshold (default: 0.35; lower keeps more small birds)")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Inference image size (default: 1280; on HD video it finds ~4x more small flying "
                             "birds than 640 at ~1.6x the cost, use 640 for low-res video)")
    parser.add_argument("--device", default="auto", help="auto | mps | cpu | 0 (default: auto = mps -> cuda -> cpu)")
    args = parser.parse_args()
    if not 0.0 < args.conf < 1.0:
        parser.error("--conf must be in (0, 1)")
    if not args.input.is_file():
        parser.error(f"input video not found: {args.input}")
    if not args.weights.is_file():
        parser.error(f"weights not found: {args.weights} (run `python train.py` first)")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must differ from --input")
    return args


def open_video(path: Path) -> tuple[cv2.VideoCapture, float, int, int, int]:
    """Open a video and return the capture with its fps, width, height and frame count (0 if unknown)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {path} (unsupported codec or corrupted file)")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 0:
        print(f"Warning: fps is unknown, using {DEFAULT_FPS}")
        fps = DEFAULT_FPS
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
    if width <= 0 or height <= 0:
        cap.release()
        sys.exit(f"Cannot read frame size from: {path}")
    return cap, fps, width, height, total


def draw_detections(frame: np.ndarray, boxes: np.ndarray, scores: np.ndarray, names: list[str]) -> None:
    """Draw boxes with `<class> <score>` labels and a bird counter, in place."""
    height, width = frame.shape[:2]
    scale = max(min(width, height) / 720, 0.5)
    thickness = max(round(2 * scale), 1)
    font_scale = 0.6 * scale

    for (x1, y1, x2, y2), score, name in zip(boxes.astype(int), scores, names):
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, thickness)
        label = f"{name} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = y1 - th - baseline - 4 if y1 - th - baseline - 4 >= 0 else y1  # keep the label inside the frame
        cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + baseline + 4), BOX_COLOR, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, TEXT_COLOR,
                    thickness, cv2.LINE_AA)

    counter = f"birds: {len(scores)}"
    cv2.putText(frame, counter, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255),
                thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, counter, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 0, 0),
                thickness, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    model = YOLO(str(args.weights))

    cap, fps, width, height, total = open_video(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        sys.exit(f"Cannot create output video: {args.output}")

    print(f"Input : {args.input} ({width}x{height}, {fps:.2f} fps, {total or '?'} frames)")
    print(f"Model : {args.weights} | device={device} conf={args.conf} imgsz={args.imgsz}")

    frames = detections = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            names = [result.names[int(c)] for c in result.boxes.cls.tolist()]
            draw_detections(frame, boxes, scores, names)
            writer.write(frame)

            frames += 1
            detections += len(scores)
            if frames % PROGRESS_EVERY == 0 or frames == total:
                rate = frames / (time.perf_counter() - started)
                done = f"{frames}/{total} ({100 * frames / total:.0f}%)" if total else str(frames)
                print(f"\r  frame {done} | {rate:.1f} FPS", end="", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted: the output contains the frames processed so far.")
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - started
    print()
    if frames == 0:
        sys.exit(f"No frames could be read from: {args.input}")
    print(f"Done  : {frames} frames in {elapsed:.1f} s ({frames / elapsed:.1f} FPS on {device})")
    print(f"Birds : {detections} boxes, {detections / frames:.2f} per frame on average")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
