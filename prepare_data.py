"""Prepare a single-class `bird` YOLO dataset from Pascal VOC 2007.

Steps:
  1. Download VOC2007 trainval + test archives (GitHub mirror by Ultralytics) and extract them.
  2. Collect every image that contains at least one `bird` object (trainval + test pooled).
  3. Convert VOC XML boxes to YOLO format: `0 cx cy w h`, normalised to [0, 1].
     Boxes marked `difficult=1` are kept: they are mostly small/occluded birds,
     which is exactly what shows up in real videos.
  4. Add a share of negative images (no birds) with empty label files to reduce false positives.
  5. Split train/val with a fixed seed and write `data/bird.yaml`.
  6. Print dataset statistics and save a few preview images with drawn boxes.

Usage:
    python prepare_data.py                       # defaults
    python prepare_data.py --neg-ratio 0.15 --val-ratio 0.2 --seed 42
"""

from __future__ import annotations

import argparse
import random
import shutil
import ssl
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2

VOC_URLS: tuple[str, ...] = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtrainval_06-Nov-2007.zip",
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtest_06-Nov-2007.zip",
)
TARGET_CLASS = "bird"
SPLITS: tuple[str, ...] = ("train", "val")


@dataclass
class Box:
    """Bounding box in YOLO format (normalised centre x/y, width, height)."""

    cx: float
    cy: float
    w: float
    h: float
    difficult: bool


@dataclass
class Sample:
    image_path: Path
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)

    @property
    def is_negative(self) -> bool:
        return not self.boxes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a YOLO `bird` dataset from Pascal VOC 2007.")
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets"),
                        help="Where VOC archives are downloaded and extracted (default: datasets)")
    parser.add_argument("--out-dir", type=Path, default=Path("data"),
                        help="Output directory for the YOLO dataset and bird.yaml (default: data)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation share (default: 0.2)")
    parser.add_argument("--neg-ratio", type=float, default=0.12,
                        help="Negatives (no birds) as a share of the final dataset (default: 0.12)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and splitting")
    parser.add_argument("--drop-difficult", action="store_true",
                        help="Drop boxes marked difficult=1 (kept by default)")
    parser.add_argument("--previews", type=int, default=8,
                        help="Number of preview images with drawn boxes (default: 8, 0 to disable)")
    args = parser.parse_args()
    if not 0.0 < args.val_ratio < 1.0:
        parser.error("--val-ratio must be in (0, 1)")
    if not 0.0 <= args.neg_ratio < 1.0:
        parser.error("--neg-ratio must be in [0, 1)")
    return args


# --------------------------------------------------------------------------- download


def _ssl_context() -> ssl.SSLContext:
    """Default SSL context extended with the certifi CA bundle.

    Python from python.org on macOS does not use the system keychain, so plain urllib fails with
    CERTIFICATE_VERIFY_FAILED. certifi comes with ultralytics (via requests). System CAs are kept
    as well, so corporate/proxy certificates and SSL_CERT_FILE keep working.
    """
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        return context
    context.load_verify_locations(cafile=certifi.where())
    return context


def download(url: str, dest: Path) -> None:
    """Stream `url` to `dest`, printing progress."""
    with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as resp, dest.open("wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write(f"\r    {done / 2**20:7.1f} / {total / 2**20:.1f} MB ({done * 100 / total:5.1f}%)")
                sys.stdout.flush()


def download_and_extract(urls: tuple[str, ...], raw_dir: Path) -> Path:
    """Download archives (skipped if present) and extract them. Returns the VOC2007 root."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for url in urls:
        archive = raw_dir / url.rsplit("/", 1)[-1]
        marker = raw_dir / f".{archive.stem}.extracted"
        if marker.exists():
            print(f"[skip] {archive.name} already extracted")
            continue
        if not archive.exists():
            print(f"[download] {url}")
            tmp = archive.with_suffix(".part")
            try:
                download(url, tmp)
            except Exception as exc:  # network errors, HTTP errors
                tmp.unlink(missing_ok=True)
                raise SystemExit(f"\nDownload failed for {url}: {exc}") from exc
            print()
            tmp.rename(archive)
        print(f"[extract] {archive.name}")
        try:
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(raw_dir)
        except zipfile.BadZipFile as exc:
            raise SystemExit(f"Corrupted archive {archive}, delete it and rerun: {exc}") from exc
        marker.touch()

    candidates = list(raw_dir.glob("**/VOC2007/Annotations"))
    if not candidates:
        raise SystemExit(f"VOC2007/Annotations not found under {raw_dir}")
    return candidates[0].parent


# --------------------------------------------------------------------------- parsing


def parse_annotation(xml_path: Path, voc_root: Path, keep_difficult: bool) -> tuple[Sample, bool]:
    """Parse one VOC XML. Returns the sample (bird boxes only) and whether the image had any bird."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))
    sample = Sample(voc_root / "JPEGImages" / root.findtext("filename"), width, height)

    has_bird = False
    for obj in root.iter("object"):
        if obj.findtext("name", "").strip() != TARGET_CLASS:
            continue
        has_bird = True
        difficult = obj.findtext("difficult", "0").strip() == "1"
        if difficult and not keep_difficult:
            continue
        bb = obj.find("bndbox")
        # VOC coordinates are 1-based inclusive pixels.
        x1 = max(float(bb.findtext("xmin")) - 1, 0.0)
        y1 = max(float(bb.findtext("ymin")) - 1, 0.0)
        x2 = min(float(bb.findtext("xmax")), width)
        y2 = min(float(bb.findtext("ymax")), height)
        if x2 <= x1 or y2 <= y1:
            continue
        sample.boxes.append(Box(
            cx=(x1 + x2) / 2 / width,
            cy=(y1 + y2) / 2 / height,
            w=(x2 - x1) / width,
            h=(y2 - y1) / height,
            difficult=difficult,
        ))
    return sample, has_bird


def collect_samples(voc_root: Path, keep_difficult: bool) -> tuple[list[Sample], list[Sample]]:
    positives: list[Sample] = []
    negatives: list[Sample] = []
    for xml_path in sorted((voc_root / "Annotations").glob("*.xml")):
        sample, has_bird = parse_annotation(xml_path, voc_root, keep_difficult)
        if not sample.image_path.exists():
            continue
        if sample.boxes:
            positives.append(sample)
        elif not has_bird:  # images whose only birds were dropped are not clean negatives
            negatives.append(sample)
    return positives, negatives


# --------------------------------------------------------------------------- writing


def box_count_bucket(sample: Sample) -> int:
    """Stratum by number of birds: 0, 1, 2-3, 4-9, 10+ (flocks)."""
    n = len(sample.boxes)
    for bucket, upper in enumerate((0, 1, 3, 9)):
        if n <= upper:
            return bucket
    return 4


def split(samples: list[Sample], val_ratio: float, rng: random.Random) -> dict[str, list[Sample]]:
    """Train/val split stratified by bird count, so flock images (rare, many small birds) reach val too."""
    result: dict[str, list[Sample]] = {"train": [], "val": []}
    strata: dict[int, list[Sample]] = {}
    for s in samples:
        strata.setdefault(box_count_bucket(s), []).append(s)
    for key in sorted(strata):
        group = strata[key]
        rng.shuffle(group)
        n_val = round(len(group) * val_ratio)
        result["val"] += group[:n_val]
        result["train"] += group[n_val:]
    return result


def write_split(name: str, samples: list[Sample], out_dir: Path) -> None:
    img_dir = out_dir / "images" / name
    lbl_dir = out_dir / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for s in samples:
        shutil.copy2(s.image_path, img_dir / s.image_path.name)
        lines = [f"0 {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in s.boxes]
        (lbl_dir / f"{s.image_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def write_yaml(out_dir: Path) -> Path:
    # No `path:` key on purpose: Ultralytics then resolves train/val relative to this file's folder,
    # so the dataset works from any working directory and on any machine.
    yaml_path = out_dir / "bird.yaml"
    yaml_path.write_text(
        "# Generated by prepare_data.py: Pascal VOC 2007, single class `bird`\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "names:\n"
        "  0: bird\n"
    )
    return yaml_path


# --------------------------------------------------------------------------- stats & previews


def print_stats(splits: dict[str, list[Sample]]) -> None:
    header = f"{'split':<6} {'images':>7} {'with birds':>11} {'negatives':>10} {'boxes':>7} {'difficult':>10} {'small<32px':>11}"
    print("\n" + header)
    print("-" * len(header))
    totals = [0] * 6
    for name in SPLITS:
        samples = splits[name]
        boxes = [(b, s) for s in samples for b in s.boxes]
        small = sum(1 for b, s in boxes if (b.w * s.width) * (b.h * s.height) < 32 * 32)
        row = [
            len(samples),
            sum(not s.is_negative for s in samples),
            sum(s.is_negative for s in samples),
            len(boxes),
            sum(b.difficult for b, _ in boxes),
            small,
        ]
        totals = [t + r for t, r in zip(totals, row)]
        print(f"{name:<6} {row[0]:>7} {row[1]:>11} {row[2]:>10} {row[3]:>7} {row[4]:>10} {row[5]:>11}")
    print("-" * len(header))
    print(f"{'total':<6} {totals[0]:>7} {totals[1]:>11} {totals[2]:>10} {totals[3]:>7} {totals[4]:>10} {totals[5]:>11}")

    all_boxes = [b for name in SPLITS for s in splits[name] for b in s.boxes]
    if all_boxes:
        areas = sorted(b.w * b.h for b in all_boxes)
        median = areas[len(areas) // 2]
        print(f"\nBox area (share of image): median {median:.3f}, "
              f"<1%: {sum(a < 0.01 for a in areas)}, >50%: {sum(a > 0.5 for a in areas)}")


def save_previews(splits: dict[str, list[Sample]], out_dir: Path, count: int, rng: random.Random) -> Path:
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    pool = [s for s in splits["train"] if not s.is_negative]
    for i, s in enumerate(rng.sample(pool, min(count, len(pool)))):
        img = cv2.imread(str(out_dir / "images" / "train" / s.image_path.name))
        h, w = img.shape[:2]
        for b in s.boxes:
            x1, y1 = int((b.cx - b.w / 2) * w), int((b.cy - b.h / 2) * h)
            x2, y2 = int((b.cx + b.w / 2) * w), int((b.cy + b.h / 2) * h)
            color = (0, 165, 255) if b.difficult else (0, 220, 0)  # orange = difficult
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = "bird (difficult)" if b.difficult else "bird"
            cv2.putText(img, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(preview_dir / f"{i:02d}_{s.image_path.name}"), img)
    return preview_dir


# --------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    voc_root = download_and_extract(VOC_URLS, args.raw_dir)
    positives, negatives = collect_samples(voc_root, keep_difficult=not args.drop_difficult)
    if not positives:
        raise SystemExit("No bird images found, check the VOC extraction")

    # neg / (pos + neg) = neg_ratio  ->  neg = pos * r / (1 - r)
    n_neg = min(round(len(positives) * args.neg_ratio / (1 - args.neg_ratio)), len(negatives))
    negatives = rng.sample(negatives, n_neg)

    # Split positives and negatives separately so both splits keep the same negative share.
    pos_split = split(positives, args.val_ratio, rng)
    neg_split = split(negatives, args.val_ratio, rng)
    splits = {name: sorted(pos_split[name] + neg_split[name], key=lambda s: s.image_path.name) for name in SPLITS}

    # Rebuild generated folders from scratch so reruns with other params leave no stale files
    # (this also removes Ultralytics' labels/*.cache).
    for sub in ("images", "labels", "previews"):
        shutil.rmtree(args.out_dir / sub, ignore_errors=True)
    for name in SPLITS:
        write_split(name, splits[name], args.out_dir)
    yaml_path = write_yaml(args.out_dir)

    print_stats(splits)
    print(f"\nDataset config: {yaml_path}")
    if args.previews > 0:
        print(f"Previews:       {save_previews(splits, args.out_dir, args.previews, rng)}")


if __name__ == "__main__":
    main()
