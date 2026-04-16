"""
prepare_dataset.py — DeepShield Multi-Dataset Pipeline
========================================================
Merges FF-C23, DFDC, Celeb-DF, FFHQ/VGGFace2 into a unified
train/val/test folder structure ready for train.py.

Usage:
    python prepare_dataset.py --config dataset_config.json
    python prepare_dataset.py --ffc23 /data/FaceForensics++ \\
                               --dfdc  /data/DFDC \\
                               --celebdf /data/Celeb-DF \\
                               --ffhq /data/FFHQ \\
                               --output ./data

Dataset folder expectations
----------------------------
FF-C23  (video):
    /data/FaceForensics++/
    ├── manipulated_sequences/   ← fake videos (subfolders: Deepfakes, Face2Face, etc.)
    └── original_sequences/      ← real videos

DFDC    (video):
    /data/DFDC/
    ├── dfdc_train_part_*/       ← contains .mp4 files + metadata.json
    (fake/real labels come from metadata.json per folder)

Celeb-DF (video):
    /data/Celeb-DF/
    ├── Celeb-synthesis/         ← fake videos
    └── Celeb-real/              ← real videos

FFHQ    (image):
    /data/FFHQ/images1024x1024/ ← real face images (all real)

VGGFace2 (image):
    /data/VGGFace2/data/train/   ← real face images (subfolders per identity)
"""

import argparse
import json
import os
from pathlib import Path

from utils import prepare_unified_dataset

# ──────────────────────────────────────────────
# DFDC metadata parser
# ──────────────────────────────────────────────

def parse_dfdc_sources(dfdc_root: str) -> list:
    """
    DFDC stores a metadata.json per part folder.
    metadata.json maps filename → {"label": "FAKE"|"REAL", ...}
    Returns list of source dicts compatible with prepare_unified_dataset().
    """
    root = Path(dfdc_root)
    sources = []

    for part_dir in sorted(root.glob("dfdc_train_part_*")):
        meta_file = part_dir / "metadata.json"
        if not meta_file.exists():
            print(f"[DFDC] No metadata.json in {part_dir.name}, skipping")
            continue

        with open(meta_file) as f:
            metadata = json.load(f)

        # Build temporary symlink dirs (fake/ real/) per part
        fake_dir = part_dir / "_fake"
        real_dir = part_dir / "_real"
        fake_dir.mkdir(exist_ok=True)
        real_dir.mkdir(exist_ok=True)

        for fname, info in metadata.items():
            src = part_dir / fname
            if not src.exists():
                continue
            label = info.get("label", "").upper()
            dest_dir = fake_dir if label == "FAKE" else real_dir
            link = dest_dir / fname
            if not link.exists():
                try:
                    link.symlink_to(src.resolve())
                except Exception:
                    import shutil
                    shutil.copy2(str(src), str(link))

        sources.append({
            "path":  str(fake_dir),
            "label": "fake",
            "type":  "video",
            "name":  f"dfdc_{part_dir.name}_fake",
        })
        sources.append({
            "path":  str(real_dir),
            "label": "real",
            "type":  "video",
            "name":  f"dfdc_{part_dir.name}_real",
        })

    return sources

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Prepare unified deepfake detection dataset"
    )
    # Individual dataset paths
    parser.add_argument("--ffc23",   default=None, help="Path to FaceForensics++ root")
    parser.add_argument("--dfdc",    default=None, help="Path to DFDC root")
    parser.add_argument("--celebdf", default=None, help="Path to Celeb-DF root")
    parser.add_argument("--ffhq",    default=None, help="Path to FFHQ images folder")
    parser.add_argument("--vggface", default=None, help="Path to VGGFace2 train folder")

    # Or a JSON config file
    parser.add_argument("--config",  default=None,
                        help="JSON config file with 'sources' list")

    # Pipeline settings
    parser.add_argument("--output",          default="data",  help="Output directory")
    parser.add_argument("--sample-rate",     type=int,   default=15,
                        help="Frames to skip between video samples")
    parser.add_argument("--max-frames",      type=int,   default=100,
                        help="Max frames per video")
    parser.add_argument("--max-per-class",   type=int,   default=None,
                        help="Cap images per class (None=unlimited)")
    parser.add_argument("--train-ratio",     type=float, default=0.70)
    parser.add_argument("--val-ratio",       type=float, default=0.15)
    parser.add_argument("--no-face-detect",  action="store_true",
                        help="Skip face detection/cropping")
    parser.add_argument("--seed",            type=int, default=42)
    args = parser.parse_args()

    # ── Build sources list ──
    sources = []

    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        sources = cfg.get("sources", [])
        print(f"[Config] Loaded {len(sources)} sources from {args.config}")

    else:
        # FaceForensics++ (FF-C23)
        if args.ffc23:
            root = Path(args.ffc23)
            fake_root = root / "manipulated_sequences"
            real_root = root / "original_sequences"

            if fake_root.exists():
                # Each subfolder is a manipulation type (Deepfakes, Face2Face, etc.)
                for subdir in fake_root.iterdir():
                    if subdir.is_dir():
                        sources.append({
                            "path":  str(subdir),
                            "label": "fake",
                            "type":  "video",
                            "name":  f"ffc23_{subdir.name}",
                        })
            if real_root.exists():
                sources.append({
                    "path":  str(real_root),
                    "label": "real",
                    "type":  "video",
                    "name":  "ffc23_real",
                })

        # DFDC
        if args.dfdc:
            dfdc_sources = parse_dfdc_sources(args.dfdc)
            sources.extend(dfdc_sources)
            print(f"[DFDC] Parsed {len(dfdc_sources)} source entries")

        # Celeb-DF
        if args.celebdf:
            root = Path(args.celebdf)
            for fake_dir in ["Celeb-synthesis", "YouTube-real_fake"]:
                fp = root / fake_dir
                if fp.exists():
                    sources.append({
                        "path": str(fp), "label": "fake",
                        "type": "video", "name": f"celebdf_{fake_dir}",
                    })
            for real_dir in ["Celeb-real", "YouTube-real"]:
                rp = root / real_dir
                if rp.exists():
                    sources.append({
                        "path": str(rp), "label": "real",
                        "type": "video", "name": f"celebdf_{real_dir}",
                    })

        # FFHQ (real images)
        if args.ffhq:
            sources.append({
                "path":  args.ffhq,
                "label": "real",
                "type":  "image",
                "name":  "ffhq",
            })

        # VGGFace2 (real images — identity subfolders)
        if args.vggface:
            sources.append({
                "path":  args.vggface,
                "label": "real",
                "type":  "image",
                "name":  "vggface2",
            })

    if not sources:
        print("[ERROR] No dataset sources provided.")
        print("  Use --ffc23, --dfdc, --celebdf, --ffhq, --vggface")
        print("  or --config <json_file>")
        return

    print(f"\n[Pipeline] {len(sources)} source(s) configured")
    for s in sources:
        print(f"  [{s['label']:4s}] {s['name']:30s}  {s['path']}")

    # ── Run pipeline ──
    prepare_unified_dataset(
        sources=sources,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        sample_rate=args.sample_rate,
        max_frames_per_video=args.max_frames,
        max_images_per_class=args.max_per_class,
        use_face_detect=not args.no_face_detect,
        seed=args.seed,
    )

    print(f"\n✓ Dataset ready at: {args.output}")
    print(f"  Next step: python train.py --data-dir {args.output}")


if __name__ == "__main__":
    main()
