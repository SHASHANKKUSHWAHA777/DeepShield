"""
utils.py — DeepShield AI Utilities (upgraded)
===============================================
Contains:
  • build_resnet18()         — model architecture
  • load_model_safe()        — checkpoint loader
  • FaceDetector             — MTCNN → Haar Cascade fallback
  • predict_image_pil()      — single image inference
  • predict_video_file()     — video inference (frame sampling + aggregation)
  • get_device()             — best available torch device
  • Dataset pipeline helpers:
      - extract_video_frames()   — sample frames from a video file
      - prepare_unified_dataset() — merge multi-source datasets
      - build_split_structure()   — train/val/test folder split
"""

import cv2
import hashlib
import random
import shutil
import numpy as np
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

SUPPORTED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
SUPPORTED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}

# Must match ImageFolder class_to_idx (alphabetical → fake=0, real=1)
FAKE_IDX = 0
REAL_IDX = 1

INFERENCE_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────

def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Build ResNet18 binary classifier."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_model_safe(checkpoint_path: str, device: torch.device) -> nn.Module:
    """
    Load a trained checkpoint. Supports:
      • Dict checkpoint:  {'model_state_dict': ..., 'class_to_idx': ...}
      • Raw state dict
    """
    model = build_resnet18(num_classes=2, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model

# ──────────────────────────────────────────────
# Face detection  (MTCNN → Haar Cascade fallback)
# ──────────────────────────────────────────────

class FaceDetector:
    """
    Face detector with MTCNN (preferred) and OpenCV Haar Cascade fallback.

    Priority:
      1. facenet_pytorch MTCNN  (if installed)
      2. OpenCV Haar Cascade    (always available)

    Usage:
        fd = FaceDetector()
        cropped_pil = fd.crop(pil_image)
    """

    def __init__(self, device: Optional[torch.device] = None):
        self._mtcnn = None
        self._haar = None
        self._device = device or get_device()
        self._init_detector()

    def _init_detector(self):
        try:
            from facenet_pytorch import MTCNN
            self._mtcnn = MTCNN(
                keep_all=False,
                device=self._device,
                post_process=False,
                select_largest=True,
            )
            print("[FaceDetector] Using MTCNN")
        except ImportError:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)
            print("[FaceDetector] MTCNN not available — using Haar Cascade")

    def crop(self, pil_image: Image.Image, margin: float = 0.20) -> Image.Image:
        """
        Crop the largest face from a PIL image.
        Returns the original image if no face is detected.
        """
        if self._mtcnn is not None:
            return self._mtcnn_crop(pil_image, margin)
        return self._haar_crop(pil_image, margin)

    def _mtcnn_crop(self, pil_image: Image.Image, margin: float) -> Image.Image:
        try:
            boxes, _ = self._mtcnn.detect(pil_image)
            if boxes is None or len(boxes) == 0:
                return pil_image
            x1, y1, x2, y2 = boxes[0]
            w, h = x2 - x1, y2 - y1
            mx, my = int(w * margin), int(h * margin)
            x1 = max(0, int(x1) - mx)
            y1 = max(0, int(y1) - my)
            x2 = min(pil_image.width,  int(x2) + mx)
            y2 = min(pil_image.height, int(y2) + my)
            return pil_image.crop((x1, y1, x2, y2))
        except Exception:
            return pil_image

    def _haar_crop(self, pil_image: Image.Image, margin: float) -> Image.Image:
        img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) == 0:
            return pil_image
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        mx, my = int(w * margin), int(h * margin)
        x1 = max(0, x - mx);  y1 = max(0, y - my)
        x2 = min(pil_image.width, x + w + mx)
        y2 = min(pil_image.height, y + h + my)
        return pil_image.crop((x1, y1, x2, y2))


_FACE_DETECTOR: Optional[FaceDetector] = None

def get_face_detector() -> FaceDetector:
    global _FACE_DETECTOR
    if _FACE_DETECTOR is None:
        _FACE_DETECTOR = FaceDetector()
    return _FACE_DETECTOR

# ──────────────────────────────────────────────
# Image inference
# ──────────────────────────────────────────────

def predict_image_pil(
    image: Image.Image,
    model: nn.Module,
    device: torch.device,
    use_face_detect: bool = False,
    transform: T.Compose = INFERENCE_TRANSFORM,
) -> dict:
    """
    Run inference on a single PIL Image.

    Returns
    -------
    {
        'label':      'fake' | 'real',
        'fake_prob':  float,
        'real_prob':  float,
        'confidence': float,
    }
    """
    if use_face_detect:
        image = get_face_detector().crop(image)

    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    fake_prob = round(probs[FAKE_IDX].item(), 4)
    real_prob = round(probs[REAL_IDX].item(), 4)
    label = "fake" if fake_prob > real_prob else "real"

    return {
        "label":      label,
        "fake_prob":  fake_prob,
        "real_prob":  real_prob,
        "confidence": round(max(fake_prob, real_prob), 4),
    }

# ──────────────────────────────────────────────
# Video inference
# ──────────────────────────────────────────────

def extract_frames(
    video_path: str,
    sample_rate: int = 10,
    max_frames: int = 64,
) -> list:
    """
    Extract evenly-sampled frames from a video as PIL Images.

    Parameters
    ----------
    sample_rate : int
        Take 1 frame every N frames.
    max_frames  : int
        Hard cap on number of frames returned.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    frames = []
    frame_idx = 0

    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_rate == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
        frame_idx += 1

    cap.release()
    return frames


def predict_video_file(
    video_path: str,
    model: nn.Module,
    device: torch.device,
    frame_sample_rate: int = 10,
    max_frames: int = 64,
    aggregation: Literal["average", "majority"] = "average",
    use_face_detect: bool = False,
) -> dict:
    """
    Run deepfake detection on a video file.

    Returns
    -------
    {
        'label':             'fake' | 'real',
        'fake_prob':         float,
        'real_prob':         float,
        'confidence':        float,
        'frames_analyzed':   int,
        'frame_fake_probs':  list[float],
        'aggregation':       str,
    }
    """
    frames = extract_frames(
        video_path, sample_rate=frame_sample_rate, max_frames=max_frames
    )
    if not frames:
        raise ValueError(f"No frames extracted from: {video_path}")

    fake_probs = [
        predict_image_pil(f, model, device, use_face_detect)["fake_prob"]
        for f in frames
    ]
    arr = np.array(fake_probs)

    if aggregation == "average":
        agg_fake = float(arr.mean())
        agg_real = 1.0 - agg_fake
        label = "fake" if agg_fake >= 0.5 else "real"

    elif aggregation == "majority":
        votes = int((arr >= 0.5).sum())
        agg_fake = round(votes / len(arr), 4)
        agg_real = 1.0 - agg_fake
        label = "fake" if votes >= len(arr) - votes else "real"

    else:
        raise ValueError(f"Unknown aggregation: {aggregation!r}")

    return {
        "label":            label,
        "fake_prob":        round(agg_fake, 4),
        "real_prob":        round(agg_real, 4),
        "confidence":       round(max(agg_fake, agg_real), 4),
        "frames_analyzed":  len(frames),
        "frame_fake_probs": [round(p, 4) for p in fake_probs],
        "aggregation":      aggregation,
    }

# ──────────────────────────────────────────────
# Dataset pipeline helpers
# (used by prepare_dataset.py — not needed at inference time)
# ──────────────────────────────────────────────

def is_blurry(pil_image: Image.Image, threshold: float = 80.0) -> bool:
    """
    Returns True if the image Laplacian variance is below `threshold`.
    Low variance → blurry / low quality frame → skip it.
    """
    gray = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < threshold


def image_hash(pil_image: Image.Image) -> str:
    """MD5 hash of a down-sampled image for near-duplicate detection."""
    small = pil_image.resize((16, 16)).convert("L")
    return hashlib.md5(small.tobytes()).hexdigest()


def extract_video_frames(
    video_path: str,
    output_dir: str,
    sample_rate: int = 15,
    max_frames: int = 100,
    use_face_detect: bool = True,
    min_sharpness: float = 80.0,
) -> int:
    """
    Extract, quality-filter, and optionally face-crop frames from a video.
    Saves JPEG images to output_dir. Returns count of saved frames.

    Parameters
    ----------
    video_path      : str   Path to the source video.
    output_dir      : str   Destination folder for frame images.
    sample_rate     : int   Take 1 frame every N frames.
    max_frames      : int   Max frames to save per video.
    use_face_detect : bool  Crop to face region before saving.
    min_sharpness   : float Laplacian variance threshold; blurry frames skipped.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARNING] Cannot open: {video_path}")
        return 0

    stem = Path(video_path).stem
    saved = 0
    frame_idx = 0
    seen_hashes: set = set()

    detector = get_face_detector() if use_face_detect else None

    while saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_rate == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)

            # Quality filter
            if is_blurry(pil, min_sharpness):
                frame_idx += 1
                continue

            # Duplicate filter
            h = image_hash(pil)
            if h in seen_hashes:
                frame_idx += 1
                continue
            seen_hashes.add(h)

            # Face crop
            if detector is not None:
                pil = detector.crop(pil)

            save_path = out_path / f"{stem}_{frame_idx:06d}.jpg"
            pil.save(str(save_path), quality=90)
            saved += 1

        frame_idx += 1

    cap.release()
    return saved


def prepare_unified_dataset(
    sources: list,
    output_dir: str = "data_unified",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    # test_ratio is implicitly 1 - train - val
    sample_rate: int = 15,
    max_frames_per_video: int = 100,
    max_images_per_class: Optional[int] = None,
    use_face_detect: bool = True,
    seed: int = 42,
) -> None:
    """
    Build a unified train/val/test dataset from multiple source datasets.

    Each entry in `sources` is a dict:
    {
        "path":   "/datasets/FF-C23/manipulated_sequences",
        "label":  "fake",    # "fake" | "real"
        "type":   "video",   # "video" | "image"
        "name":   "ffc23",   # short tag (used in filenames)
    }

    After running, output_dir/ will contain:
        train/fake/, train/real/,
        val/fake/,   val/real/,
        test/fake/,  test/real/

    Workflow
    --------
    1. For video sources: extract frames → face crop → quality filter
    2. Collect all image paths per class
    3. Deduplicate (hash-based)
    4. Optionally cap per class (max_images_per_class)
    5. Shuffle + split into train / val / test
    6. Copy files into split folders
    """
    random.seed(seed)
    output_path = Path(output_dir)
    splits = ["train", "val", "test"]
    labels = ["fake", "real"]

    for split in splits:
        for label in labels:
            (output_path / split / label).mkdir(parents=True, exist_ok=True)

    # ── Step 1: Collect paths per class ──
    class_paths: dict = {"fake": [], "real": []}

    for src in sources:
        src_path = Path(src["path"])
        label = src["label"]
        stype = src.get("type", "image")
        name = src.get("name", src_path.stem)

        if not src_path.exists():
            print(f"[WARNING] Source not found, skipping: {src_path}")
            continue

        print(f"[Dataset] Processing source: {name} ({stype}, {label})")

        if stype == "video":
            # Find all video files
            video_files = [
                f for f in src_path.rglob("*")
                if f.suffix.lower() in SUPPORTED_VIDEO_EXT
            ]
            print(f"  Found {len(video_files)} videos")

            frames_dir = output_path / "_frames" / name / label
            for vf in video_files:
                n = extract_video_frames(
                    str(vf),
                    str(frames_dir),
                    sample_rate=sample_rate,
                    max_frames=max_frames_per_video,
                    use_face_detect=use_face_detect,
                )

            # Collect extracted frame paths
            frame_paths = list(frames_dir.glob("*.jpg"))
            class_paths[label].extend(frame_paths)
            print(f"  Extracted {len(frame_paths)} frames total")

        else:  # image source
            img_files = [
                f for f in src_path.rglob("*")
                if f.suffix.lower() in SUPPORTED_IMAGE_EXT
            ]
            print(f"  Found {len(img_files)} images")

            # Optional: face-crop image sources too
            if use_face_detect:
                detector = get_face_detector()
                cropped_dir = output_path / "_cropped" / name / label
                cropped_dir.mkdir(parents=True, exist_ok=True)
                cropped_paths = []
                for img_f in img_files:
                    try:
                        pil = Image.open(img_f).convert("RGB")
                        cropped = detector.crop(pil)
                        dest = cropped_dir / img_f.name
                        cropped.save(str(dest), quality=90)
                        cropped_paths.append(dest)
                    except Exception:
                        pass
                class_paths[label].extend(cropped_paths)
            else:
                class_paths[label].extend(img_files)

    # ── Step 2: Deduplication ──
    for label in labels:
        paths = class_paths[label]
        print(f"[Dataset] Deduplicating {label}: {len(paths)} items...")
        seen: set = set()
        unique: list = []
        for p in paths:
            try:
                h = image_hash(Image.open(p).resize((16, 16)).convert("L"))
                if h not in seen:
                    seen.add(h)
                    unique.append(p)
            except Exception:
                pass
        class_paths[label] = unique
        print(f"  After dedup: {len(unique)}")

    # ── Step 3: Balance & cap ──
    min_class = min(len(class_paths["fake"]), len(class_paths["real"]))
    if max_images_per_class:
        min_class = min(min_class, max_images_per_class)

    for label in labels:
        random.shuffle(class_paths[label])
        class_paths[label] = class_paths[label][:min_class]

    print(f"[Dataset] Balanced to {min_class} per class")

    # ── Step 4: Split & copy ──
    for label in labels:
        paths = class_paths[label]
        n = len(paths)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits_map = {
            "train": paths[:n_train],
            "val":   paths[n_train:n_train + n_val],
            "test":  paths[n_train + n_val:],
        }

        for split, files in splits_map.items():
            dest_dir = output_path / split / label
            for i, src_file in enumerate(files):
                dest = dest_dir / f"{label}_{i:06d}{src_file.suffix}"
                shutil.copy2(str(src_file), str(dest))

        print(
            f"[Dataset] {label}: train={n_train}  "
            f"val={n - n_train - (n - n_train - len(splits_map['test']))}  "
            f"test={len(splits_map['test'])}"
        )

    print(f"\n[Dataset] ✓ Unified dataset written to: {output_dir}")
    print("[Dataset] Run train.py with --data-dir pointing to this folder.")
