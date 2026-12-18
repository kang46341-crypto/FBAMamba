"""Test split and mask validation."""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "miou_out_FBAMamba"
PRED_DIR = OUTPUT / "detection-results"
CLASSES = ["background", "spot", "leaf"]
SHAPE = (512, 512)


def read_ids():
    ids = (ROOT / "test.txt").read_text(encoding="utf-8-sig").split()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty test list or duplicate IDs")
    if any(Path(key).name != key or Path(key).suffix or key in (".", "..") for key in ids):
        raise ValueError("Use one filename stem per line in test.txt")
    return ids


def read_mask(key, *, prediction=False):
    directory = PRED_DIR if prediction else ROOT / "label"
    path = directory / f"{key}.png"
    with Image.open(path) as image:
        mask = np.array(image)
    if mask.shape != SHAPE or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"{path} expected a single-channel integer mask of size {SHAPE}")
    if prediction and (mask.max() >= len(CLASSES) or mask.min() < 0):
        raise ValueError(f"{path} invalid predicted class")
    return mask


def valid_pixels(mask):
    return (mask >= 0) & (mask < len(CLASSES))
