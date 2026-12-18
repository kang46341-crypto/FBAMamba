"""Aggregate lesion IoU and Boundary IoU across the test split."""
import csv
from collections import Counter

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from eval_data import OUTPUT, PRED_DIR, SHAPE, read_ids, read_mask, valid_pixels

SPOT_ID = 1
KERNEL = np.ones((3, 3), dtype=bool)
WIDTHS = {tag: max(1, round(ratio * np.hypot(*SHAPE)))
          for tag, ratio in (("0.5%", 0.005), ("2%", 0.02))}


def boundary(mask, width):
    return mask & ~binary_erosion(mask, structure=KERNEL, iterations=width)


def score_pair(gt, pred):
    valid = valid_pixels(gt)
    g = (gt == SPOT_ID) & valid
    p = (pred == SPOT_ID) & valid
    counts = {
        "lesion_inter": np.count_nonzero(g & p),
        "lesion_union": np.count_nonzero(g | p),
        "ignored_pixels": np.count_nonzero(~valid),
    }
    for tag, width in WIDTHS.items():
        gb, pb = boundary(g, width), boundary(p, width)
        # Exclude artificial boundaries around ignored pixels.
        eligible = valid
        if counts["ignored_pixels"]:
            eligible = ~binary_dilation(~valid, structure=KERNEL, iterations=width)
        counts[f"inter@{tag}"] = np.count_nonzero(gb & pb & eligible)
        counts[f"union@{tag}"] = np.count_nonzero((gb | pb) & eligible)
    return counts


def percent(inter, union):
    return 100 * inter / union if union else float("nan")


def metrics(counts):
    scores = {"Lesion IoU (%)": percent(counts["lesion_inter"], counts["lesion_union"])}
    for tag in WIDTHS:
        scores[f"BIoU@{tag} (%)"] = percent(counts[f"inter@{tag}"], counts[f"union@{tag}"])
    return scores


def write_csv(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    ids = read_ids()
    missing = [key for key in ids if not (PRED_DIR / f"{key}.png").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} predictions. Run main_eval_singnle.py first.")
    totals = Counter()
    rows = []
    for key in ids:
        counts = score_pair(read_mask(key), read_mask(key, prediction=True))
        totals.update(counts)
        rows.append({"Model": "FBAMamba", "Image_ID": key, **counts, **metrics(counts)})
    scores = metrics(totals)
    widths = {f"d@{tag} (px)": width for tag, width in WIDTHS.items()}
    summary = {"Model": "FBAMamba", "N_images": len(ids), **scores, **widths, **totals}
    write_csv("boundary_iou_summary.csv", [summary])
    write_csv("boundary_iou_per_image.csv", rows)
    print(f"FBAMamba | {len(ids)} images | ignored pixels: {totals['ignored_pixels']}")
    for name, value in scores.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    evaluate()
