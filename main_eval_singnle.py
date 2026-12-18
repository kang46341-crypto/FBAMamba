import csv
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from eval_data import CLASSES, OUTPUT, PRED_DIR, ROOT, SHAPE, read_ids, read_mask, valid_pixels
from nets.FBAMamba import KANWaveMamba_UNet

WEIGHTS = ROOT / "Logs_FBAMamba" / "best_epoch_weights.pth"


@torch.inference_mode()
def evaluate():
    ids = read_ids()
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Download best_epoch_weights.pth from Releases and place it at {WEIGHTS}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(CLASSES)
    model = KANWaveMamba_UNet(in_chans=3, num_classes=n)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.to(device).eval()
    print(f"FBAMamba | {device} | {len(ids)} images")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    hist = np.zeros((n, n), dtype=np.int64)
    for key in tqdm(ids, mininterval=10):
        with Image.open(ROOT / "image" / f"{key}.jpg") as image:
            rgb = np.array(image.convert("RGB"))
        gt = read_mask(key)
        if rgb.shape[:2] != SHAPE:
            raise ValueError(f"{key} expected an RGB image of size {SHAPE}")
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()
        x = x.to(device, dtype=torch.float32) / 255
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        pred = logits[0].argmax(0).byte().cpu().numpy()
        Image.fromarray(pred).save(PRED_DIR / f"{key}.png")
        valid = valid_pixels(gt)
        hist += np.bincount(n * gt[valid] + pred[valid], minlength=n * n).reshape(n, n)

    tp = hist.diagonal()
    actual, predicted = hist.sum(1), hist.sum(0)
    iou = tp / np.maximum(actual + predicted - tp, 1)
    recall = tp / np.maximum(actual, 1)
    precision = tp / np.maximum(predicted, 1)
    dice = 2 * tp / np.maximum(actual + predicted, 1)
    for i, name in enumerate(CLASSES):
        print(f"{name}: IoU={iou[i]:.4%} Dice={dice[i]:.4%} "
              f"Precision={precision[i]:.4%} Recall={recall[i]:.4%}")
    print(f"mIoU={iou.mean():.4%} PA={tp.sum()/hist.sum():.4%}")
    with (OUTPUT / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Class", "IoU (%)", "Dice (%)", "Precision (%)", "Recall (%)"])
        writer.writerows(zip(CLASSES, iou * 100, dice * 100, precision * 100, recall * 100))
        writer.writerow(["Mean", iou.mean()*100, dice.mean()*100, precision.mean()*100, recall.mean()*100])
    np.savetxt(OUTPUT / "confusion_matrix.csv", hist, fmt="%d", delimiter=",")


if __name__ == "__main__":
    evaluate()
