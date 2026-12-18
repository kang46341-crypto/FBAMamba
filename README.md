# FBAMamba test set and model evaluation

This repository provides the 298 test images, their segmentation masks, the exact test split and the inference code for FBAMamba. The training pipeline and training data are outside the scope of this release.

## 1. Obtain the checkpoint

Download the source ZIP for tag `v1.0.0` from **Releases** and extract it. Download the separate asset `best_epoch_weights.pth` from the same release. Create the folder `Logs_FBAMamba` next to this README and place the checkpoint inside it. If you received the complete review archive, the checkpoint is already included.

Expected file size is 289,609,494 bytes. Run the following command from the directory containing this README to verify the SHA-256 digest.

```bash
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('Logs_FBAMamba/best_epoch_weights.pth').read_bytes()).hexdigest())"
```

Expected digest

```text
a5793642db252c5a98effa8845c9dc003fcdcae1e96d2af218a995344d61f46e
```

## 2. Set up the environment

The reference run used Windows, Python 3.9.21, PyTorch 2.7.1 with CUDA 11.8 and an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB). Use a clean environment. The included PyTorch scan implementation requires neither mamba-ssm nor a CUDA compiler.

```bash
conda create -n fbamamba-review python=3.9.21 -y
conda activate fbamamba-review
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

For a CPU-only installation, replace `cu118` with `cpu` in the installation command. CPU evaluation is slower and has not been benchmarked. The scripts use CUDA with mixed precision when available and otherwise use CPU float32.

## 3. Evaluate

Run both commands in order from the directory containing this README. The spelling of the first filename is intentional.

```bash
python main_eval_singnle.py
python boundary_iou_eval.py
```

The first command loads the checkpoint, evaluates one image at a time and writes predicted class indices to `miou_out_FBAMamba/detection-results/`. The second reads those predictions without rerunning the network. Wait for the first command to finish successfully before starting the second.

## 4. Check the results

Reference values from the 298-image test run are shown below. Small numerical differences can occur across devices and precision settings.

| Metric | Reference |
| --- | ---: |
| Mean IoU over all three classes | 94.8061% |
| Overall pixel accuracy | 99.3741% |
| Lesion IoU | 86.9687% |
| Lesion Boundary IoU at 0.5% (4 pixels) | 54.7953% |
| Lesion Boundary IoU at 2% (14 pixels) | 79.4237% |

In `miou_out_FBAMamba/`, inspect `summary.csv` for class scores and `confusion_matrix.csv` for ground-truth rows and prediction columns in class order 0, 1, 2. Overall pixel accuracy is printed in the terminal. The boundary script writes `boundary_iou_summary.csv` and `boundary_iou_per_image.csv`.

## Data and scoring

Each line of `test.txt` identifies one 512 × 512 RGB image in `image/<ID>.jpg` and one indexed mask in `label/<ID>.png`. Preserve leading zeros. RGB intensities are divided by 255. The network class order is background (0), lesion or spot (1), and leaf (2). Read mask indices directly without converting the palette to RGB.

Seven pixels in `label/025350.png` have indices 54 or 95. Both evaluations ignore these pixels. Boundary scoring also excludes their neighborhood within the respective boundary width to prevent artificial edges.

Lesion Boundary IoU uses the inner band obtained by repeated erosion with a 3 × 3 square and zero exterior padding. Each width is the rounded fraction of the image diagonal. For each IoU, the intersection and union counts are pooled over all images before division.
