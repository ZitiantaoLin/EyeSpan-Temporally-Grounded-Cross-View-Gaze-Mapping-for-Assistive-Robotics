# EyeSpan: Temporally-Grounded Cross-View Gaze Mapping for Assistive Robotics

<img width="2400" height="811" alt="0385aa08-9b0a-49d0-953d-280c02d926bb" src="https://github.com/user-attachments/assets/24fcf80e-8421-491a-8e64-68a3cd8c0f6c" />

Real-time system code for **EyeSpan**, which maps a user's gaze from a head-mounted eye tracker (egocentric view) onto an external camera (exocentric view) and detects gaze fixations on objects, for assistive robotic manipulation.

This repository contains the two systems used in the user study:

| Script | Condition | Description |
|---|---|---|
| `Livewebsite.py` | EyeSpan | Full system: semantic–geometric fusion plus the temporal mechanisms (EMA smoothing, Gaussian spatial prior, saccade-triggered reset, lazy recalibration of the matching radius). |
| `controlgroup.py` | Control | Same backbone and fusion, run frame by frame: no EMA, no spatial prior, no saccade reset, and the matching radius is re-selected every frame. |

> Method-level code for the offline ablations (Section 4 of the paper) is in [`offline_eval/`](offline_eval/).

## Qualitative example

<img width="2400" height="968" alt="c6f6eaf0-4326-41e8-b881-9454606c07d2" src="https://github.com/user-attachments/assets/67c6d925-d496-4f56-a7ca-fb8fa51759d1" />

From left to right: ego view with the gaze point; geometric stream (ZeroCo); semantic stream (DINOv2); fused estimate; fused estimate after temporal grounding. The crosshair marks the predicted exo-view location.

## Hardware

- Tobii Pro Glasses 2 (scene video over RTSP, gaze via `tobiiglassesctrl`)
- Intel RealSense D455 as the exocentric camera (color stream, 1280×720 @ 15 fps)
- NVIDIA GPU (developed on an RTX 4070 Laptop GPU)
- The glasses and the PC must be on the same network. Set `TOBII_IP` in both scripts to your glasses' address.

## Installation

```bash
git clone https://github.com/ZitiantaoLin/EyeSpan-Temporally-Grounded-Cross-View-Gaze-Mapping-for-Assistive-Robotics.git
cd EyeSpan-Temporally-Grounded-Cross-View-Gaze-Mapping-for-Assistive-Robotics

# 1. Python dependencies (install PyTorch for your CUDA version first)
pip install -r requirements.txt

# 2. ZeroCo (provides the CroCo model code)
git clone https://github.com/cvlab-kaist/ZeroCo.git third_party/ZeroCo

# 3. CroCo v2 weights (ViT-L encoder, Base decoder)
mkdir -p checkpoints
wget https://download.europe.naverlabs.com/ComputerVision/CroCo/CroCo_V2_ViTLarge_BaseDecoder.pth -P checkpoints/
```

DINOv2 (`dinov2_vitb14`) is downloaded automatically through `torch.hub` on first run and cached in `.torch_cache/`.

Expected layout:

```
EyeSpan-Temporally-Grounded-Cross-View-Gaze-Mapping-for-Assistive-Robotics/
├── Livewebsite.py
├── controlgroup.py
├── requirements.txt
├── LICENSE
├── offline_eval/              # offline ablation code (see its README)
├── third_party/ZeroCo/        # step 2
└── checkpoints/
    └── CroCo_V2_ViTLarge_BaseDecoder.pth   # step 3
```

If ZeroCo or the weights are stored elsewhere, point to them with environment variables instead:

```bash
export ZEROCO_ROOT=/path/to/ZeroCo
export CROCO_WEIGHTS=/path/to/CroCo_V2_ViTLarge_BaseDecoder.pth
export TORCH_HOME=/path/to/torch_cache      # optional
```

(On Windows PowerShell: `$env:ZEROCO_ROOT="D:\path\to\ZeroCo"`.)

## Usage

```bash
python Livewebsite.py     # EyeSpan,  web interface at http://localhost:8080
python controlgroup.py    # Control,  web interface at http://localhost:8081
```

The web interface streams the exocentric view with the mapped gaze and asks the user to confirm each detected fixation. It is a visualization tool for the study; the interface text is in Chinese.

Keys in the OpenCV window (`Livewebsite.py`):

| Key | Action |
|---|---|
| `S` / `F` | start / stop video recording |
| `P` | save a snapshot |
| `H` | toggle heatmap overlay |
| `A` | toggle fixation (dwell) detection |
| `Esc` | quit |

Recordings and snapshots are saved to `recordings/` (EyeSpan) or `recordings_control/` (Control).

## Main parameters

| Parameter | Value |
|---|---|
| Input resolution | 224 × 224 |
| CroCo decoder layers used for cross-attention | 0, 1, 2, 3, 4, 5, 7, 10 |
| Fusion | `sem * (1 + 0.5 * geom)` |
| EMA factor α | 0.4 |
| Gaussian prior σ | 3.0 px (224 space) |
| Saccade threshold (cosine similarity) | 0.60 |
| Lazy recalibration | every 30 frames, k ∈ {1, 2, 3} |
| Dwell | 3.0 s, radius 22 px, ≥ 4 samples, 70 px reset, 1.5 s cooldown |

## License

The code in this repository is released under the [MIT License](LICENSE).

It builds on [ZeroCo](https://github.com/cvlab-kaist/ZeroCo) (MIT License), [CroCo](https://github.com/naver/croco) (CC BY-NC-SA 4.0) and [DINOv2](https://github.com/facebookresearch/dinov2). The CroCo model code and pretrained weights are licensed for non-commercial use only; please comply with their licenses when using this code.

## Citation

```bibtex
@article{lin2026eyespan,
  title   = {EyeSpan: Temporally-Grounded Cross-View Gaze Mapping for Assistive Robotics},
  author  = {Lin, Zitiantao and Liu, Handan and Ye, Yang},
  note    = {Under review},
  year    = {2026}
}
```
