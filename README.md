# Object Detection and Tracking in Video Streams


<p align="center">
  <img src="assets/banner.png" alt="Signals and Systems — Object Detection and Tracking" width="100%">
</p>

**Course:** Signals & Systems  
**Project:** Object Detection and Tracking in Video Streams

This repository contains the submitted Python implementation, baseline trackers, report, and LaTeX source for a video object-detection and tracking project.

## Project overview

The project combines an initial object-detection stage with tracking across subsequent video frames.

- **Detection:** pre-trained Faster R-CNN with a ResNet-50/FPN backbone (TorchVision), using COCO categories.
- **Target filtering:** the supplied implementation selects `person` and `motorcycle` by default.
- **Custom hybrid tracker:** Lucas–Kanade optical flow and selected keypoints, Kalman-filter motion prediction, and appearance-based re-identification.
- **Appearance features:** HSV color histograms, HOG descriptors, and ResNet-18 deep embeddings.
- **Baselines:** MOSSE, KCF, and CSRT implementations are included for comparison.

## Repository layout

```text
.
├── src/
│   ├── main_tracker.py
│   ├── CSRT.py
│   ├── KCF.py
│   └── MOSSE.py
├── video/
│   └── README.md
├── outputs/
│   └── .gitkeep
├── assets/
│   └── screenshots/
├── docs/
│   ├── SignalProjectReport.pdf
│   └── latex-source/
│       ├── main.tex
│       └── report figures
├── requirements.txt
└── README.md
```

## Visual results

### Custom tracker examples

![Multi-object tracking under dust occlusion](assets/screenshots/dust-occlusion.png)

![Tracking under camera rotation](assets/screenshots/camera-rotation.png)

### Reported benchmark and performance analysis

![Tracker benchmark](assets/screenshots/tracker-benchmark.png)

![Hybrid tracker performance](assets/screenshots/performance-analysis.png)

## Reported benchmark

The following values are transcribed from the submitted report's comparison table. They are the report's measurements, not a new benchmark run performed while packaging this repository.

| Tracker | Average FPS | Accuracy | Robustness (as reported) |
|---|---:|---:|---|
| MOSSE | 780.04 | 65% | Very Low |
| KCF | 416.30 | 72% | Low |
| CSRT | 90.92 | 83% | Moderate |
| Custom Hybrid Tracker | 74.61 | 92% | High (handles occlusion) |

## Requirements

- Python 3.9+
- OpenCV with the contrib tracking modules
- NumPy
- PyTorch
- TorchVision

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch/TorchVision build that matches your CUDA version. The detector and ResNet weights are loaded through TorchVision and may be downloaded on the first run.

## Input videos

The uploaded archive did **not** contain the source video files. Add the required videos to `video/` using these exact names:

| Script | Expected input |
|---|---|
| `src/main_tracker.py` | `video/person3.mp4` |
| `src/CSRT.py` | `video/input3.mp4` |
| `src/KCF.py` | `video/car1.mp4` |
| `src/MOSSE.py` | `video/car1.mp4` |

The scripts are configured to read from the repository's `video/` folder. The custom tracker writes its annotated result to `outputs/output_with_tracking.mp4`.

## Run

From the repository root:

```bash
python src/main_tracker.py
```

Run the baseline trackers separately:

```bash
python src/CSRT.py
python src/KCF.py
python src/MOSSE.py
```

The baseline scripts open a window for selecting the initial object region (ROI). Press `q` in the video window to stop tracking.

## Notes

- The original report PDF and its LaTeX source/figures are preserved under `docs/`.
- The source scripts were organized and their paths made repository-relative. The custom tracker's output directory is created automatically, and the duplicate frame write in the original loop was removed so each processed frame is written once after its FPS overlay is drawn.
- No performance claim in this README is presented as a fresh execution result. The benchmark table is quoted from the submitted report.
- Input videos were not present in the uploaded archive, so end-to-end execution could not be verified during packaging.
