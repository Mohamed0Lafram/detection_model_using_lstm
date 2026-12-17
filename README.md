# Fisheye Pedestrian Behavior Recognition

Classify a person's posture (seated, seated on the ground, standing, lying) from
overhead fisheye video, using an LSTM over skeleton and visual-feature sequences.
PMOF records passengers inside a vehicle, so "pedestrian" is meant loosely here.

## What is real and what is not

| Part | Status |
|---|---|
| Images (`figures/real_*`) | Real PMOF frames |
| Frame extraction and skeletons | Really computed with this code |
| Augmentation examples | Really applied |
| Pipeline code | Smoke-tested on a tiny throwaway set, never trained on PMOF |
| Metrics, curves, confusion matrix (`figures/training_curves.png`, `figures/confusion_matrix.png`, `results/example_results.json`) | **Invented** |
| Predicted labels on sample images | **Invented** |

## Pipeline

1. `extract_frames.py` splits each video into images.
2. `skeletons.py` finds 17 keypoints per person, trying rotations for the top view.
3. `augment.py` mirrors images and adds noisy or missing keypoints.
4. `dataset.py` builds 16-frame sequences per tracked person.
5. `train.py` trains a 2-layer LSTM (128 units) with class-weighted loss.
6. `evaluate.py` reports precision, recall, F1, confusion matrix and robustness.

## Run it for real

Get PMOF from https://huggingface.co/datasets/swermuth/PMOF and place it as
`data/PMOF/images/<rec>/` and `data/PMOF/annotations/<rec>_annotations.json`.
Use the authors' split: 25 recordings for training, 5 for validation. Replace the
record names below with the full lists.

```bash
pip install -r requirements.txt
python src/dataset.py --root data/PMOF --records rec1 rec2 --out data/train.npz --flip
python src/dataset.py --root data/PMOF --records rec30 --out data/val.npz
python src/train.py --train data/train.npz --val data/val.npz
python src/evaluate.py --data data/val.npz --ckpt results/best.pt
```

Frames from a plain video: `python src/extract_frames.py video.mp4 data/frames`.

## Credits

Images: PMOF dataset, S. K. Wermuth et al., AVSS 2026, arXiv:2606.13910,
https://swermuth.github.io/pmof/ . Dataset licensed CC BY 4.0; the project page
is CC BY-SA 4.0. Frames were taken from the page's teaser video (it already shows
annotation boxes) and modified here: resized, mirrored, skeletons and captions added.
Pose model: Ultralytics YOLO11 (AGPL-3.0).
