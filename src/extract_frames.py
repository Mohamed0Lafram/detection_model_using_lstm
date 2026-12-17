"""Step 1: split a video into individual frames.

    python src/extract_frames.py video.mp4 data/frames --fps 10
"""
import argparse
from pathlib import Path

import cv2


def extract(video, out_dir, fps=10.0):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    step = max(cap.get(cv2.CAP_PROP_FPS) / fps, 1.0)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i, saved, next_at = 0, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= next_at:
            saved += 1
            cv2.imwrite(str(out / f"{Path(video).stem}_{saved:06d}.jpg"), frame)
            next_at += step
        i += 1
    return saved


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("out_dir")
    p.add_argument("--fps", type=float, default=10.0)
    a = p.parse_args()
    print(extract(a.video, a.out_dir, a.fps), "frames written")
