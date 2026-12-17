"""Step 2: skeleton for each image, adapted to overhead fisheye views.

A pose model trained on upright people often fails on a top view where a person
appears sideways or upside down, so several rotations are tried and the most
confident result is kept.
"""
import cv2
import numpy as np
from ultralytics import YOLO

from config import CROP, N_KPTS, POSE_WEIGHTS, SKELETON

_model = None


def model():
    global _model
    if _model is None:
        _model = YOLO(POSE_WEIGHTS)
    return _model


def upright_crop(img, ann):
    """Cut out one annotated person (PMOF rotated box) and straighten it."""
    x, y, w, h = ann["bbox"]
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * 1.15
    M = cv2.getRotationMatrix2D((cx, cy), ann["attributes"]["rotation"], CROP / side)
    M[:, 2] += (CROP / 2 - cx, CROP / 2 - cy)
    return cv2.warpAffine(img, M, (CROP, CROP))


def pose_crop(crop):
    """Return (keypoints[17,3] in [0,1], crop actually used). Tries 0 and 180 degrees."""
    best_score, best_kp, best_img = -1.0, np.zeros((N_KPTS, 3), np.float32), crop
    for img in (crop, cv2.rotate(crop, cv2.ROTATE_180)):
        r = model()(img, verbose=False, conf=0.1)[0]
        if len(r.boxes) == 0:
            continue
        i = int(r.boxes.conf.argmax())
        kp = r.keypoints.data[i].cpu().numpy().astype(np.float32)
        score = float(r.boxes.conf[i]) * float(kp[:, 2].mean())
        if score > best_score:
            kp[:, 0] /= img.shape[1]
            kp[:, 1] /= img.shape[0]
            best_score, best_kp, best_img = score, kp, img
    return best_kp, best_img


def _iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def pose_full_frame(img, conf=0.3):
    """Detect every person in a raw frame using 4 rotations + non-max suppression."""
    h, w = img.shape[:2]
    rotations = [
        (None, lambda x, y: (x, y)),
        (cv2.ROTATE_90_CLOCKWISE, lambda x, y: (y, h - 1 - x)),
        (cv2.ROTATE_180, lambda x, y: (w - 1 - x, h - 1 - y)),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda x, y: (w - 1 - y, x)),
    ]
    found = []
    for code, back in rotations:
        view = img if code is None else cv2.rotate(img, code)
        r = model()(view, verbose=False, conf=conf)[0]
        for i in range(len(r.boxes)):
            kp = r.keypoints.data[i].cpu().numpy().copy()
            kp[:, 0], kp[:, 1] = back(kp[:, 0].copy(), kp[:, 1].copy())
            bx = r.boxes.xyxy[i].cpu().numpy()
            xs, ys = back(bx[[0, 2]].copy(), bx[[1, 3]].copy())
            box = np.array([min(xs), min(ys), max(xs), max(ys)], np.float32)
            found.append((float(r.boxes.conf[i]), box, kp))
    keep = []
    for c, box, kp in sorted(found, key=lambda t: -t[0]):
        if all(_iou(box, k[1]) < 0.45 for k in keep):
            keep.append((c, box, kp))
    return keep


def draw_skeleton(img, kp, min_conf=0.35, scale=1.0):
    """kp in pixel coordinates."""
    out = img.copy()
    t = max(1, int(round(3 * scale)))
    for a, b in SKELETON:
        if kp[a, 2] > min_conf and kp[b, 2] > min_conf:
            cv2.line(out, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])),
                     (0, 230, 255), t, cv2.LINE_AA)
    for x, y, c in kp:
        if c > min_conf:
            cv2.circle(out, (int(x), int(y)), t + 1, (255, 60, 200), -1, cv2.LINE_AA)
    return out
