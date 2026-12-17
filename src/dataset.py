"""Step 4: build temporal sequences per tracked person from PMOF annotations.

Expected layout:  root/images/<rec>/<image_id>.jpg
                  root/annotations/<rec>_annotations.json   (COCO format)

    python src/dataset.py --root data/PMOF --records rec1 rec2 --out data/train.npz --flip
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from augment import flip_image
from config import CLASSES, SEQ_LEN, STRIDE
from skeletons import model, pose_crop, upright_crop


def visual_features(crop):
    """Appearance vector from the pose network's backbone."""
    return model().embed(crop, verbose=False)[0].cpu().numpy().astype(np.float32)


def read_tracks(root, rec):
    coco = json.loads((root / "annotations" / f"{rec}_annotations.json").read_text())
    person_ids = {c["id"] for c in coco["categories"] if c["name"] == "person"}
    images = {i["id"]: i["file_name"] for i in coco["images"]}
    tracks = defaultdict(list)
    for a in coco["annotations"]:
        if a["category_id"] in person_ids and a["attributes"].get("action") in CLASSES:
            tracks[a["attributes"]["track_id"]].append((images[a["image_id"]], a))
    for t in tracks.values():
        t.sort(key=lambda x: x[0])
    return tracks


def features_for(crop):
    kp, used = pose_crop(crop)
    return kp.reshape(-1), visual_features(used)


def build(root, records, flip=False):
    root = Path(root)
    P, V, Y = [], [], []
    for rec in records:
        for track in read_tracks(root, rec).values():
            variants = [[], []] if flip else [[]]
            labels = []
            for name, ann in track:
                img = cv2.imread(str(root / "images" / rec / Path(name).name))
                if img is None:
                    raise SystemExit(f"Missing image {name} in {rec}")
                crop = upright_crop(img, ann)
                variants[0].append(features_for(crop))
                if flip:
                    variants[1].append(features_for(flip_image(crop)))
                labels.append(CLASSES.index(ann["attributes"]["action"]))
            for feats in variants:
                for s in range(0, len(feats) - SEQ_LEN + 1, STRIDE):
                    window = feats[s:s + SEQ_LEN]
                    P.append(np.stack([f[0] for f in window]))
                    V.append(np.stack([f[1] for f in window]))
                    Y.append(labels[s + SEQ_LEN - 1])
    if not Y:
        raise SystemExit("No sequences built: check the records and annotations.")
    return np.stack(P), np.stack(V), np.array(Y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--flip", action="store_true", help="add mirrored images (train only)")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    pose, vis, y = build(a.root, a.records, a.flip)
    np.savez_compressed(a.out, pose=pose, vis=vis, y=y)
    print("sequences:", len(y), "per class:", np.bincount(y, minlength=len(CLASSES)).tolist())
