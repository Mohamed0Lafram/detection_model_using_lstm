"""Step 4: build temporal sequences per tracked person from PMOF annotations.

Expected layout:  root/images/<rec>/<image_id>.jpg
                  root/annotations/<rec>_annotations.json   (COCO format)

    python src/dataset.py --root data/PMOF --records rec1 rec2 --out data/train.npz --flip
    python src/dataset.py --repo --records rec1 rec2 --out data/train.npz --flip
"""
import argparse
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from augment import flip_image
from config import CLASSES, SEQ_LEN, STRIDE
from skeletons import model, pose_crop, upright_crop


HF_REPO = "swermuth/PMOF"
ACTION_ALIASES = {
    "seated on the ground": "seated_ground",
}


def _record_zip(record):
    """Map a recN record name to its PMOF Hugging Face image archive."""
    number = int(record.removeprefix("rec"))
    ranges = [(0, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30)]
    for start, end in ranges:
        if start <= number <= end:
            return f"PMOF_rec{start}_rec{end}.zip"
    raise SystemExit(f"Unknown PMOF record: {record}")


def download_pmof(records, repo=HF_REPO, cache_dir="data/PMOF", token=None):
    """Download and unpack only the PMOF archives needed for selected records.

    The user must accept the PMOF dataset access conditions and authenticate,
    for example with `huggingface-cli login`, before downloading the gated data.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit("Install huggingface-hub: pip install huggingface-hub")

    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / ".extracted"
    extracted.mkdir(parents=True, exist_ok=True)

    filenames = ["PMOF_json_annotations.zip"]
    filenames.extend(sorted({_record_zip(rec) for rec in records}))

    for filename in filenames:
        print(f"Downloading {filename}...")
        archive = hf_hub_download(
            repo_id=repo,
            repo_type="dataset",
            filename=filename,
            cache_dir=str(root / ".hf-cache"),
            token=token,
        )
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)

    annotation_dir = root / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    for source in extracted.rglob("*_annotations.json"):
        shutil.copy2(source, annotation_dir / source.name)

    image_root = root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    for rec in records:
        destination = image_root / rec
        destination.mkdir(parents=True, exist_ok=True)
        found = 0
        for candidate in extracted.rglob(rec):
            if not candidate.is_dir():
                continue
            for source in candidate.rglob("*"):
                if source.is_file() and source.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    shutil.copy2(source, destination / source.name)
                    found += 1
        if found == 0:
            raise SystemExit(
                f"Could not find images for {rec} after unpacking PMOF. "
                "Check the archive layout or run with --root for a local download."
            )

    missing_annotations = [rec for rec in records
                           if not (annotation_dir / f"{rec}_annotations.json").exists()]
    if missing_annotations:
        raise SystemExit("Missing PMOF annotation JSON for: " + ", ".join(missing_annotations))

    print(f"PMOF ready at {root}")
    return root


def visual_features(crop):
    """Appearance vector from the pose network's backbone."""
    return model().embed(crop, verbose=False)[0].cpu().numpy().astype(np.float32)


def read_tracks(root, rec):
    coco = json.loads((root / "annotations" / f"{rec}_annotations.json").read_text())
    person_ids = {c["id"] for c in coco["categories"] if c["name"] == "person"}
    images = {i["id"]: i["file_name"] for i in coco["images"]}
    tracks = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation["category_id"] not in person_ids:
            continue
        attributes = annotation.get("attributes") or {}
        action = ACTION_ALIASES.get(attributes.get("action"), attributes.get("action"))
        if action not in CLASSES:
            continue
        attributes = dict(attributes)
        attributes["action"] = action
        annotation = dict(annotation, attributes=attributes)
        tracks[attributes["track_id"]].append((images[annotation["image_id"]], annotation))
    for track in tracks.values():
        track.sort(key=lambda item: _natural_frame_key(item[0]))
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
    p = argparse.ArgumentParser(description="Build PMOF temporal sequences")
    p.add_argument("--root", help="local PMOF dataset directory")
    p.add_argument("--repo", "--hub", dest="repo", nargs="?", const=HF_REPO, default=None,
                   help="download from a Hugging Face dataset repo (default: swermuth/PMOF)")
    p.add_argument("--cache-dir", default="data/PMOF",
                   help="download/extraction directory used with --repo")
    p.add_argument("--hf-token", default=None,
                   help="Hugging Face token (or use a logged-in huggingface-cli session)")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--flip", action="store_true", help="add mirrored images (train only)")
    a = p.parse_args()

    if a.repo:
        root = download_pmof(
            a.records,
            repo=a.repo if a.repo != "" else HF_REPO,
            cache_dir=a.cache_dir,
            token=a.hf_token,
        )
    elif a.root:
        root = Path(a.root)
    else:
        p.error("provide --root for a local PMOF copy or --repo/--hub for Hugging Face")

    torch.set_grad_enabled(False)
    pose, vis, y = build(root, a.records, a.flip)
    np.savez_compressed(a.out, pose=pose, vis=vis, y=y)
    print("sequences:", len(y), "per class:", np.bincount(y, minlength=len(CLASSES)).tolist())
