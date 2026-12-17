"""Step 6: classification metrics and robustness to missing / noisy keypoints.

    python src/evaluate.py --data data/val.npz --ckpt results/best.pt
"""
import argparse

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from augment import drop_keypoints, jitter
from config import CLASSES, N_KPTS, SEQ_LEN
from model import BehaviorLSTM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    a = p.parse_args()
    d = np.load(a.data)
    pose, vis, y = d["pose"], d["vis"], d["y"]
    ck = torch.load(a.ckpt, weights_only=True)
    net = BehaviorLSTM(vis_dim=ck["vis_dim"])
    net.load_state_dict(ck["model"])
    net.eval()

    def predict(kp):
        x = torch.from_numpy(kp.reshape(len(y), SEQ_LEN, -1).astype(np.float32))
        with torch.no_grad():
            return net(x, torch.from_numpy(vis)).argmax(1).numpy()

    kp = pose.reshape(len(y), SEQ_LEN, N_KPTS, 3)
    pred = predict(kp)
    labels = list(range(len(CLASSES)))
    print(classification_report(y, pred, labels=labels, target_names=CLASSES, zero_division=0))
    print(confusion_matrix(y, pred, labels=labels))
    rng = np.random.default_rng(0)
    for name, fn, levels in (("missing", drop_keypoints, [0, .1, .2, .3, .4, .5]),
                             ("noise", jitter, [0, .01, .02, .04, .08])):
        for v in levels:
            f1 = f1_score(y, predict(fn(kp, v, rng)), labels=labels, average="macro", zero_division=0)
            print(f"{name}={v:.2f}  macro-F1={f1:.3f}")


if __name__ == "__main__":
    main()
