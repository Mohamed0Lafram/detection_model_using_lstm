"""Step 5: train.

    python src/train.py --train data/train.npz --val data/val.npz
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from augment import drop_keypoints, jitter
from config import CLASSES, N_KPTS, SEQ_LEN
from model import BehaviorLSTM


def load(path):
    d = np.load(path)
    return d["pose"], d["vis"], d["y"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--out", default="results/best.pt")
    a = p.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    Ptr, Vtr, ytr = load(a.train)
    Pva, Vva, yva = load(a.val)
    counts = np.bincount(ytr, minlength=len(CLASSES))
    weights = torch.tensor(len(ytr) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)
    net = BehaviorLSTM(vis_dim=Vtr.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best, history = -1.0, []

    for epoch in range(1, a.epochs + 1):
        net.train()
        total = 0.0
        order = rng.permutation(len(ytr))
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            kp = Ptr[b].reshape(len(b), SEQ_LEN, N_KPTS, 3)
            kp = drop_keypoints(jitter(kp, 0.01, rng), 0.10, rng)
            out = net(torch.from_numpy(kp.reshape(len(b), SEQ_LEN, -1).astype(np.float32)),
                      torch.from_numpy(Vtr[b]))
            loss = loss_fn(out, torch.from_numpy(ytr[b]).long())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            pred = net(torch.from_numpy(Pva), torch.from_numpy(Vva)).argmax(1).numpy()
        f1 = f1_score(yva, pred, labels=range(len(CLASSES)), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": total / len(ytr), "val_macro_f1": float(f1)})
        print(history[-1])
        if f1 > best:
            best = f1
            torch.save({"model": net.state_dict(), "vis_dim": Vtr.shape[-1]}, a.out)
    with open("results/history.json", "w") as fh:
        json.dump(history, fh, indent=1)


if __name__ == "__main__":
    main()
