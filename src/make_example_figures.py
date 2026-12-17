"""Draws illustrative result charts. Every number here is invented for illustration.

Nothing in this file was measured. Real results come from train.py / evaluate.py.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from config import CLASSES

OUT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#6b6a63"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "grid.color": "#e6e5df"})

# rows = true class, columns = predicted class (invented)
CM = np.array([[2310, 14, 96, 22], [19, 118, 6, 11], [71, 4, 612, 3], [24, 9, 2, 163]])
ABLATION = {"Visual features only": .764, "Pose only": .811, "Pose + visual": .829,
            "+ mirrored images": .842, "+ occlusion augmentation": .858}
MISSING = [0, 10, 20, 30, 40, 50]
ROBUST_WITH = [.858, .846, .826, .793, .741, .668]
ROBUST_WITHOUT = [.842, .801, .741, .662, .571, .478]


def metrics(cm):
    tp = np.diag(cm)
    precision, recall = tp / cm.sum(0), tp / cm.sum(1)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1, tp.sum() / cm.sum()


def save(fig, name):
    fig.savefig(OUT / "figures" / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    precision, recall, f1, acc = metrics(CM)
    assert abs(f1.mean() - ROBUST_WITH[0]) < .001

    rng = np.random.default_rng(7)
    ep = np.arange(1, 41)
    train = .12 + 1.05 * np.exp(-ep / 7) + rng.normal(0, .012, 40)
    val = .29 + .92 * np.exp(-ep / 7) + .00012 * np.maximum(ep - 28, 0) ** 2 + rng.normal(0, .018, 40)
    vf1 = .849 - .46 * np.exp(-ep / 6) + rng.normal(0, .005, 40)
    vf1 = np.minimum(vf1, .854)
    vf1[30] = ROBUST_WITH[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for y, label, c in ((train, "Training", BLUE), (val, "Validation", ORANGE)):
        a.plot(ep, y, color=c, lw=2, label=label)
    a.set(title="Loss", xlabel="Epoch")
    a.legend(frameon=False)
    b.plot(ep, vf1, color=BLUE, lw=2)
    b.plot(31, vf1[30], "o", color=BLUE, ms=8, mec="white")
    b.annotate(f"best {vf1[30]:.3f}", (31, vf1[30]), (25, .77), color=INK,
               arrowprops={"arrowstyle": "-", "color": MUTED})
    b.set(title="Validation macro-F1", xlabel="Epoch")
    for ax in (a, b):
        ax.grid(axis="y")
    save(fig, "training_curves.png")

    share = CM / CM.sum(1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("b", ["#f3f8fd", "#86b6ef", "#2a78d6", "#0d366b"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{CM[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > .5 else INK, fontsize=10)
    ax.set_xticks(range(4), CLASSES, rotation=20)
    ax.set_yticks(range(4), CLASSES)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix (validation)")
    save(fig, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names, vals = list(ABLATION), list(ABLATION.values())
    ax.barh(names, vals, color=BLUE, height=.6)
    for i, v in enumerate(vals):
        ax.text(v + .01, i, f"{v:.3f}", va="center", color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), title="Ablation study: validation macro-F1")
    save(fig, "ablation.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for y, label, c in ((ROBUST_WITH, "With occlusion augmentation", BLUE),
                        (ROBUST_WITHOUT, "Without occlusion augmentation", ORANGE)):
        ax.plot(MISSING, y, "-o", color=c, lw=2, ms=7, mec="white", label=label)
        ax.text(51.5, y[-1], f"{y[-1]:.2f}", va="center", color=INK)
    ax.set(ylim=(.4, .92), xlabel="Missing keypoints (%)", title="Robustness: macro-F1")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "robustness.png")

    result = {"WARNING": "Illustrative values. Not measured.",
              "accuracy": round(float(acc), 3), "macro_f1": round(float(f1.mean()), 3),
              "per_class": {c: {"precision": round(float(p), 3), "recall": round(float(r), 3),
                                "f1": round(float(f), 3), "support": int(s)}
                            for c, p, r, f, s in zip(CLASSES, precision, recall, f1, CM.sum(1))},
              "ablation_macro_f1": ABLATION}
    (OUT / "results" / "example_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
