"""Step 3: data augmentation (mirrored images, noisy and missing keypoints)."""
import numpy as np

from config import FLIP_PAIRS


def flip_image(img):
    """Reverse the image left-right."""
    return img[:, ::-1].copy()


def flip_keypoints(kp):
    """Mirror normalised keypoints and swap left/right joints. kp: [..., 17, 3]."""
    out = kp.copy()
    out[..., 0] = np.where(out[..., 2] > 0, 1.0 - out[..., 0], out[..., 0])
    for a, b in FLIP_PAIRS:
        out[..., [a, b], :] = out[..., [b, a], :]
    return out


def jitter(kp, sigma=0.01, rng=np.random):
    out = kp.copy()
    out[..., :2] += rng.normal(0, sigma, out[..., :2].shape)
    return out


def drop_keypoints(kp, p=0.15, rng=np.random):
    """Apply occlusion: zero random joints."""
    out = kp.copy()
    out[rng.random(out.shape[:-1]) < p] = 0
    return out
