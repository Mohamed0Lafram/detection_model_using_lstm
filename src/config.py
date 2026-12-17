"""Shared settings."""
CLASSES = ["seated", "seated_ground", "standing", "lying"]   # PMOF action labels
SEQ_LEN = 16          # frames per sequence (about 1-2 s at PMOF's 8-15 fps)
STRIDE = 4
CROP = 320            # side of the upright person crop
N_KPTS = 17           # COCO keypoints
POSE_WEIGHTS = "yolo11m-pose.pt"
# Left/right keypoint pairs, needed when an image is mirrored
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
