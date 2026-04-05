"""
src/extra.py
============
Utilities for ASL gesture recognition:
  - Landmark normalization (wrist-relative, scale-invariant)
  - Prediction with majority-vote smoothing
  - Drawing helpers (draw_points, draw_sign, draw_bboxes)
"""

from collections import deque, Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import cv2

# ── Drawing constants ────────────────────────────────────────────────────────
POINT_COLOR = (0, 255, 0)
CONNECTION_COLOR = (255, 0, 0)
THICKNESS = 2

np.set_printoptions(precision=4, suppress=True)

# ── MediaPipe hand graph ─────────────────────────────────────────────────────
#        8   12  16  20
#        |   |   |   |
#        7   11  15  19
#    4   |   |   |   |
#    |   6   10  14  18
#    3   |   |   |   |
#    |   5---9---13--17
#    2    \         /
#     \    \       /
#      1    \     /
#       \    \   /
#        ------0-
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
    (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)
]

# ── Label mapping (kept for legacy reference) ─────────────────────────────────
classes = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E',
    5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'K',
    10: 'L', 11: 'M', 12: 'N', 13: 'O', 14: 'P',
    15: 'Q', 16: 'R', 17: 'S', 18: 'T', 19: 'U',
    20: 'V', 21: 'W', 22: 'X', 23: 'Y'
}


# ── Normalization ─────────────────────────────────────────────────────────────
def normalize_landmarks(xyz_array: np.ndarray) -> np.ndarray:
    """
    Normalize a (21, 3) MediaPipe landmark array → 63-element feature vector.

    Steps:
      1. Subtract wrist (landmark 0) → translation invariant
      2. Divide by max absolute value → scale invariant, range [-1, 1]

    Parameters
    ----------
    xyz_array : np.ndarray, shape (21, 3)
        Raw MediaPipe landmark coordinates.

    Returns
    -------
    np.ndarray, shape (63,)
    """
    arr = xyz_array.copy().astype(np.float64)
    arr -= arr[0]                          # wrist-relative
    max_val = np.max(np.abs(arr))
    if max_val > 1e-9:
        arr /= max_val                     # scale normalize
    return arr.flatten()


# ── Smoothing buffer ──────────────────────────────────────────────────────────
class SmoothingBuffer:
    """
    Majority-vote ring buffer for stabilising real-time predictions.

    Usage
    -----
    buffer = SmoothingBuffer(maxlen=9)
    stable_letter = buffer.update(predicted_letter)
    """

    def __init__(self, maxlen: int = 9):
        self._buf = deque(maxlen=maxlen)

    def update(self, prediction: str) -> str:
        """Push a new prediction and return the current majority vote."""
        self._buf.append(prediction)
        return Counter(self._buf).most_common(1)[0][0]

    def clear(self):
        self._buf.clear()


# ── Prediction ────────────────────────────────────────────────────────────────
def predict_sign(landmarks_xyz: np.ndarray,
                 gesture_clf,
                 label_encoder,
                 smoothing_buffer: SmoothingBuffer) -> str:
    """
    Predict the ASL letter from raw MediaPipe landmarks.

    Parameters
    ----------
    landmarks_xyz : np.ndarray, shape (21, 3)
        Raw MediaPipe Hands landmark coordinates (x, y, z) — normalized [0,1].
    gesture_clf : sklearn classifier
        Trained RandomForest or SVM loaded from models/gesture_clf.pkl.
    label_encoder : sklearn LabelEncoder
        Loaded from models/label_encoder.pkl.
    smoothing_buffer : SmoothingBuffer
        Per-session ring buffer instance.

    Returns
    -------
    str
        Predicted ASL letter (majority vote over recent frames).
    """
    features = normalize_landmarks(landmarks_xyz)          # (63,)
    pred_int = gesture_clf.predict([features])[0]
    pred_letter = label_encoder.inverse_transform([pred_int])[0]
    return smoothing_buffer.update(pred_letter)


# ── Drawing utilities ─────────────────────────────────────────────────────────
def draw_points(points: np.ndarray, frame: np.ndarray):
    """
    Draw each landmark as a circle and skeleton connections as lines.

    Parameters
    ----------
    points : np.ndarray, shape (21, 2)  — pixel (x, y) coordinates
    frame  : np.ndarray  — BGR OpenCV frame (modified in place)
    """
    for point in points:
        x, y = point
        cv2.circle(frame, (int(x), int(y)), THICKNESS * 2, POINT_COLOR, THICKNESS)
    for connection in connections:
        x0, y0 = points[connection[0]]
        x1, y1 = points[connection[1]]
        cv2.line(frame, (int(x0), int(y0)), (int(x1), int(y1)),
                 CONNECTION_COLOR, THICKNESS)


def draw_bboxes(bboxes, frame: np.ndarray):
    """
    Draw the bounding box of a detected hand.

    Parameters
    ----------
    bboxes : list of (x, y) corner points  |  None
    frame  : np.ndarray — BGR OpenCV frame (modified in place)
    """
    if bboxes is not None:
        for i in range(len(bboxes)):
            i_next = (i + 1) % len(bboxes)
            start_x, start_y = bboxes[i]
            end_x, end_y = bboxes[i_next]
            cv2.line(frame,
                     (int(start_x), int(start_y)),
                     (int(end_x), int(end_y)),
                     (0, 0, 255), THICKNESS)


def draw_sign(pred_sign: list, frame: np.ndarray, position: tuple):
    """
    Overlay the accumulated word on the OpenCV frame.

    Parameters
    ----------
    pred_sign : list of str  — accumulated letters
    frame     : np.ndarray  — BGR OpenCV frame (modified in place)
    position  : (x, y) tuple — text anchor
    """
    word = "".join(pred_sign)
    cv2.putText(frame, word, position,
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2,
                lineType=cv2.LINE_AA)


# ── Legacy helpers (kept for compatibility) ───────────────────────────────────
def append_points(data: list, joints: np.ndarray):
    """Append (21, 2) joint array to data list."""
    data.append(joints.tolist())
    print(len(data))


def calc_distances(joints: np.ndarray) -> list:
    """
    Calculate 9 Euclidean distances between key fingertip/base pairs.
    Kept for backward compatibility with the old GaussianNB pipeline.
    """
    from scipy.spatial import distance as dist
    return [
        dist.euclidean(joints[20], joints[0]),
        dist.euclidean(joints[16], joints[0]),
        dist.euclidean(joints[12], joints[0]),
        dist.euclidean(joints[8],  joints[0]),
        dist.euclidean(joints[4],  joints[0]),
        dist.euclidean(joints[20], joints[16]),
        dist.euclidean(joints[16], joints[12]),
        dist.euclidean(joints[12], joints[8]),
        dist.euclidean(joints[8],  joints[4]),
    ]


def create_csv(data, output, columns):
    """Write a list of rows to a CSV file."""
    pd.DataFrame(data, columns=columns).to_csv(output, index=False)


def anomaly_clf(data, label, outliers_fraction=0.3):
    """Apply IsolationForest anomaly filtering on distance features."""
    clf = IsolationForest(contamination=outliers_fraction, random_state=9)
    preds = clf.fit_predict(data)
    copied = data.copy(deep=True)
    copied['label'] = preds
    copied = copied[copied.label != -1]
    copied['label'] = label
    return copied