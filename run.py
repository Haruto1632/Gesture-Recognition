"""
run.py
======
Real-time ASL alphabet recognition using MediaPipe Hands + trained RF/SVM classifier.

Controls:
  ESC   — quit
  BKSP  — delete last letter
"""

import cv2
import mediapipe as mp
import numpy as np
import joblib

import src.extra
from src.extra import SmoothingBuffer


# ── Config ────────────────────────────────────────────────────────────────────
WINDOW = "ASL Hand Tracking"
MODEL_PATH = r"models\gesture_clf.pkl"
LE_PATH = r"models\label_encoder.pkl"
SMOOTHING_FRAMES = 9      # majority-vote window size
STATIC_THRESHOLD = 15     # frames held before appending letter to word


# ── Load model ────────────────────────────────────────────────────────────────
gesture_clf = joblib.load(MODEL_PATH)
label_encoder = joblib.load(LE_PATH)


# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# ── Camera setup ──────────────────────────────────────────────────────────────
cv2.namedWindow(WINDOW)
capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# ── State ─────────────────────────────────────────────────────────────────────
word = []
letter = ""
static_count = 0
waiting_for_change = False   # True after appending — blocks re-append until gesture changes
smooth_buf = SmoothingBuffer(maxlen=SMOOTHING_FRAMES)


# ── Main loop ─────────────────────────────────────────────────────────────────
while True:
    has_frame, frame = capture.read()
    if not has_frame or frame is None:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    landmarks_xyz = None   # (21, 3) raw MediaPipe coords [0,1]
    pixel_points = None    # (21, 2) pixel coords for drawing

    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
        lm_list = results.multi_hand_landmarks[0].landmark

        # Raw normalized xyz for the classifier
        landmarks_xyz = np.array([[lm.x, lm.y, lm.z] for lm in lm_list])  # (21,3)

        # Pixel coords for skeleton overlay
        pixel_points = np.array([[lm.x * w, lm.y * h] for lm in lm_list])  # (21,2)

    if landmarks_xyz is not None:
        # Draw skeleton
        src.extra.draw_points(pixel_points, frame)

        # Predict with smoothing
        pred_sign = src.extra.predict_sign(
            landmarks_xyz, gesture_clf, label_encoder, smooth_buf
        )

        # If we just appended a letter, wait until gesture changes before counting again
        if waiting_for_change:
            if pred_sign != letter:
                waiting_for_change = False
                static_count = 0
                letter = pred_sign
        else:
            if letter == pred_sign:
                static_count += 1
            else:
                letter = pred_sign
                static_count = 0

            if static_count > STATIC_THRESHOLD:
                word.append(letter)
                static_count = 0
                waiting_for_change = True   # block until gesture changes

        # Progress bar: show fill % of hold needed
        if not waiting_for_change and landmarks_xyz is not None:
            progress = min(static_count / STATIC_THRESHOLD, 1.0)
            bar_w = int(200 * progress)
            cv2.rectangle(frame, (10, 60), (210, 75), (60, 60, 60), -1)
            cv2.rectangle(frame, (10, 60), (10 + bar_w, 75), (0, 255, 128), -1)

        # Show live prediction top-left
        status = "(hold)" if not waiting_for_change else "(change gesture)"
        cv2.putText(frame, f"{pred_sign}  {status}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 128), 2,
                    lineType=cv2.LINE_AA)

    # Space insertion when hand disappears
    if landmarks_xyz is None:
        waiting_for_change = False
        static_count = 0
        smooth_buf.clear()
        try:
            if word[-1] != " ":
                word.append(" ")
        except IndexError:
            pass

    # Accumulated word at bottom
    src.extra.draw_sign(word, frame, (50, 460))

    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(1)
    if key == 27:         # ESC → quit
        break
    if key == 8:          # Backspace → delete last letter
        try:
            del word[-1]
        except IndexError:
            pass


capture.release()
cv2.destroyAllWindows()
