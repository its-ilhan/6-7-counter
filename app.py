"""
6-7 Counter — hybrid hand tracker
==================================

WHY THIS EXISTS (read this if you're learning CV):
----------------------------------------------------
MediaPipe's HandLandmarker is trained mostly on palm-facing and
back-of-hand poses. During an actual "6-7" motion you hold your hands
knife-edge (thumb up, palm facing sideways) and flip them up/down.
From the camera's point of view that's a THIN sliver of a hand —
MediaPipe's confidence collapses and it stops reporting landmarks for
those frames.

The fix is NOT to throw MediaPipe away. MediaPipe is still the only
thing in this pipeline that tells us "this hand belongs to Left" vs
"Right". Pure optical flow has no idea what a hand even is — it just
tracks pixel motion, so it can't recover hand identity once you lose
tracking, and it'll happily "track" your sleeve, your face, or the
ceiling fan.

So instead we run BOTH, working together:

  1. MediaPipe runs on every frame and is the primary source of truth
     whenever it has a confident detection.
  2. When MediaPipe loses a hand (the knife-edge frames), we fall back
     to Lucas-Kanade OPTICAL FLOW on a small patch of pixels we
     remember from that hand's last known position. This is
     "dead reckoning" — we don't know exactly where the hand is, but
     we know how the pixels under it have moved, which is enough to
     keep tracking UP/DOWN motion.
  3. The instant MediaPipe sees the hand again, we snap back to its
     real position so drift never accumulates for long.

This is a very standard pattern in real CV systems: a heavy, accurate,
but sometimes-blind detector (MediaPipe) is "bridged" by a cheap,
always-on, but identity-blind motion estimator (optical flow).
"""

import cv2
import numpy as np
import mediapipe as mp
import urllib.request
import os
import time
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Download the MediaPipe model if missing
# ─────────────────────────────────────────────────────────────────────────────
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading MediaPipe model… (one-time)")
    url = ("https://storage.googleapis.com/mediapipe-models/"
           "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    urllib.request.urlretrieve(url, model_path)
    print("Done!")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  MediaPipe setup
#
#  Thresholds are lowered from the defaults (0.5) to 0.3. This makes
#  MediaPipe MUCH more willing to report a hand even when the silhouette
#  is thin (knife-edge angle). You'll get a few more false positives in
#  exchange, which is a good trade here because our state machine
#  (CONFIRM_FRAMES) already filters out one-off noise.
# ─────────────────────────────────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,   # was 0.5 — catch more knife-edge frames
    min_hand_presence_confidence=0.3,    # was 0.5
    min_tracking_confidence=0.3,         # was 0.4
)

# ─────────────────────────────────────────────────────────────────────────────
# 3.  Tuning constants
# ─────────────────────────────────────────────────────────────────────────────
HISTORY          = 8      # frames of y-history kept per hand for direction calc
MOVE_THRESH      = 0.006  # min normalised y-change to count as movement
CONFIRM_FRAMES   = 4      # consecutive frames a pattern must hold to count
STALE_LIMIT      = 12     # max consecutive frames we'll trust optical-flow-only
                           # tracking before we consider the hand "lost" for real
FLOW_PATCH_HALF  = 45     # half-size (px) of the square patch around a hand
                           # we feed into optical flow when MediaPipe misses it

TRACK_LANDMARKS = [0, 5, 17]   # wrist, index MCP, pinky MCP — visible at all angles

COLORS = {
    "UP":    (0, 255, 80),
    "DOWN":  (0, 80, 255),
    "STILL": (180, 180, 180),
}


# ─────────────────────────────────────────────────────────────────────────────
# 4.  HandTracker
#
#  Each hand (Left/Right) gets one of these. It holds:
#   - a rolling window of y-positions (normalised 0..1) used to compute
#     UP/DOWN/STILL direction
#   - the last known pixel position, used to seed optical flow when
#     MediaPipe can't see the hand
#   - a small grid of points (for Lucas-Kanade flow) sampled from that
#     last known position
# ─────────────────────────────────────────────────────────────────────────────
class HandTracker:
    def __init__(self):
        self.ys = deque(maxlen=HISTORY)
        self.last_px = None        # (x, y) in pixel coords, last known position
        self.last_norm_y = None    # last known normalised y (0..1), for flow updates
        self.flow_points = None    # np.float32 array of points to track via LK flow
        self.stale_frames = 0      # how many consecutive frames we've been flow-only
        self.active = False        # was this hand seen (by either method) this frame

    def reset(self):
        self.ys.clear()
        self.last_px = None
        self.last_norm_y = None
        self.flow_points = None
        self.stale_frames = 0
        self.active = False

    def mediapipe_update(self, lm_list, w, h):
        """Called when MediaPipe confidently found this hand this frame."""
        avg_y_norm = sum(lm_list[i].y for i in TRACK_LANDMARKS) / len(TRACK_LANDMARKS)
        avg_x_norm = sum(lm_list[i].x for i in TRACK_LANDMARKS) / len(TRACK_LANDMARKS)
        self.ys.append(avg_y_norm)
        self.last_norm_y = avg_y_norm
        self.last_px = (avg_x_norm * w, avg_y_norm * h)
        self.stale_frames = 0
        self.active = True
        self._reseed_flow_points(w, h)

    def flow_update(self, dy_px, w, h):
        """Called when MediaPipe missed this hand but optical flow gave us
        a pixel y-displacement (dy_px) for the patch we were tracking."""
        if self.last_px is None or self.last_norm_y is None:
            self.active = False
            return
        dy_norm = dy_px / h
        new_norm_y = self.last_norm_y + dy_norm
        new_norm_y = min(1.0, max(0.0, new_norm_y))
        self.ys.append(new_norm_y)
        self.last_norm_y = new_norm_y
        self.last_px = (self.last_px[0], self.last_px[1] + dy_px)
        self.stale_frames += 1
        self.active = True

    def _reseed_flow_points(self, w, h):
        """Build a small grid of points around the current position for
        Lucas-Kanade optical flow to track next time we need it."""
        if self.last_px is None:
            self.flow_points = None
            return
        cx, cy = self.last_px
        pts = []
        for dx in (-FLOW_PATCH_HALF, 0, FLOW_PATCH_HALF):
            for dy in (-FLOW_PATCH_HALF, 0, FLOW_PATCH_HALF):
                px = min(w - 1, max(0, cx + dx))
                py = min(h - 1, max(0, cy + dy))
                pts.append([px, py])
        self.flow_points = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)

    def direction(self) -> str:
        if len(self.ys) < 4:
            return 'STILL'
        mid = len(self.ys) // 2
        ys = list(self.ys)
        old_avg = sum(ys[:mid]) / mid
        new_avg = sum(ys[mid:]) / (len(ys) - mid)
        delta = new_avg - old_avg
        if delta < -MOVE_THRESH:
            return 'UP'
        elif delta > MOVE_THRESH:
            return 'DOWN'
        return 'STILL'


trackers = {"Left": HandTracker(), "Right": HandTracker()}

# ─────────────────────────────────────────────────────────────────────────────
# 5.  Counter state machine  (unchanged logic, still solid)
# ─────────────────────────────────────────────────────────────────────────────
count = 0
phase = None
confirm_a = 0
confirm_b = 0


def classify_pair(dir_left: str, dir_right: str):
    if dir_left == 'DOWN' and dir_right == 'UP':
        return 'A'
    if dir_left == 'UP' and dir_right == 'DOWN':
        return 'B'
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Optical flow helper
#
#  Lucas-Kanade (cv2.calcOpticalFlowPyrLK) needs a previous grayscale
#  frame and a set of points in that frame. It returns where those
#  points moved to in the new frame. We only care about the average
#  vertical displacement of the points, which is all we need to know
#  whether the hand swung up or down.
# ─────────────────────────────────────────────────────────────────────────────
lk_params = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
)


def estimate_flow_dy(prev_gray, gray, points):
    """Returns mean y-displacement (px) of `points` from prev_gray to gray,
    or None if flow tracking failed for too many points."""
    if points is None or prev_gray is None:
        return None
    new_pts, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None, **lk_params)
    if new_pts is None or status is None:
        return None
    status = status.reshape(-1)
    good_new = new_pts[status == 1]
    good_old = points[status == 1]
    if len(good_new) < 3:   # need at least a few surviving points to trust it
        return None
    dy = (good_new[:, 0, 1] - good_old[:, 0, 1])
    return float(np.mean(dy))


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Webcam loop
# ─────────────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("────────────────────────────────────────")
print("6 7 Counter (hybrid: MediaPipe + optical flow)")
print("Press Q to quit")
print("Move BOTH hands in OPPOSITE directions — sideways/knife-edge is fine now.")
print("────────────────────────────────────────")

prev_gray = None

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_img)

        # ── Parse MediaPipe detections ────────────────────────────────────
        detected = {}
        if result.hand_landmarks and result.handedness:
            for lm_list, handed in zip(result.hand_landmarks, result.handedness):
                label = handed[0].category_name   # 'Left' or 'Right' (post-flip, user POV)
                detected[label] = lm_list

        # ── Update each tracker: MediaPipe if seen, else optical flow,
        #    else mark inactive ───────────────────────────────────────────
        dirs = {}
        sources = {}   # for the on-screen status line: "MP" or "FLOW" or "-"

        for label in ("Left", "Right"):
            tracker = trackers[label]

            if label in detected:
                tracker.mediapipe_update(detected[label], w, h)
                sources[label] = "MP"
            else:
                dy = estimate_flow_dy(prev_gray, gray, tracker.flow_points)
                if dy is not None and tracker.stale_frames < STALE_LIMIT:
                    tracker.flow_update(dy, w, h)
                    tracker.flow_points = tracker.flow_points  # keep tracking same points
                    sources[label] = "FLOW"
                else:
                    tracker.reset()
                    sources[label] = "-"

            dirs[label] = tracker.direction() if tracker.active else 'STILL'

            # ── Draw ────────────────────────────────────────────────────
            if tracker.active and tracker.last_px is not None:
                x, y = int(tracker.last_px[0]), int(tracker.last_px[1])
                color = COLORS[dirs[label]]
                thickness = cv2.FILLED if sources[label] == "MP" else 2
                cv2.circle(frame, (x, y), 18, color, thickness)
                cv2.circle(frame, (x, y), 18, (255, 255, 255), 2)
                tag = f"{label} {dirs[label]} ({sources[label]})"
                cv2.putText(frame, tag, (x - 70, y - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if label in detected:
                    lm_list = detected[label]
                    for idx in [5, 17]:
                        lx = int(lm_list[idx].x * w)
                        ly = int(lm_list[idx].y * h)
                        cv2.circle(frame, (lx, ly), 6, color, cv2.FILLED)
                        cv2.line(frame, (x, y), (lx, ly), color, 1)

        # ── State machine ──────────────────────────────────────────────────
        both_visible = trackers["Left"].active and trackers["Right"].active
        current_pattern = classify_pair(dirs["Left"], dirs["Right"]) if both_visible else None

        if current_pattern == 'A':
            confirm_a += 1
            confirm_b = 0
        elif current_pattern == 'B':
            confirm_b += 1
            confirm_a = 0
        else:
            confirm_a = max(0, confirm_a - 1)
            confirm_b = max(0, confirm_b - 1)

        if phase is None and confirm_a >= CONFIRM_FRAMES:
            phase = 'A'
        elif phase is None and confirm_b >= CONFIRM_FRAMES:
            phase = 'B'
        elif phase == 'A' and confirm_b >= CONFIRM_FRAMES:
            count += 1
            phase = 'B'
            confirm_a = 0
        elif phase == 'B' and confirm_a >= CONFIRM_FRAMES:
            count += 1
            phase = 'A'
            confirm_b = 0

        if not both_visible:
            phase = None
            confirm_a = 0
            confirm_b = 0

        # ── Overlays ──────────────────────────────────────────────────────
        if phase == 'A':
            cv2.putText(frame, "6...", (w // 2 - 80, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 4, (0, 220, 0), 8)
        elif phase == 'B':
            cv2.putText(frame, "7!!!", (w // 2 - 80, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 4, (0, 60, 255), 8)

        cv2.rectangle(frame, (8, 8), (360, 90), (0, 0, 0), -1)
        cv2.putText(frame, f"6 7 COUNT: {count}", (18, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

        status = "Show BOTH hands" if not both_visible else \
                 f"L:{dirs['Left']}({sources['Left']})  R:{dirs['Right']}({sources['Right']})  phase:{phase or '-'}"
        cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, status, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("6 7 Counter", frame)
        prev_gray = gray
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"\nFinal 6-7 count: {count}")