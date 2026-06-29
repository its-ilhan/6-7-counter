"""
6-7 Counter — hybrid MediaPipe + Optical Flow
Works with hands sideways/knife-edge.
"""

import cv2
import numpy as np
import mediapipe as mp
import urllib.request
import os
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Download model if missing
# ─────────────────────────────────────────────────────────────────────────────
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading MediaPipe model… (one-time)")
    url = ("https://storage.googleapis.com/mediapipe-models/"
           "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    urllib.request.urlretrieve(url, model_path)
    print("Done!")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  Open webcam — try indices 0,1,2 with both DSHOW (Windows) and default
# ─────────────────────────────────────────────────────────────────────────────
def open_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]   # DSHOW is much faster on Windows
    for backend in backends:
        for index in range(3):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Camera opened: index={index} backend={'DSHOW' if backend==cv2.CAP_DSHOW else 'ANY'}")
                    return cap
                cap.release()
    return None

cap = open_camera()
if cap is None:
    print("\nERROR: Could not open any webcam.")
    print("Things to try:")
    print("  1. Make sure no other app (Teams, Zoom, OBS) is using the camera.")
    print("  2. Check Windows privacy settings: Settings > Privacy > Camera")
    print("  3. Try unplugging and replugging a USB camera.")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# Read actual resolution (camera may not support 1280x720)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera resolution: {W}x{H}")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  MediaPipe setup
# ─────────────────────────────────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Constants
# ─────────────────────────────────────────────────────────────────────────────
HISTORY        = 10     # rolling window of y-positions for direction smoothing
MOVE_THRESH    = 0.005  # normalised-y delta to call something UP/DOWN
CONFIRM_FRAMES = 5      # frames a pattern must hold before it counts
STALE_LIMIT    = 15     # max frames we trust optical flow without MediaPipe
PATCH_HALF     = 50     # half-size of the flow tracking patch (pixels)

# Landmarks visible from all hand angles (wrist, index MCP, pinky MCP)
TRACK_LMS = [0, 5, 17]

COLORS = {
    "UP":    (0, 255, 80),
    "DOWN":  (0, 80, 255),
    "STILL": (160, 160, 160),
}

# Lucas-Kanade optical flow parameters
LK_PARAMS = dict(
    winSize  = (25, 25),
    maxLevel = 3,
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
)

# ─────────────────────────────────────────────────────────────────────────────
# 5.  HandTracker class
# ─────────────────────────────────────────────────────────────────────────────
class HandTracker:
    def __init__(self):
        self.ys          = deque(maxlen=HISTORY)
        self.last_px     = None   # (x, y) pixels — last known centre
        self.last_norm_y = None   # last known normalised y
        self.flow_pts    = None   # points for LK flow (np.float32, shape Nx1x2)
        self.stale       = 0      # consecutive flow-only frames
        self.active      = False

    # ── called when MediaPipe sees this hand ──────────────────────────────
    def mp_update(self, lm_list, w, h):
        avg_y = sum(lm_list[i].y for i in TRACK_LMS) / len(TRACK_LMS)
        avg_x = sum(lm_list[i].x for i in TRACK_LMS) / len(TRACK_LMS)
        self.ys.append(avg_y)
        self.last_norm_y = avg_y
        self.last_px     = (avg_x * w, avg_y * h)
        self.stale       = 0
        self.active      = True
        self._reseed(w, h)

    # ── called when MediaPipe missed; dy is pixel displacement from flow ──
    def flow_update(self, dy, w, h):
        if self.last_norm_y is None:
            return
        new_y = max(0.0, min(1.0, self.last_norm_y + dy / h))
        self.ys.append(new_y)
        self.last_norm_y       = new_y
        cx, cy                 = self.last_px
        self.last_px           = (cx, cy + dy)
        # update flow_pts positions so they stay centred on the hand
        if self.flow_pts is not None:
            self.flow_pts = self.flow_pts + np.array([0, dy], dtype=np.float32)
        self.stale  += 1
        self.active  = True

    def _reseed(self, w, h):
        """Grid of 9 points around the current position for LK flow."""
        if self.last_px is None:
            self.flow_pts = None
            return
        cx, cy = self.last_px
        pts = []
        for dx in (-PATCH_HALF, 0, PATCH_HALF):
            for dy_off in (-PATCH_HALF, 0, PATCH_HALF):
                px = float(np.clip(cx + dx, 0, w - 1))
                py = float(np.clip(cy + dy_off, 0, h - 1))
                pts.append([[px, py]])
        self.flow_pts = np.array(pts, dtype=np.float32)

    def direction(self):
        if len(self.ys) < 4:
            return 'STILL'
        ys  = list(self.ys)
        mid = len(ys) // 2
        old = sum(ys[:mid]) / mid
        new = sum(ys[mid:]) / (len(ys) - mid)
        d   = new - old   # positive = hand went DOWN (y grows downward)
        if d < -MOVE_THRESH:
            return 'UP'
        if d >  MOVE_THRESH:
            return 'DOWN'
        return 'STILL'

    def reset(self):
        self.ys.clear()
        self.last_px     = None
        self.last_norm_y = None
        self.flow_pts    = None
        self.stale       = 0
        self.active      = False


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Optical flow helper
# ─────────────────────────────────────────────────────────────────────────────
def flow_dy(prev_gray, gray, pts):
    """Return median y-displacement of pts from prev_gray→gray, or None."""
    if prev_gray is None or pts is None or len(pts) < 3:
        return None
    new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts, None, **LK_PARAMS)
    if new_pts is None or status is None:
        return None
    ok  = status.ravel() == 1
    if ok.sum() < 3:
        return None
    dy  = new_pts[ok, 0, 1] - pts[ok, 0, 1]
    return float(np.median(dy))


# ─────────────────────────────────────────────────────────────────────────────
# 7.  State machine
# ─────────────────────────────────────────────────────────────────────────────
trackers  = {"Left": HandTracker(), "Right": HandTracker()}
count     = 0
phase     = None   # None / 'A' / 'B'
confirm_a = 0
confirm_b = 0

def classify(dl, dr):
    if dl == 'DOWN' and dr == 'UP':   return 'A'
    if dl == 'UP'   and dr == 'DOWN': return 'B'
    return None

# ─────────────────────────────────────────────────────────────────────────────
# 8.  Main loop
# ─────────────────────────────────────────────────────────────────────────────
print("\n────────────────────────────────────────────────────────────")
print("6 7 Counter ready!  Hold BOTH hands in front of the camera.")
print("Move them in OPPOSITE vertical directions simultaneously.")
print("The window title bar shows 'MP'=MediaPipe / 'FL'=optical flow.")
print("Press Q in the video window to quit.")
print("────────────────────────────────────────────────────────────\n")

prev_gray = None

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Warning: dropped frame, retrying…")
            continue  # DON'T break — just skip the bad frame

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_img)

        # Parse detections
        detected = {}
        if result.hand_landmarks and result.handedness:
            for lms, handed in zip(result.hand_landmarks, result.handedness):
                detected[handed[0].category_name] = lms

        # Update trackers
        dirs    = {}
        sources = {}

        for label in ("Left", "Right"):
            t = trackers[label]

            if label in detected:
                t.mp_update(detected[label], w, h)
                sources[label] = "MP"

            elif t.last_px is not None and t.stale < STALE_LIMIT:
                dy = flow_dy(prev_gray, gray, t.flow_pts)
                if dy is not None:
                    t.flow_update(dy, w, h)
                    sources[label] = "FL"
                else:
                    t.reset()
                    sources[label] = "-"
            else:
                t.reset()
                sources[label] = "-"

            dirs[label] = t.direction() if t.active else 'STILL'

            # Draw
            if t.active and t.last_px is not None:
                cx, cy = int(t.last_px[0]), int(t.last_px[1])
                col    = COLORS[dirs[label]]
                fill   = cv2.FILLED if sources[label] == "MP" else 2
                cv2.circle(frame, (cx, cy), 20, col, fill)
                cv2.circle(frame, (cx, cy), 20, (255, 255, 255), 2)
                cv2.putText(frame, f"{label} {dirs[label]} ({sources[label]})",
                            (cx - 75, cy - 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

                # Show skeleton dots when MediaPipe is active
                if label in detected:
                    for idx in TRACK_LMS:
                        lx = int(detected[label][idx].x * w)
                        ly = int(detected[label][idx].y * h)
                        cv2.circle(frame, (lx, ly), 6, col, cv2.FILLED)

        # State machine
        both = trackers["Left"].active and trackers["Right"].active
        pat  = classify(dirs["Left"], dirs["Right"]) if both else None

        if   pat == 'A': confirm_a += 1; confirm_b  = 0
        elif pat == 'B': confirm_b += 1; confirm_a  = 0
        else:            confirm_a  = max(0, confirm_a - 1); confirm_b = max(0, confirm_b - 1)

        if   phase is None and confirm_a >= CONFIRM_FRAMES: phase = 'A'
        elif phase is None and confirm_b >= CONFIRM_FRAMES: phase = 'B'
        elif phase == 'A'  and confirm_b >= CONFIRM_FRAMES:
            count += 1; phase = 'B'; confirm_a = 0
        elif phase == 'B'  and confirm_a >= CONFIRM_FRAMES:
            count += 1; phase = 'A'; confirm_b = 0

        if not both:
            phase = None; confirm_a = 0; confirm_b = 0

        # ── Overlays ──────────────────────────────────────────────────────
        if phase == 'A':
            cv2.putText(frame, "6...", (w // 2 - 90, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 4, (0, 220, 0), 8)
        elif phase == 'B':
            cv2.putText(frame, "7!!!", (w // 2 - 90, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 4, (0, 60, 255), 8)

        # Counter box
        cv2.rectangle(frame, (8, 8), (390, 90), (0, 0, 0), -1)
        cv2.putText(frame, f"6 7 COUNT: {count}", (18, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

        # Status bar
        if both:
            status = (f"L:{dirs['Left']}({sources['Left']})  "
                      f"R:{dirs['Right']}({sources['Right']})  "
                      f"phase:{phase or '-'}  "
                      f"[A:{confirm_a} B:{confirm_b}]")
        else:
            status = ">>> Show BOTH hands to the camera <<<"
        cv2.rectangle(frame, (0, h - 44), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, status, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (200, 200, 200), 2)

        cv2.imshow("6 7 Counter", frame)
        prev_gray = gray

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"\nFinal 6-7 count: {count}")