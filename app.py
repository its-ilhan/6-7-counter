"""
6-7 Counter — 2-Player Split-Screen Edition
============================================
The camera frame is divided down the middle.
  Left  half  → Player 1
  Right half  → Player 2

Each half runs a fully independent MediaPipe + optical-flow hand tracker
and 6-7 state machine.  Counts are shown live in each zone.
When you press Q a winner screen is shown for 4 seconds.

Setup: sit two people side-by-side in front of ONE webcam.
Each person should keep their hands inside their half of the frame.
"""

import cv2
import numpy as np
import mediapipe as mp
import urllib.request
import os
import time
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
# 2.  Open webcam (tries DSHOW first for Windows reliability)
# ─────────────────────────────────────────────────────────────────────────────
def open_camera():
    for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
        for idx in range(3):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Camera opened: index={idx}")
                    return cap
                cap.release()
    return None

cap = open_camera()
if cap is None:
    print("ERROR: Could not open any webcam.")
    print("Make sure no other app is using the camera and try again.")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# ─────────────────────────────────────────────────────────────────────────────
# 3.  MediaPipe — one landmarker instance (we run it twice per frame,
#     once on each half-frame crop)
# ─────────────────────────────────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

MP_OPTIONS = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,                    # each half can have up to 2 hands
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Constants
# ─────────────────────────────────────────────────────────────────────────────
HISTORY        = 10
MOVE_THRESH    = 0.005
CONFIRM_FRAMES = 5
STALE_LIMIT    = 15
PATCH_HALF     = 50
TRACK_LMS      = [0, 5, 17]   # wrist, index MCP, pinky MCP
GAME_DURATION  = 60            # seconds per round

LK_PARAMS = dict(
    winSize  = (25, 25),
    maxLevel = 3,
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
)

# Player colour themes  (BGR)
PLAYER_THEME = {
    0: {   # Player 1 — blue tones
        "primary":   (255, 140,  30),
        "UP":        (255, 200,  50),
        "DOWN":      (50,  80,  255),
        "STILL":     (160, 160, 160),
        "bg":        (180, 80,   20),
        "label":     "PLAYER 1",
    },
    1: {   # Player 2 — red/pink tones
        "primary":   (60,  220, 255),
        "UP":        (50,  230, 100),
        "DOWN":      (30,  30,  220),
        "STILL":     (160, 160, 160),
        "bg":        (20,  120, 180),
        "label":     "PLAYER 2",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 5.  HandTracker  (identical to single-player version)
# ─────────────────────────────────────────────────────────────────────────────
class HandTracker:
    def __init__(self):
        self.ys          = deque(maxlen=HISTORY)
        self.last_px     = None
        self.last_norm_y = None
        self.flow_pts    = None
        self.stale       = 0
        self.active      = False

    def mp_update(self, lm_list, w, h):
        avg_y = sum(lm_list[i].y for i in TRACK_LMS) / len(TRACK_LMS)
        avg_x = sum(lm_list[i].x for i in TRACK_LMS) / len(TRACK_LMS)
        self.ys.append(avg_y)
        self.last_norm_y = avg_y
        self.last_px     = (avg_x * w, avg_y * h)
        self.stale       = 0
        self.active      = True
        self._reseed(w, h)

    def flow_update(self, dy, w, h):
        if self.last_norm_y is None:
            return
        new_y            = float(np.clip(self.last_norm_y + dy / h, 0, 1))
        self.ys.append(new_y)
        self.last_norm_y = new_y
        cx, cy           = self.last_px
        self.last_px     = (cx, cy + dy)
        if self.flow_pts is not None:
            self.flow_pts = self.flow_pts + np.array([0, dy], dtype=np.float32)
        self.stale  += 1
        self.active  = True

    def _reseed(self, w, h):
        if self.last_px is None:
            self.flow_pts = None
            return
        cx, cy = self.last_px
        pts = [[[float(np.clip(cx + dx, 0, w-1)),
                 float(np.clip(cy + dy, 0, h-1))]]
               for dx in (-PATCH_HALF, 0, PATCH_HALF)
               for dy in (-PATCH_HALF, 0, PATCH_HALF)]
        self.flow_pts = np.array(pts, dtype=np.float32)

    def direction(self):
        if len(self.ys) < 4:
            return 'STILL'
        ys  = list(self.ys)
        mid = len(ys) // 2
        d   = sum(ys[mid:]) / (len(ys)-mid) - sum(ys[:mid]) / mid
        if d < -MOVE_THRESH: return 'UP'
        if d >  MOVE_THRESH: return 'DOWN'
        return 'STILL'

    def reset(self):
        self.ys.clear()
        self.last_px = self.last_norm_y = self.flow_pts = None
        self.stale   = 0
        self.active  = False


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Optical-flow helper
# ─────────────────────────────────────────────────────────────────────────────
def flow_dy(prev_gray, gray, pts):
    if prev_gray is None or pts is None or len(pts) < 3:
        return None
    new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts, None, **LK_PARAMS)
    if new_pts is None or status is None:
        return None
    ok = status.ravel() == 1
    if ok.sum() < 3:
        return None
    return float(np.median(new_pts[ok, 0, 1] - pts[ok, 0, 1]))


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PlayerZone — one per player
#     Wraps two HandTrackers (Left / Right hand of that player) plus
#     the full 6-7 state machine for that zone.
# ─────────────────────────────────────────────────────────────────────────────
class PlayerZone:
    def __init__(self, player_id: int):
        self.pid       = player_id
        self.theme     = PLAYER_THEME[player_id]
        self.trackers  = {"Left": HandTracker(), "Right": HandTracker()}
        self.count     = 0
        self.phase     = None
        self.confirm_a = 0
        self.confirm_b = 0
        self.prev_gray = None   # grayscale of the HALF-frame from last tick

    # ── called every frame with the half-frame crop for this player ────────
    def update(self, half_rgb, half_gray, landmarker):
        h, w = half_gray.shape

        # Run MediaPipe on this half
        mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=half_rgb)
        result  = landmarker.detect(mp_img)

        detected = {}
        if result.hand_landmarks and result.handedness:
            for lms, handed in zip(result.hand_landmarks, result.handedness):
                detected[handed[0].category_name] = lms

        dirs    = {}
        sources = {}
        for label in ("Left", "Right"):
            t = self.trackers[label]
            if label in detected:
                t.mp_update(detected[label], w, h)
                sources[label] = "MP"
            elif t.last_px is not None and t.stale < STALE_LIMIT:
                dy = flow_dy(self.prev_gray, half_gray, t.flow_pts)
                if dy is not None:
                    t.flow_update(dy, w, h)
                    sources[label] = "FL"
                else:
                    t.reset(); sources[label] = "-"
            else:
                t.reset(); sources[label] = "-"

            dirs[label] = t.direction() if t.active else 'STILL'

        self.prev_gray = half_gray.copy()

        # State machine
        both = self.trackers["Left"].active and self.trackers["Right"].active
        pat  = self._classify(dirs["Left"], dirs["Right"]) if both else None

        if   pat == 'A': self.confirm_a += 1; self.confirm_b  = 0
        elif pat == 'B': self.confirm_b += 1; self.confirm_a  = 0
        else:
            self.confirm_a = max(0, self.confirm_a - 1)
            self.confirm_b = max(0, self.confirm_b - 1)

        if   self.phase is None and self.confirm_a >= CONFIRM_FRAMES: self.phase = 'A'
        elif self.phase is None and self.confirm_b >= CONFIRM_FRAMES: self.phase = 'B'
        elif self.phase == 'A'  and self.confirm_b >= CONFIRM_FRAMES:
            self.count += 1; self.phase = 'B'; self.confirm_a = 0
        elif self.phase == 'B'  and self.confirm_a >= CONFIRM_FRAMES:
            self.count += 1; self.phase = 'A'; self.confirm_b = 0

        if not both:
            self.phase = None; self.confirm_a = 0; self.confirm_b = 0

        return detected, dirs, sources, both

    @staticmethod
    def _classify(dl, dr):
        if dl == 'DOWN' and dr == 'UP':   return 'A'
        if dl == 'UP'   and dr == 'DOWN': return 'B'
        return None

    # ── draw everything onto the half-frame canvas ─────────────────────────
    def draw(self, canvas, detected, dirs, sources, both):
        h, w = canvas.shape[:2]
        theme = self.theme

        # Header bar
        cv2.rectangle(canvas, (0, 0), (w, 70), theme["bg"], -1)
        cv2.putText(canvas, theme["label"], (10, 48),
                    cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 3)
        count_str = str(self.count)
        tw = cv2.getTextSize(count_str, cv2.FONT_HERSHEY_DUPLEX, 1.3, 3)[0][0]
        cv2.putText(canvas, count_str, (w - tw - 14, 48),
                    cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 3)

        # Big centre meme text
        if self.phase == 'A':
            cv2.putText(canvas, "6...", (w//2 - 70, h//2),
                        cv2.FONT_HERSHEY_DUPLEX, 3, (0, 220, 0), 6)
        elif self.phase == 'B':
            cv2.putText(canvas, "7!!!", (w//2 - 70, h//2),
                        cv2.FONT_HERSHEY_DUPLEX, 3, (0, 60, 255), 6)

        # Hand dots & direction labels
        for label in ("Left", "Right"):
            t     = self.trackers[label]
            color = theme.get(dirs.get(label, "STILL"), theme["STILL"])
            if t.active and t.last_px is not None:
                cx, cy = int(t.last_px[0]), int(t.last_px[1])
                fill   = cv2.FILLED if sources.get(label) == "MP" else 2
                cv2.circle(canvas, (cx, cy), 18, color, fill)
                cv2.circle(canvas, (cx, cy), 18, (255,255,255), 2)
                cv2.putText(canvas,
                            f"{label[0]} {dirs.get(label,'?')}",
                            (cx - 35, cy - 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                if label in detected:
                    for idx in TRACK_LMS:
                        lx = int(detected[label][idx].x * w)
                        ly = int(detected[label][idx].y * h)
                        cv2.circle(canvas, (lx, ly), 5, color, cv2.FILLED)

        # Status bar at bottom
        if both:
            status = (f"L:{dirs.get('Left','?')}({sources.get('Left','-')})  "
                      f"R:{dirs.get('Right','?')}({sources.get('Right','-')})  "
                      f"phase:{self.phase or '-'}")
        else:
            status = "Show BOTH hands"
        cv2.rectangle(canvas, (0, h-36), (w, h), (0,0,0), -1)
        cv2.putText(canvas, status, (6, h-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200,200,200), 2)


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Winner screen — shown for ~4 seconds after Q is pressed
# ─────────────────────────────────────────────────────────────────────────────
def show_winner(p1_count: int, p2_count: int):
    # Match the canvas to whatever the monitor's resolution actually is
    tmp = np.zeros((1, 1, 3), dtype=np.uint8)
    cv2.imshow(WIN_NAME, tmp)
    cv2.waitKey(1)
    rect = cv2.getWindowImageRect(WIN_NAME)
    W = max(rect[2], 800) if rect[2] > 0 else 1280
    H = max(rect[3], 450) if rect[3] > 0 else 720
    bg = np.zeros((H, W, 3), dtype=np.uint8)

    if p1_count > p2_count:
        winner_text  = "PLAYER 1 WINS!"
        winner_color = PLAYER_THEME[0]["primary"]
    elif p2_count > p1_count:
        winner_text  = "PLAYER 2 WINS!"
        winner_color = PLAYER_THEME[1]["primary"]
    else:
        winner_text  = "IT'S A TIE!"
        winner_color = (255, 255, 255)

    # Background gradient (simple top-bottom)
    for y in range(H):
        alpha = y / H
        col   = tuple(int(c * (1 - alpha) * 0.4) for c in winner_color)
        cv2.line(bg, (0, y), (W, y), col, 1)

    # Trophy emoji substitute — big circle
    cv2.circle(bg, (W//2, H//2 - 80), 90, winner_color, 8)
    cv2.putText(bg, "67", (W//2 - 55, H//2 - 45),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, winner_color, 5)

    # Winner line
    (tw, th), _ = cv2.getTextSize(winner_text, cv2.FONT_HERSHEY_DUPLEX, 2.2, 5)
    cv2.putText(bg, winner_text, ((W - tw)//2, H//2 + 70),
                cv2.FONT_HERSHEY_DUPLEX, 2.2, winner_color, 5)

    # Scores
    score_text = f"Player 1: {p1_count}   |   Player 2: {p2_count}"
    (sw, _), _ = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
    cv2.putText(bg, score_text, ((W - sw)//2, H//2 + 140),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (220, 220, 220), 2)

    cv2.putText(bg, "Press any key to exit", (W//2 - 160, H - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150,150,150), 2)

    cv2.imshow(WIN_NAME, bg)
    cv2.waitKey(0)   # wait for any key press


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Main loop
# ─────────────────────────────────────────────────────────────────────────────
players = [PlayerZone(0), PlayerZone(1)]

# ── Window setup: borderless, resizable, starts maximised ────────────────────
WIN_NAME = "6 7 Counter — 2 Player"
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("\n══════════════════════════════════════════════════════════════")
print("  6-7 Counter  —  2-PLAYER SPLIT SCREEN  (60 second round)")
print("  Left half  = Player 1    Right half = Player 2")
print("  Each player uses BOTH their own hands (opposite directions).")
print("  Game ends automatically after 60 seconds!")
print("══════════════════════════════════════════════════════════════\n")

start_time = time.time()

with HandLandmarker.create_from_options(MP_OPTIONS) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # ── Timer ─────────────────────────────────────────────────────────
        elapsed   = time.time() - start_time
        time_left = max(0.0, GAME_DURATION - elapsed)
        if time_left <= 0:
            break   # round over — fall through to winner screen

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        mid   = w // 2

        # Split into two half-frames
        halves_bgr  = [frame[:, :mid].copy(),  frame[:, mid:].copy()]
        halves_gray = [cv2.cvtColor(hb, cv2.COLOR_BGR2GRAY) for hb in halves_bgr]
        halves_rgb  = [cv2.cvtColor(hb, cv2.COLOR_BGR2RGB)  for hb in halves_bgr]

        # Process + draw each player zone
        for i, player in enumerate(players):
            det, dirs, srcs, both = player.update(
                halves_rgb[i], halves_gray[i], landmarker)
            player.draw(halves_bgr[i], det, dirs, srcs, both)

        # Re-assemble full frame
        display = np.hstack(halves_bgr)

        # ── Centre divider with live countdown ────────────────────────────
        cx = mid
        cv2.line(display, (cx, 0), (cx, h), (255, 255, 255), 3)

        secs      = int(time_left)
        mins      = secs // 60
        sec_part  = secs % 60
        timer_str = f"{mins}:{sec_part:02d}"

        # Colour: white normally, yellow under 10 s, red under 5 s, flash under 3 s
        if time_left <= 3:
            flash_on   = int(elapsed * 4) % 2 == 0   # flashes 4× per second
            timer_col  = (0, 0, 255) if flash_on else (0, 0, 180)
        elif time_left <= 5:
            timer_col  = (0, 0, 255)   # solid red
        elif time_left <= 10:
            timer_col  = (0, 165, 255) # orange
        else:
            timer_col  = (255, 255, 255)

        # Timer box (centred on divider line)
        (tw, th), bl = cv2.getTextSize(timer_str, cv2.FONT_HERSHEY_DUPLEX, 1.4, 3)
        box_x1 = cx - tw // 2 - 12
        box_y1 = h // 2 - th - bl - 10
        box_x2 = cx + tw // 2 + 12
        box_y2 = h // 2 + 10
        cv2.rectangle(display, (box_x1, box_y1), (box_x2, box_y2), (20, 20, 20), -1)
        cv2.rectangle(display, (box_x1, box_y1), (box_x2, box_y2), timer_col, 2)
        cv2.putText(display, timer_str,
                    (cx - tw // 2, h // 2),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, timer_col, 3)

        # Progress bar below the timer box (full width of divider gap)
        bar_w    = 80
        bar_h    = 8
        bar_x1   = cx - bar_w // 2
        bar_y1   = box_y2 + 6
        bar_x2   = cx + bar_w // 2
        bar_y2   = bar_y1 + bar_h
        fill_w   = int(bar_w * time_left / GAME_DURATION)
        cv2.rectangle(display, (bar_x1, bar_y1), (bar_x2, bar_y2), (60, 60, 60), -1)
        cv2.rectangle(display, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), timer_col, -1)

        # Small VS label above timer
        cv2.putText(display, "VS",
                    (cx - 14, box_y1 - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow(WIN_NAME, display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# Winner screen
show_winner(players[0].count, players[1].count)
cv2.destroyAllWindows()

print(f"\n── Final Scores ──")
print(f"  Player 1: {players[0].count}")
print(f"  Player 2: {players[1].count}")
if   players[0].count > players[1].count: print("  🏆  Player 1 wins!")
elif players[1].count > players[0].count: print("  🏆  Player 2 wins!")
else:                                      print("  🤝  It's a tie!")