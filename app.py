import cv2
import mediapipe as mp
import urllib.request
import os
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
# 2.  MediaPipe setup  (detect up to 2 hands)
# ─────────────────────────────────────────────────────────────────────────────
BaseOptions          = mp.tasks.BaseOptions
HandLandmarker       = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode    = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,                        # ← must detect BOTH hands
    min_hand_detection_confidence=0.5,  # lower = better for sideways hands
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.4,
)

# ─────────────────────────────────────────────────────────────────────────────
# 3.  Helper: smooth y-velocity from a short history window
# ─────────────────────────────────────────────────────────────────────────────
HISTORY = 8          # frames kept per hand
MOVE_THRESH = 0.006  # minimum normalised y-change to count as movement

# Landmarks that are visible from ALL hand orientations (sideways, palm, back).
# We average them so a single occluded point doesn't break tracking.
#   0  = wrist
#   5  = index finger MCP (base knuckle)
#   17 = pinky MCP (base knuckle)
TRACK_LANDMARKS = [0, 5, 17]

class HandTracker:
    """Keeps a rolling window of y positions and returns a smoothed direction.
    
    Uses the AVERAGE y of wrist + two base knuckles so detection works
    regardless of whether the hand faces the camera, is sideways, or is
    held at any angle — those three landmarks stay visible in all poses.
    """
    def __init__(self):
        self.ys = deque(maxlen=HISTORY)

    def update(self, lm_list):
        """Pass the full landmark list; we pick the robust subset ourselves."""
        avg_y = sum(lm_list[i].y for i in TRACK_LANDMARKS) / len(TRACK_LANDMARKS)
        self.ys.append(avg_y)

    def direction(self) -> str:
        """Returns 'UP', 'DOWN', or 'STILL'."""
        if len(self.ys) < 4:
            return 'STILL'
        # Compare the average of the newest half vs the oldest half
        mid = len(self.ys) // 2
        old_avg = sum(list(self.ys)[:mid]) / mid
        new_avg = sum(list(self.ys)[mid:]) / (len(self.ys) - mid)
        delta = new_avg - old_avg   # positive = hand moved DOWN (y grows downward)
        if delta < -MOVE_THRESH:
            return 'UP'
        elif delta > MOVE_THRESH:
            return 'DOWN'
        return 'STILL'

    def reset(self):
        self.ys.clear()

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Counter state machine
#
#  A "rep" requires TWO consecutive opposite-direction frames:
#    phase A → one hand UP   + other hand DOWN  (e.g. right↑ left↓)
#    phase B → one hand DOWN + other hand UP    (e.g. right↓ left↑)
#  Completing A→B (or B→A after a reset) adds 1 to the count.
# ─────────────────────────────────────────────────────────────────────────────
trackers = {"Left": HandTracker(), "Right": HandTracker()}

count        = 0
phase        = None   # None / 'A' / 'B'
CONFIRM_FRAMES = 4    # how many consecutive frames the pattern must hold

confirm_a = 0         # frames A-pattern has been seen
confirm_b = 0         # frames B-pattern has been seen

def classify_pair(dir_left: str, dir_right: str):
    """Return 'A', 'B', or None for the pair of directions."""
    if dir_left == 'DOWN' and dir_right == 'UP':
        return 'A'
    if dir_left == 'UP' and dir_right == 'DOWN':
        return 'B'
    return None

# ─────────────────────────────────────────────────────────────────────────────
# 5.  Webcam loop
# ─────────────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("────────────────────────────────────────")
print("6 7 Counter  |  Press Q to quit")
print("Move BOTH hands in OPPOSITE directions simultaneously.")
print("────────────────────────────────────────")

# Display helpers
COLORS = {
    "UP":    (0, 255, 80),    # green
    "DOWN":  (0, 80, 255),    # red
    "STILL": (180, 180, 180), # grey
}

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_img)

        # ── Parse detection results ──────────────────────────────────────────
        # MediaPipe returns hand_landmarks and handedness in matching order.
        detected = {}   # label → landmark list
        if result.hand_landmarks and result.handedness:
            for lm_list, handed in zip(result.hand_landmarks, result.handedness):
                # handedness[0].category_name is 'Left' or 'Right'
                # Because we flipped the frame, MediaPipe's labels are already
                # from the user's perspective (Left = user's left hand).
                label = handed[0].category_name
                detected[label] = lm_list

        # ── Update trackers ──────────────────────────────────────────────────
        dirs = {}
        for label in ("Left", "Right"):
            if label in detected:
                lm_list = detected[label]
                trackers[label].update(lm_list)   # internally averages lm 0,5,17
                dirs[label] = trackers[label].direction()

                # Draw on WRIST (landmark 0) — always visible regardless of hand angle
                wrist = lm_list[0]
                wx, wy = int(wrist.x * w), int(wrist.y * h)
                color = COLORS[dirs[label]]
                cv2.circle(frame, (wx, wy), 18, color, cv2.FILLED)
                cv2.circle(frame, (wx, wy), 18, (255, 255, 255), 2)
                cv2.putText(frame, f"{label} {dirs[label]}",
                            (wx - 60, wy - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            color, 2)

                # Draw dots on the other two tracked landmarks so user can see coverage
                for idx in [5, 17]:
                    lx = int(lm_list[idx].x * w)
                    ly = int(lm_list[idx].y * h)
                    cv2.circle(frame, (lx, ly), 8, color, cv2.FILLED)
                    cv2.line(frame, (wx, wy), (lx, ly), color, 2)
            else:
                trackers[label].reset()
                dirs[label] = 'STILL'

        # ── State machine ────────────────────────────────────────────────────
        both_visible = "Left" in detected and "Right" in detected
        current_pattern = None

        if both_visible:
            current_pattern = classify_pair(dirs["Left"], dirs["Right"])

        if current_pattern == 'A':
            confirm_a += 1
            confirm_b = 0
        elif current_pattern == 'B':
            confirm_b += 1
            confirm_a = 0
        else:
            # Decay counters gently so brief STILL frames don't kill a rep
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

        # ── On-screen overlays ───────────────────────────────────────────────
        # Big centre animation
        if phase == 'A':
            cv2.putText(frame, "6...", (w // 2 - 80, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 4, (0, 220, 0), 8)
        elif phase == 'B':
            cv2.putText(frame, "7!!!", (w // 2 - 80, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 4, (0, 60, 255), 8)

        # Counter box (top-left)
        cv2.rectangle(frame, (8, 8), (360, 90), (0, 0, 0), -1)
        cv2.putText(frame, f"6 7 COUNT: {count}", (18, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

        # Status line (bottom)
        status = "Show BOTH hands" if not both_visible else \
                 f"L:{dirs.get('Left','?')}  R:{dirs.get('Right','?')}  phase:{phase or '-'}"
        cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, status, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

        cv2.imshow("6 7 Counter", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"\nFinal 6-7 count: {count}")