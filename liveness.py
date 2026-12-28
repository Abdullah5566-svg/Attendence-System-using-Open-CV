import os, random, time
import numpy as np
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "face_landmarker.task")

_opts = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1)
_lm = vision.FaceLandmarker.create_from_options(_opts)

L_EYE = [362, 385, 387, 263, 373, 380]
R_EYE = [33, 160, 158, 133, 153, 144]
EAR_THRESH = 0.235   # calibrate on your face
EAR_FRAMES = 2        # consecutive closed frames = one blink
TURN_LEFT = 0.35      # yaw ratio below this = turned left
TURN_RIGHT = 0.65     # yaw ratio above this = turned right
TIMEOUT = 10          # seconds to finish the challenge


def get_landmarks(frame):
    h, w = frame.shape[:2]
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = _lm.detect(img)
    if not res.face_landmarks:
        return None
    return np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]])


def ear(pts, idx):
    p = pts[idx]
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) \
           / (2 * np.linalg.norm(p[0] - p[3]))


def yaw_ratio(pts):
    # nose tip between cheek edges: ~0.5 when facing the camera
    return (pts[1][0] - pts[234][0]) / (pts[454][0] - pts[234][0])


class Challenge:
    def __init__(self, sid):
        self.sid = sid
        self.target = random.choice(["left", "right"])
        self.closed = 0
        self.blinked = False
        self.start = time.time()

    def prompt(self):
        return "Blink" if not self.blinked else f"Turn head {self.target}"

    def update(self, pts):
        if time.time() - self.start > TIMEOUT:
            return "fail"
        if not self.blinked:
            e = (ear(pts, L_EYE) + ear(pts, R_EYE)) / 2     # uncomment to calibrate
            if e < EAR_THRESH:
                self.closed += 1
            else:
                if self.closed >= EAR_FRAMES:
                    self.blinked = True
                self.closed = 0
            return "pending"
        y = yaw_ratio(pts)            # uncomment to calibrate
        if (self.target == "left" and y < TURN_LEFT) or \
           (self.target == "right" and y > TURN_RIGHT):
            return "pass"
        return "pending"