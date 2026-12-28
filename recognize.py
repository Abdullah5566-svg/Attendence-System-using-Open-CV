import sys, time, threading
import cv2 as cv
import face, liveness
from config import THRESH
from db import load_all, mark_present

face.load_model()


class Recognizer(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.frame = None
        self.result = None
        self.ids, self.names, self.matrix = load_all()
        self.last_reload = time.time()
        print("enrolled:", self.names, flush=True)

    def submit(self, frame):
        with self.lock:
            self.frame = frame

    def latest(self):
        with self.lock:
            return self.result

    def run(self):
        while True:
            try:
                if time.time() - self.last_reload > 30:
                    self.ids, self.names, self.matrix = load_all()
                    self.last_reload = time.time()
                with self.lock:
                    frame, self.frame = self.frame, None
                if frame is None:
                    time.sleep(0.005)
                    continue
                r = face.get_embedding(frame)
                if r is None:
                    res = None
                else:
                    emb, bbox = r
                    m = face.match(emb, self.matrix, THRESH)
                    if m is None:
                        res = (bbox, "Unknown", (0, 0, 255), None)
                    else:
                        i, score = m
                        res = (bbox, f"{self.names[i]} {score:.2f}",
                               (0, 255, 0), self.ids[i])
                with self.lock:
                    self.result = res
            except Exception as e:
                print("recognizer error:", e, flush=True)
                time.sleep(0.1)


capture = cv.VideoCapture(0, cv.CAP_DSHOW)
capture.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*'MJPG'))
capture.set(cv.CAP_PROP_FRAME_WIDTH, 640)
capture.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
if not capture.isOpened():
    print("camera could not be opened", flush=True)
    sys.exit(1)

cv.namedWindow('Attendance', cv.WINDOW_NORMAL)
try:
    cv.setWindowProperty('Attendance', cv.WND_PROP_TOPMOST, 1)
except Exception:
    pass

rec = Recognizer()
rec.start()

marked_today = set()
challenge = None
seen_t = 0.0
frames, t0, fps = 0, time.time(), 0.0

while True:
    ok, frame = capture.read()
    if not ok:
        print("camera read failed", flush=True)
        break
    frame = cv.flip(frame, 1)    # mirror once so left/right match the screen
    now = time.time()

    rec.submit(frame.copy())
    last = rec.latest()
    sid = last[3] if last else None

    # challenge lifecycle (kept 0.8 s if one recognition frame fails)
    if sid is not None and sid not in marked_today:
        seen_t = now
        if challenge is None or challenge.sid != sid:
            challenge = liveness.Challenge(sid)
    elif challenge and (sid in marked_today or now - seen_t > 0.8):
        challenge = None

    if challenge:
        pts = liveness.get_landmarks(frame)
        if pts is not None:
            status = challenge.update(pts)
            if status == "pass":
                mark_present(challenge.sid)
                marked_today.add(challenge.sid)
                challenge = None
            elif status == "fail":
                challenge = None

    if last:
        x1, y1, x2, y2 = last[0]
        cv.rectangle(frame, (x1, y1), (x2, y2), last[2], 2)
        cv.putText(frame, last[1], (x1, y1 - 8),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, last[2], 2)
        if sid in marked_today:
            cv.putText(frame, "Present", (x1, y2 + 28),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if challenge:
        cv.putText(frame, challenge.prompt(), (10, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    frames += 1
    if frames == 30:
        fps = 30 / (time.time() - t0)
        frames, t0 = 0, time.time()
    cv.putText(frame, f"{fps:.0f} fps", (10, frame.shape[0] - 10),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

    cv.imshow('Attendance', frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv.destroyAllWindows()