import time
from datetime import date, datetime

import cv2

import config as C
from core import (AttendanceLog, Camera, FaceDetector, FaceRecognizer,
                  StableDecision)

GREEN, RED, YELLOW, GREY = (60, 180, 60), (50, 50, 220), (0, 190, 255), (90, 90, 90)
WIN = "Attendance scan (Q to quit)"


def banner(frame, text, color):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 48), color, -1)
    cv2.putText(frame, text, (14, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2)


def markers(frame, eyes, nose, mouth, color):
    for p in eyes:
        cv2.circle(frame, p, 6, color, 2)
    cv2.circle(frame, nose, 5, color, -1)
    cv2.ellipse(frame, mouth, (18, 8), 0, 0, 360, color, 2)


def main():
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    try:
        recognizer.load()
    except RuntimeError as e:
        print(e, "Enroll students and train first.", flush=True)
        return
    print("Loading model...", flush=True)
    recognizer.warm_up()
    log = AttendanceLog()
    decision = StableDecision()
    cam = Camera()

    model_stamp = C.META_PATH.stat().st_mtime
    last_check = time.time()
    day = date.today()
    status = {}          # name -> message shown under the banner (today only)
    missed, frame_no, score = 0, 0, 0.0

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    print("Scan started.", flush=True)

    try:
        while True:
            frame = cam.read()
            if frame is None:
                print("Camera read failed.", flush=True)
                break
            frame_no += 1

            # pick up retraining done from the dashboard
            if time.time() - last_check > 5:
                last_check = time.time()
                try:
                    stamp = C.META_PATH.stat().st_mtime
                    if stamp != model_stamp:
                        recognizer.load()
                        model_stamp = stamp
                        decision.reset()
                        print("Model reloaded.", flush=True)
                except Exception:
                    pass

            if date.today() != day:
                day = date.today()
                status.clear()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            box = detector.largest(gray)

            if box is None:
                missed += 1
                if missed > 15:
                    decision.reset()
                banner(frame, "No face detected", GREY)
            else:
                missed = 0
                if frame_no % C.RECOGNIZE_EVERY == 0:
                    face = detector.face_image(frame, box)
                    name, score = recognizer.predict(face)
                    decision.push(name)
                state, who = decision.result()

                color = {"recognized": GREEN, "unknown": RED}.get(state, YELLOW)
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                markers(frame, *detector.landmarks(gray, box), color)

                if state == "recognized":
                    if who not in status:
                        new = log.mark(who)
                        status[who] = ("Attendance marked" if new
                                       else "Already marked today")
                        print(f"{datetime.now():%H:%M:%S} {who}: {status[who]}",
                              flush=True)
                    banner(frame, f"RECOGNIZED: {who}", GREEN)
                    cv2.putText(frame, status[who], (14, 76),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)
                elif state == "unknown":
                    banner(frame, "NOT RECOGNIZED", RED)
                else:
                    banner(frame, "Scanning...", YELLOW)

                cv2.putText(
                    frame,
                    f"{recognizer.metric} {score:.2f}  "
                    f"threshold {recognizer.threshold:.2f}",
                    (14, frame.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1)

            cv2.imshow(WIN, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print("Scan stopped.", flush=True)


if __name__ == "__main__":
    main()