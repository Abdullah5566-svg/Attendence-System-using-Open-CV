import csv
import json
import re
import shutil
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime

import cv2
import numpy as np

import config as C

UNKNOWN = "__unknown__"


# ---------------------------------------------------------------- camera
class Camera:
    """Webcam wrapper. Frames are mirrored so registration and scanning
    see faces in the same orientation."""

    def __init__(self, index=C.CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError("Camera could not be opened.")

    def read(self):
        ok, frame = self.cap.read()
        return cv2.flip(frame, 1) if ok else None

    def release(self):
        self.cap.release()


# -------------------------------------------------------------- detector
class FaceDetector:
    """Haar cascade face detection, face images and eye/nose/mouth markers."""

    def __init__(self):
        base = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(
            base + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
        if self.face_cascade.empty() or self.eye_cascade.empty():
            raise RuntimeError("Haar cascade files not found.")

    def largest(self, gray):
        """Box (x, y, w, h) of the biggest face, or None."""
        faces = self.face_cascade.detectMultiScale(
            cv2.equalizeHist(gray), scaleFactor=1.2, minNeighbors=5,
            minSize=(C.MIN_FACE, C.MIN_FACE))
        if len(faces) == 0:
            return None
        return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))

    def face_image(self, frame, box):
        """Square colour crop around the Haar box, padded by FACE_PAD.
        This single image format is what both recognizers consume."""
        x, y, w, h = box
        cx, cy = x + w // 2, y + h // 2
        s = int(max(w, h) * (1 + 2 * C.FACE_PAD))
        x1, y1 = cx - s // 2, cy - s // 2
        H, W = frame.shape[:2]
        m = max(0, -x1, -y1, x1 + s - W, y1 + s - H)
        if m:
            frame = cv2.copyMakeBorder(frame, m, m, m, m, cv2.BORDER_REPLICATE)
            x1 += m
            y1 += m
        face = frame[y1:y1 + s, x1:x1 + s]
        return cv2.resize(face, (C.STORED_SIZE, C.STORED_SIZE))

    def landmarks(self, gray, box):
        """Eyes come from a Haar eye cascade. Nose and mouth are placed by
        face proportions (pip OpenCV ships no nose/mouth cascades)."""
        x, y, w, h = box
        top = y + int(0.15 * h)
        roi = gray[top: y + int(0.55 * h), x: x + w]
        eyes = self.eye_cascade.detectMultiScale(
            cv2.equalizeHist(roi), scaleFactor=1.1, minNeighbors=6,
            minSize=(w // 8, w // 8))
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        eye_pts = [(x + int(ex) + int(ew) // 2, top + int(ey) + int(eh) // 2)
                   for ex, ey, ew, eh in eyes]
        nose = (x + w // 2, y + int(0.60 * h))
        mouth = (x + w // 2, y + int(0.80 * h))
        return eye_pts, nose, mouth


# -------------------------------------------------------------- registry
class StudentRegistry:
    """Stores face photos by student name."""

    def __init__(self, detector=None):
        self.detector = detector
        C.DATASET_DIR.mkdir(exist_ok=True)

    @staticmethod
    def clean(name):
        name = re.sub(r"\s+", " ", name).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,39}", name):
            raise ValueError(
                "Name: letters, digits, space, _ or - only (max 40, "
                "must start with a letter or digit).")
        return name

    @staticmethod
    def list_students():
        if not C.DATASET_DIR.exists():
            return []
        return sorted(p.name for p in C.DATASET_DIR.iterdir()
                      if p.is_dir() and any(p.glob("*.jpg")))

    @staticmethod
    def photo_count(name):
        folder = C.DATASET_DIR / name
        return len(list(folder.glob("*.jpg"))) if folder.exists() else 0

    @staticmethod
    def delete(name):
        folder = C.DATASET_DIR / StudentRegistry.clean(name)
        if folder.exists():
            shutil.rmtree(folder)

    def save_crop(self, name, face_img):
        name = self.clean(name)
        folder = C.DATASET_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        nums = [int(p.stem) for p in folder.glob("*.jpg") if p.stem.isdigit()]
        n = max(nums, default=0) + 1
        cv2.imwrite(str(folder / f"{n:03d}.jpg"), face_img)
        return self.photo_count(name)

    def capture(self, name):
        """Command-line registration through an OpenCV window."""
        name = self.clean(name)
        cam = Camera()
        saved, last = 0, 0.0
        try:
            while saved < C.PHOTOS_PER_STUDENT:
                frame = cam.read()
                if frame is None:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                box = self.detector.largest(gray)
                now = time.time()
                if box is not None:
                    if now - last >= C.CAPTURE_INTERVAL:
                        self.save_crop(name, self.detector.face_image(frame, box))
                        saved += 1
                        last = now
                    x, y, w, h = box
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 200, 60), 2)
                else:
                    cv2.putText(frame, "No face found", (14, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 220), 2)
                cv2.putText(frame, f"{name}: {saved}/{C.PHOTOS_PER_STUDENT}",
                            (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2)
                cv2.imshow("Register", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cam.release()
            cv2.destroyAllWindows()
        return saved


# ------------------------------------------------------------ recognizers
class Recognizer:
    """Shared behaviour. Subclasses implement train / load / predict."""

    backend = ""
    metric = "distance"          # what predict() returns as its second value
    MIN_PHOTOS = 12
    DUP_MIN_STUDENTS = 2         # students needed before duplicate-face checks

    def __init__(self):
        self.labels = {}
        self.threshold = 0.0
        self.ready = False

    @staticmethod
    def _images():
        data = {}
        for name in StudentRegistry.list_students():
            imgs = []
            for p in sorted((C.DATASET_DIR / name).glob("*.jpg")):
                img = cv2.imread(str(p))
                if img is not None:
                    imgs.append(cv2.resize(img, (C.STORED_SIZE, C.STORED_SIZE)))
            data[name] = imgs
        return data

    def _check(self, data):
        if not data:
            raise RuntimeError("No registered students.")
        for name, imgs in data.items():
            if len(imgs) < self.MIN_PHOTOS:
                raise RuntimeError(
                    f"{name} has only {len(imgs)} photos "
                    f"(need {self.MIN_PHOTOS}+). Enroll again.")

    def _write_meta(self, threshold, report, photos):
        report = dict(report)
        report.update(backend=self.backend, students=len(self.labels),
                      photos=photos, threshold=round(float(threshold), 3))
        C.MODEL_DIR.mkdir(exist_ok=True)
        # meta is written last: scan.py watches its timestamp
        C.META_PATH.write_text(json.dumps({
            "backend": self.backend,
            "labels": {str(k): v for k, v in self.labels.items()},
            "threshold": float(threshold),
            "report": report}, indent=2))
        return report

    def _read_meta(self):
        if not C.MODEL_PATH.exists() or not C.META_PATH.exists():
            raise RuntimeError("No trained model.")
        meta = json.loads(C.META_PATH.read_text())
        if meta.get("backend") != self.backend:
            raise RuntimeError("Model was trained with another recognizer. Retrain.")
        self.labels = {int(k): v for k, v in meta["labels"].items()}
        self.threshold = float(meta["threshold"])
        if C.THRESHOLD_OVERRIDE is not None:
            self.threshold = float(C.THRESHOLD_OVERRIDE)
        return meta

    def _reset(self):
        pass

    def clear(self):
        for p in (C.MODEL_PATH, C.META_PATH):
            if p.exists():
                p.unlink()
        self.labels, self.ready = {}, False
        self._reset()

    def warm_up(self):
        pass

    def usable(self, face_img):
        return True

    def can_check_duplicates(self):
        return self.ready and len(self.labels) >= self.DUP_MIN_STUDENTS


class LBPHRecognizer(Recognizer):
    """The proposal's classic model: LBPH with an automatic threshold."""

    backend = "lbph"
    metric = "distance"
    DUP_MIN_STUDENTS = 2

    def __init__(self):
        super().__init__()
        self.model = None

    @staticmethod
    def _new_model():
        return cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8)

    @staticmethod
    def _prep(face_img):
        """Tight grayscale, contrast-normalised crop for LBPH."""
        s = face_img.shape[0]
        o = int(s * C.FACE_PAD / (1 + 2 * C.FACE_PAD))
        core = face_img[o:s - o, o:s - o]
        gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, C.FACE_SIZE)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    def _reset(self):
        self.model = None

    def train(self):
        data = self._images()
        self._check(data)
        names = list(data)
        X, y = [], []
        for label, name in enumerate(names):
            for img in data[name]:
                X.append(self._prep(img))
                y.append(label)
        y = np.array(y, dtype=np.int32)

        model = self._new_model()
        model.train(X, y)
        threshold, report = self._auto_threshold(X, y)

        C.MODEL_DIR.mkdir(exist_ok=True)
        model.write(str(C.MODEL_PATH))
        self.labels = dict(enumerate(names))
        self.threshold = threshold
        full = self._write_meta(threshold, report, len(X))
        self.model, self.ready = model, True
        return full

    def _auto_threshold(self, X, y):
        """Genuine distances: held-out photos of a student against a model that
        saw their other photos. Impostor distances: each student's photos
        against a model trained WITHOUT that student."""
        by_label = defaultdict(list)
        for i, lab in enumerate(y):
            by_label[int(lab)].append(i)

        train_idx, val_idx = [], []
        for idx in by_label.values():
            for k, i in enumerate(idx):
                (val_idx if k % 4 == 3 else train_idx).append(i)

        m = self._new_model()
        m.train([X[i] for i in train_idx], y[train_idx])
        genuine, correct = [], 0
        for i in val_idx:
            lab, dist = m.predict(X[i])
            if lab == y[i]:
                correct += 1
                genuine.append(dist)
        accuracy = correct / len(val_idx) if val_idx else 0.0

        impostor = []
        if len(by_label) >= 2:
            for lab, idx in by_label.items():
                keep = [i for i in range(len(y)) if y[i] != lab]
                m2 = self._new_model()
                m2.train([X[i] for i in keep], y[keep])
                for i in idx[::2]:
                    impostor.append(m2.predict(X[i])[1])

        g95 = float(np.percentile(genuine, 95)) if genuine else None
        i05 = float(np.percentile(impostor, 5)) if impostor else None
        if g95 is None:
            thr, mode = C.DEFAULT_THRESHOLD, "default (no correct matches)"
        elif i05 is None:
            thr, mode = g95 * 1.3, "estimated (enroll 2+ students for a real value)"
        elif g95 < i05:
            thr, mode = (g95 + i05) / 2, "separable (midpoint)"
        else:
            thr, mode = float(np.percentile(impostor, 1)), \
                "overlap (strict value, enroll clearer photos)"
        thr = float(np.clip(thr, 20.0, 150.0))
        return thr, {"validation_accuracy": round(accuracy, 3), "mode": mode}

    def load(self):
        self._read_meta()
        self.model = self._new_model()
        self.model.read(str(C.MODEL_PATH))
        self.ready = True

    def predict(self, face_img):
        """(name or None, distance). Lower distance = closer match."""
        label, dist = self.model.predict(self._prep(face_img))
        name = self.labels.get(int(label))
        if name is None or dist >= self.threshold:
            return None, float(dist)
        return name, float(dist)


class ArcFaceRecognizer(Recognizer):
    """InsightFace (ArcFace) embeddings, one template per student,
    cosine similarity, automatic threshold."""

    backend = "arcface"
    metric = "similarity"
    DUP_MIN_STUDENTS = 1

    def __init__(self):
        super().__init__()
        self.templates = None
        self._app = None
        self._lock = threading.Lock()

    def _engine(self):
        with self._lock:
            if self._app is None:
                from insightface.app import FaceAnalysis
                app = FaceAnalysis(name="buffalo_l",
                                   allowed_modules=["detection", "recognition"],
                                   providers=["CPUExecutionProvider"])
                app.prepare(ctx_id=-1, det_size=(320, 320))
                self._app = app
            return self._app

    def warm_up(self):
        self._engine()

    def _reset(self):
        self.templates = None

    def embed(self, face_img):
        faces = self._engine().get(face_img)
        if not faces:
            return None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return f.normed_embedding.astype(np.float32)

    def usable(self, face_img):
        return self.embed(face_img) is not None

    @staticmethod
    def _template(vecs):
        t = vecs.mean(axis=0)
        return t / np.linalg.norm(t)

    def train(self):
        data = self._images()
        self._check(data)
        names = list(data)
        embs = {}
        for name in names:
            vecs = [e for e in (self.embed(i) for i in data[name]) if e is not None]
            if len(vecs) < self.MIN_PHOTOS:
                raise RuntimeError(
                    f"{name}: only {len(vecs)} usable photos "
                    f"(need {self.MIN_PHOTOS}+). Enroll again in better light.")
            embs[name] = np.array(vecs)
        templates = np.array([self._template(embs[n]) for n in names],
                             dtype=np.float32)
        threshold, report = self._auto_threshold(names, embs, templates)

        C.MODEL_DIR.mkdir(exist_ok=True)
        np.savez(C.MODEL_PATH, names=np.array(names), templates=templates)
        self.labels = dict(enumerate(names))
        self.threshold = threshold
        full = self._write_meta(threshold, report,
                                sum(len(v) for v in embs.values()))
        self.templates, self.ready = templates, True
        return full

    def _auto_threshold(self, names, embs, templates):
        """Genuine: each photo vs a template built WITHOUT that photo.
        Impostor: each photo vs every other student's template."""
        genuine, impostor, correct, total = [], [], 0, 0
        for i, name in enumerate(names):
            E = embs[name]
            for k in range(len(E)):
                t = self._template(np.delete(E, k, axis=0))
                own = float(E[k] @ t)
                others = [float(E[k] @ templates[j])
                          for j in range(len(names)) if j != i]
                genuine.append(own)
                impostor.extend(others)
                total += 1
                if not others or own > max(others):
                    correct += 1

        g05 = float(np.percentile(genuine, 5))
        if not impostor:
            thr, mode = C.ARCFACE_DEFAULT_THRESHOLD, \
                "default (enroll 2+ students for a measured value)"
        else:
            i95 = float(np.percentile(impostor, 95))
            if i95 < g05:
                thr, mode = (g05 + i95) / 2, "separable (midpoint, floored at 0.40)"
            else:
                thr, mode = float(np.percentile(impostor, 99)), \
                    "overlap (strict value, enroll clearer photos)"
        thr = float(np.clip(thr, 0.40, 0.75))
        return thr, {"validation_accuracy": round(correct / total, 3), "mode": mode}

    def load(self):
        self._read_meta()
        z = np.load(C.MODEL_PATH, allow_pickle=False)
        self.templates = z["templates"].astype(np.float32)
        self.ready = True

    def predict(self, face_img):
        """(name or None, similarity). Higher similarity = closer match."""
        e = self.embed(face_img)
        if e is None:
            return None, 0.0
        sims = self.templates @ e
        i = int(sims.argmax())
        s = float(sims[i])
        name = self.labels.get(i)
        return (name if s >= self.threshold else None), s


def FaceRecognizer():
    """Recognizer chosen by config.RECOGNIZER."""
    return ArcFaceRecognizer() if C.RECOGNIZER == "arcface" else LBPHRecognizer()


# ------------------------------------------------------ stable decision
class StableDecision:
    """Accept a name only when it wins most of the recent votes."""

    def __init__(self):
        self.votes = deque(maxlen=C.WINDOW)

    def push(self, name):
        self.votes.append(name or UNKNOWN)

    def reset(self):
        self.votes.clear()

    def result(self):
        n = len(self.votes)
        if n < C.MIN_FRAMES:
            return "scanning", None
        top, count = Counter(self.votes).most_common(1)[0]
        if count / n >= C.VOTE_RATIO:
            return ("unknown", None) if top == UNKNOWN else ("recognized", top)
        return "scanning", None


# ------------------------------------------------------------ attendance
class AttendanceLog:
    """CSV attendance, one row per student per day."""

    FIELDS = ["date", "time", "name", "method"]

    def __init__(self, path=C.ATTENDANCE_CSV):
        self.path = path
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.FIELDS)

    def rows(self):
        with open(self.path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def for_date(self, day):
        return [r for r in self.rows() if r["date"] == day]

    def is_marked(self, name, day):
        return any(r["name"] == name for r in self.for_date(day))

    def mark(self, name, method="Face"):
        """True if newly marked, False if already marked today."""
        now = datetime.now()
        day = now.strftime("%Y-%m-%d")
        if self.is_marked(name, day):
            return False
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([day, now.strftime("%H:%M:%S"), name, method])
        return True