from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASET_DIR = BASE / "dataset"
MODEL_DIR = BASE / "model"
META_PATH = MODEL_DIR / "meta.json"          # labels + automatic threshold
ATTENDANCE_CSV = BASE / "attendance.csv"
SCAN_LOG = BASE / "scan.log"
VISITS_CSV = BASE / "visits.csv"

# "arcface" = InsightFace embeddings (accurate)
# "lbph"    = the proposal's classic LBPH model
RECOGNIZER = "arcface"
MODEL_PATH = MODEL_DIR / ("arcface.npz" if RECOGNIZER == "arcface" else "lbph.yml")

CAMERA_INDEX = 0
FACE_SIZE = (200, 200)       # LBPH input size
STORED_SIZE = 256            # stored face image size (px)
FACE_PAD = 0.35              # padding around the Haar box
PHOTOS_PER_STUDENT = 30
MAX_PHOTOS_PER_STUDENT = 120
CAPTURE_INTERVAL = 0.25      # seconds between photos (command-line registration)
MIN_FACE = 80                # smallest face width (px) accepted
RECOGNIZE_EVERY = 2          # scan: run recognition every N frames

# stable decision: a name must win this share of the last WINDOW votes
WINDOW = 10
MIN_FRAMES = 7
VOTE_RATIO = 0.7

DEFAULT_THRESHOLD = 70.0           # LBPH fallback (distance)
ARCFACE_DEFAULT_THRESHOLD = 0.42   # ArcFace fallback (similarity)
THRESHOLD_OVERRIDE = None          # force a value in the ACTIVE recognizer's scale

# fingerprint attendance from the student's phone
ACCOUNTS_PATH = BASE / "accounts.json"     # Student ID -> name, password hash
HOTSPOT_SUBNET = "192.168.137.0/24"        # Windows Mobile Hotspot
FINGERPRINT_WINDOW = 120                   # seconds the teacher's approval lasts
