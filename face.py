import numpy as np
from insightface.app import FaceAnalysis

app = None


def load_model():
    global app
    app = FaceAnalysis(name='buffalo_l',
                       allowed_modules=['detection', 'recognition'],
                       providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    return app


def get_embedding(frame):
    faces = app.get(frame)
    if len(faces) != 1:
        return None
    f = faces[0]
    return f.normed_embedding, f.bbox.astype(int)


def similarity(a, b):
    return float(np.dot(a, b))


def match(emb, matrix, thresh):
    if len(matrix) == 0:
        return None
    scores = np.asarray(matrix) @ emb
    i = int(scores.argmax())
    return (i, float(scores[i])) if scores[i] > thresh else None