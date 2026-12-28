import face
import cv2 as cv

app = face.load_model()

capture = cv.VideoCapture(0,cv.CAP_DSHOW)
capture2 = cv.VideoCapture(0, cv.CAP_DSHOW)

ret1, frame1 = capture.read()
ret2, frame2 = capture2.read()

s1 = face.similarity(face.get_embeddings(app.get(frame1)), face.get_embeddings(app.get(frame2)))
print(s1)