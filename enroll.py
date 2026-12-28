import cv2 as cv
import face
import numpy as np
import db

name = input("Enter Name: ").strip()

app = face.load_model()
averages = list()
for _ in range(0,3):  
    capture = cv.VideoCapture(0, cv.CAP_DSHOW)
    istrue, frame = capture.read()
    if istrue == False:
        continue
    averages.append(face.get_embeddings(app.get(frame)))
        

average = np.mean(averages, axis= 0)

norm = np.linalg.norm(average, axis=-1, keepdims=True)
norm_emb = average / np.maximum(norm, 1e-12)

db.add_student(name, norm_emb)