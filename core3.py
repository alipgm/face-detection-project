import cv2
import numpy as np

img = cv2.imread('image.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

all_edges = cv2.Canny(gray, 50, 150)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
faces = face_cascade.detectMultiScale(gray, 1.1, 4)

mask = np.zeros_like(all_edges)
for (x, y, w, h) in faces:
    cv2.rectangle(mask, (x, y), (x+w, y+h), 255, -1)

face_edges = cv2.bitwise_and(all_edges, all_edges, mask=mask)


cv2.imshow('Original', img)
cv2.imshow('All Edges', all_edges)
cv2.imshow('Face Edges Only', face_edges)
cv2.waitKey(0)
cv2.destroyAllWindows()