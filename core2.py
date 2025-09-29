import cv2
import numpy as np

# بارگذاری طبقه‌بندی‌کننده صورت
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# خواندن تصویر
img = cv2.imread('image.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# تشخیص صورت‌ها
faces = face_cascade.detectMultiScale(gray, 1.1, 4)

for (x, y, w, h) in faces:
    # برش ناحیه صورت
    face_roi = gray[y:y+h, x:x+w]
    
    # تشخیص لبه روی صورت
    edges = cv2.Canny(face_roi, 50, 150)
    
    # نمایش نتیجه
    cv2.imshow(f'Face Edges {x}', edges)
    
    # ذخیره نتیجه
    cv2.imwrite(f'face_edges_{x}.jpg', edges)

cv2.waitKey(0)
cv2.destroyAllWindows()