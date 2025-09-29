from mtcnn import MTCNN
import cv2
import numpy as np

def detect_face_edges_mtcnn(image_path):
    # Load image
    image = cv2.imread(image_path)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Initialize MTCNN
    detector = MTCNN()
    
    # Detect faces
    faces = detector.detect_faces(rgb_image)
    
    for i, face in enumerate(faces):
        # Get bounding box
        x, y, width, height = face['box']
        x, y = max(0, x), max(0, y)
        
        # Extract face ROI
        face_roi = image[y:y+height, x:x+width]
        
        # Apply edge detection
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_face, 50, 150)
        
        # Display
        cv2.imshow(f'Face {i+1}', face_roi)
        cv2.imshow(f'Edges {i+1}', edges)
        
        # Save results
        cv2.imwrite(f'face_mtcnn_{i+1}.jpg', face_roi)
        cv2.imwrite(f'edges_mtcnn_{i+1}.jpg', edges)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Usage
detect_face_edges_mtcnn('image1.jpg')