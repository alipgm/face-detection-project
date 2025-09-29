import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe with higher sensitivity
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=1,  # Use model 1 for longer range (better for full-body images)
    min_detection_confidence=0.3  # Lower threshold for more detections
)

def detect_faces_high_sensitivity(image_path):
    # Read image
    image = cv2.imread(image_path)
    print(f"📊 Image size: {image.shape}")
    
    # Resize image if too large (can help with detection)
    height, width = image.shape[:2]
    if width > 1000:
        scale = 1000 / width
        new_width = 1000
        new_height = int(height * scale)
        image = cv2.resize(image, (new_width, new_height))
        print(f"🔄 Resized to: {image.shape}")
    
    # Convert to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process with MediaPipe
    results = face_detection.process(rgb_image)
    
    if results.detections:
        print(f"🎉 Found {len(results.detections)} face(s) with high sensitivity!")
        
        # Create output image with bounding boxes
        output_image = image.copy()
        
        for i, detection in enumerate(results.detections):
            # Get bounding box
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = output_image.shape
            x = int(bboxC.xmin * w)
            y = int(bboxC.ymin * h)
            width = int(bboxC.width * w)
            height = int(bboxC.height * h)
            
            # Draw bounding box
            cv2.rectangle(output_image, (x, y), (x+width, y+height), (0, 255, 0), 2)
            cv2.putText(output_image, f'Face {i+1}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Extract and process face
            face_roi = image[y:y+height, x:x+width]
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray_face, 50, 150)
            
            # Display results
            cv2.imshow(f'Face {i+1}', face_roi)
            cv2.imshow(f'Edges {i+1}', edges)
            
            # Save results
            cv2.imwrite(f'face_{i+1}.jpg', face_roi)
            cv2.imwrite(f'edges_{i+1}.jpg', edges)
        
        # Show original image with bounding boxes
        cv2.imshow('Detected Faces', output_image)
        cv2.imwrite('detected_faces.jpg', output_image)
        
        print("⏳ Press any key to close windows...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    else:
        print("❌ Still no faces detected. Trying alternative methods...")
        try_alternative_methods(image)

def try_alternative_methods(image):
    """Try other face detection methods"""
    print("\n🔄 Trying alternative detection methods...")
    
    # Method 1: OpenCV Haar Cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect faces with different parameters
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=3,  # Lower for more detections
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    if len(faces) > 0:
        print(f"✅ OpenCV found {len(faces)} face(s)!")
        
        output_image = image.copy()
        for i, (x, y, w, h) in enumerate(faces):
            cv2.rectangle(output_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(output_image, f'Face {i+1}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Extract and process face
            face_roi = image[y:y+h, x:x+w]
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray_face, 50, 150)
            
            cv2.imshow(f'OpenCV Face {i+1}', face_roi)
            cv2.imshow(f'OpenCV Edges {i+1}', edges)
        
        cv2.imshow('OpenCV Detected Faces', output_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("❌ OpenCV also found no faces.")
        print("\n💡 Suggestions:")
        print("1. Try a different image with clearer faces")
        print("2. Ensure faces are facing forward")
        print("3. Check lighting conditions")
        print("4. Try cropping the image to focus on face areas")

# Run the detection
image_path = r'C:\Users\Admin\Desktop\computer vision\HW1\image1.jpg'
detect_faces_high_sensitivity(image_path)