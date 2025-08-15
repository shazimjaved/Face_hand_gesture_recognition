import cv2
import numpy as np
import tensorflow as tf
import json
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from utils.face_landmarks import FaceLandmarkDetector
from src.face_model import FaceGestureModel

def test_face_model():
    """Test the face model with sample data"""
    print("Testing face model...")
    
    # Load face class names
    face_class_names_path = Path("processed_face_data/class_names.json")
    if not face_class_names_path.exists():
        print("Face class names file not found!")
        return
    
    with open(face_class_names_path, "r") as f:
        face_class_info = json.load(f)
        face_class_names = face_class_info["class_names"]
        face_num_classes = face_class_info["num_classes"]
    
    print(f"Face classes: {face_class_names}")
    print(f"Number of classes: {face_num_classes}")
    
    # Load face model
    face_model_path = Path("face_models/face_gesture_model_468.h5")
    if not face_model_path.exists():
        print("Face model file not found!")
        return
    
    try:
        face_model = FaceGestureModel(num_classes=face_num_classes)
        face_model.load_model(str(face_model_path))
        print("Face model loaded successfully!")
    except Exception as e:
        print(f"Error loading face model: {e}")
        return
    
    # Initialize face detector
    face_detector = FaceLandmarkDetector(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    )
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Camera opened. Press 'q' to quit, 's' to save test image")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            continue
        
        frame_count += 1
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect face landmarks
        face_landmarks = face_detector.detect_landmarks(frame)
        
        # Draw landmarks if detected
        if face_landmarks is not None:
            frame = face_detector.draw_landmarks(frame, face_landmarks)
            
            # Test prediction
            try:
                # Check shape
                if face_landmarks.shape in [(468, 3), (478, 3)]:
                    # If we have 478 landmarks, take only the first 468
                    if face_landmarks.shape == (478, 3):
                        face_landmarks = face_landmarks[:468, :]
                    # Normalize landmarks
                    normalized_landmarks = face_detector.normalize_landmarks(face_landmarks)
                    
                    # Flatten landmarks
                    flattened_landmarks = normalized_landmarks.flatten().reshape(1, -1)
                    
                    # Make prediction
                    predicted_class, confidence = face_model.predict(flattened_landmarks)
                    
                    # Get class name
                    class_name = face_class_names[predicted_class] if predicted_class < len(face_class_names) else "Unknown"
                    
                    # Display results
                    cv2.putText(frame, f"Face: {class_name}", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Confidence: {confidence:.3f}", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame, f"Class ID: {predicted_class}", (10, 90), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    print(f"Frame {frame_count}: {class_name} (confidence: {confidence:.3f})")
                else:
                    cv2.putText(frame, f"Invalid shape: {face_landmarks.shape}", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            except Exception as e:
                cv2.putText(frame, f"Prediction error: {str(e)[:30]}", (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                print(f"Prediction error: {e}")
        else:
            cv2.putText(frame, "No face detected", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Add frame count
        cv2.putText(frame, f"Frame: {frame_count}", (10, frame.shape[0] - 20), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show frame
        cv2.imshow('Face Model Test', frame)
        
        # Handle key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save test image
            filename = f"face_test_frame_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved test image: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    face_detector.release()
    print("Face model test completed.")

if __name__ == "__main__":
    test_face_model()
