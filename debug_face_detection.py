import cv2
import numpy as np
import mediapipe as mp
import json
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from utils.face_landmarks import FaceLandmarkDetector
from utils.hand_landmarks import HandLandmarkDetector
import config

def test_face_detection():
    """Test face detection with detailed debugging"""
    print("Testing face detection...")
    
    # Initialize detectors
    face_detector = FaceLandmarkDetector(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.3,  # Lower threshold for testing
        min_tracking_confidence=0.3
    )
    
    hand_detector = HandLandmarkDetector()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
    
    print("Camera initialized. Press 'q' to quit, 's' to save debug image")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            continue
        
        frame_count += 1
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Test face detection
        face_results = face_detector.detect(frame)
        face_landmarks = face_detector.detect_landmarks(frame)
        
        # Test hand detection
        hand_results = hand_detector.process(frame)
        hand_landmarks = hand_detector.detect_landmarks(frame)
        
        # Debug information
        debug_info = []
        debug_info.append(f"Frame: {frame_count}")
        debug_info.append(f"Frame shape: {frame.shape}")
        
        # Face detection info
        if face_results.multi_face_landmarks:
            debug_info.append(f"Faces detected: {len(face_results.multi_face_landmarks)}")
            if face_landmarks is not None:
                debug_info.append(f"Face landmarks shape: {face_landmarks.shape}")
            else:
                debug_info.append("Face landmarks: None")
        else:
            debug_info.append("No faces detected")
        
        # Hand detection info
        if hand_results.multi_hand_landmarks:
            debug_info.append(f"Hands detected: {len(hand_results.multi_hand_landmarks)}")
            if hand_landmarks is not None:
                debug_info.append(f"Hand landmarks shape: {hand_landmarks.shape}")
            else:
                debug_info.append("Hand landmarks: None")
        else:
            debug_info.append("No hands detected")
        
        # Draw debug info on frame
        y_offset = 30
        for info in debug_info:
            cv2.putText(frame, info, (10, y_offset), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            y_offset += 20
        
        # Draw landmarks if detected
        if face_landmarks is not None:
            frame = face_detector.draw_landmarks(frame, face_landmarks)
            cv2.putText(frame, "FACE DETECTED", (10, frame.shape[0] - 60), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if hand_landmarks is not None:
            frame = hand_detector.draw_landmarks(frame, hand_landmarks)
            cv2.putText(frame, "HAND DETECTED", (10, frame.shape[0] - 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Face Detection Debug', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save debug image
            filename = f"debug_frame_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved debug image: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    face_detector.release()
    hand_detector.release()
    print("Debug test completed.")

if __name__ == "__main__":
    test_face_detection()
