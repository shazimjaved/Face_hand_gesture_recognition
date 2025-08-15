import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from pathlib import Path
import sys
import time

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from utils.fast_visualization import FastVisualizer
from src.inference import HandGestureRecognizer
from src.face_inference import FaceGestureInference
import config

def test_gesture_recognition():
    """Test gesture recognition functionality"""
    print("Testing Gesture Recognition System...")
    
    # Test hand gesture recognition
    try:
        hand_recognizer = HandGestureRecognizer()
        print("✅ Hand gesture recognizer loaded successfully")
        
        # Test with dummy landmarks
        dummy_landmarks = np.random.rand(21, 3)  # 21 hand landmarks
        dummy_landmarks_flat = dummy_landmarks.flatten().reshape(1, -1)
        
        # Test prediction
        prediction = hand_recognizer.model.predict(dummy_landmarks_flat, verbose=0)
        class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][class_idx])
        
        gesture_name = hand_recognizer.gesture_names[class_idx] if class_idx < len(hand_recognizer.gesture_names) else f"Class {class_idx}"
        print(f"✅ Hand gesture prediction: {gesture_name} (confidence: {confidence:.2f})")
        
    except Exception as e:
        print(f"❌ Hand gesture recognition error: {e}")
    
    # Test face gesture recognition
    try:
        face_recognizer = FaceGestureInference()
        print("✅ Face gesture recognizer loaded successfully")
        
        # Test with dummy landmarks
        dummy_face_landmarks = np.random.rand(468, 3)  # 468 face landmarks
        dummy_face_landmarks_flat = dummy_face_landmarks.flatten().reshape(1, -1)
        
        # Test prediction
        prediction = face_recognizer.model.predict(dummy_face_landmarks_flat)
        class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][class_idx])
        
        gesture_name = face_recognizer.class_names[class_idx] if class_idx < len(face_recognizer.class_names) else f"Class {class_idx}"
        print(f"✅ Face gesture prediction: {gesture_name} (confidence: {confidence:.2f})")
        
    except Exception as e:
        print(f"❌ Face gesture recognition error: {e}")
    
    # Test visualization
    try:
        visualizer = FastVisualizer()
        print("✅ Fast visualizer loaded successfully")
        
        # Test with dummy frame
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        test_frame = visualizer.create_fast_overlay(
            frame=dummy_frame,
            hand_gesture="Test Hand",
            face_gesture="Test Face",
            hand_confidence=0.85,
            face_confidence=0.92
        )
        print("✅ Visualization test passed")
        
    except Exception as e:
        print(f"❌ Visualization error: {e}")

def simple_gesture_demo():
    """Simple gesture demo with performance monitoring"""
    print("\nStarting Simple Gesture Demo...")
    
    # Initialize MediaPipe
    mp_hands = mp.solutions.hands
    mp_face_mesh = mp.solutions.face_mesh
    
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.3,
        model_complexity=0
    )
    
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.3,
        refine_landmarks=False
    )
    
    # Initialize recognizers
    try:
        hand_recognizer = HandGestureRecognizer()
        face_recognizer = FaceGestureInference()
        visualizer = FastVisualizer()
        visualizer.set_performance_mode('fast')  # Use fastest mode
    except Exception as e:
        print(f"Error initializing recognizers: {e}")
        return
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("Simple Gesture Demo started!")
    print("Press 'q' to quit")
    
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame
        frame = cv2.flip(frame, 1)
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process hands
        hand_results = hands.process(rgb_frame)
        hand_landmarks = hand_results.multi_hand_landmarks
        hand_gesture = None
        hand_confidence = 0.0
        
        if hand_landmarks:
            for hand_landmark in hand_landmarks:
                landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmark.landmark])
                try:
                    prediction = hand_recognizer.model.predict(landmarks.flatten().reshape(1, -1), verbose=0)
                    class_idx = np.argmax(prediction[0])
                    hand_confidence = float(prediction[0][class_idx])
                    hand_gesture = hand_recognizer.gesture_names[class_idx] if class_idx < len(hand_recognizer.gesture_names) else f"Class {class_idx}"
                except Exception as e:
                    pass
        
        # Process face
        face_results = face_mesh.process(rgb_frame)
        face_landmarks = face_results.multi_face_landmarks
        face_gesture = None
        face_confidence = 0.0
        
        if face_landmarks:
            for face_landmark in face_landmarks:
                landmarks = np.array([[lm.x, lm.y, lm.z] for lm in face_landmark.landmark])
                try:
                    prediction = face_recognizer.model.predict(landmarks.flatten().reshape(1, -1))
                    class_idx = np.argmax(prediction[0])
                    face_confidence = float(prediction[0][class_idx])
                    face_gesture = face_recognizer.class_names[class_idx] if class_idx < len(face_recognizer.class_names) else f"Class {class_idx}"
                except Exception as e:
                    pass
        
        # Create overlay
        frame = visualizer.create_fast_overlay(
            frame=frame,
            hand_landmarks=hand_landmarks,
            face_landmarks=face_landmarks,
            hand_gesture=hand_gesture,
            face_gesture=face_gesture,
            hand_confidence=hand_confidence,
            face_confidence=face_confidence,
            show_landmarks=True,
            show_labels=True
        )
        
        # Calculate FPS
        fps_counter += 1
        current_time = time.time()
        if current_time - fps_start_time >= 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_start_time = current_time
        
        # Draw FPS
        fps_color = (0, 255, 0) if current_fps > 15 else (0, 255, 255) if current_fps > 10 else (0, 0, 255)
        cv2.putText(frame, f"FPS: {current_fps}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, fps_color, 2)
        
        # Draw gesture info
        if hand_gesture:
            cv2.putText(frame, f"Hand: {hand_gesture} ({hand_confidence:.2f})", 
                       (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if face_gesture:
            cv2.putText(frame, f"Face: {face_gesture} ({face_confidence:.2f})", 
                       (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frame
        cv2.imshow('Simple Gesture Demo', frame)
        
        # Handle key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Simple Gesture Demo stopped.")

if __name__ == "__main__":
    # Test gesture recognition
    test_gesture_recognition()
    
    # Run simple demo
    simple_gesture_demo()


