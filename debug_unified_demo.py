import cv2
import numpy as np
import tensorflow as tf
import json
from pathlib import Path
import sys
import time

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from utils.hand_landmarks import HandLandmarkDetector
from utils.face_landmarks import FaceLandmarkDetector
from src.model import HandGestureModel
from src.face_model import FaceGestureModel
import config

class DebugUnifiedGestureRecognition:
    """
    Debug version of unified hand and face gesture recognition system
    """
    
    def __init__(self):
        """Initialize the debug gesture recognition system"""
        # Load hand gesture model
        self.hand_model_path = Path("models/hand_gesture_model.h5")
        self.hand_class_names_path = Path("processed_data/class_names.json")
        
        if self.hand_model_path.exists() and self.hand_class_names_path.exists():
            try:
                with open(self.hand_class_names_path, "r") as f:
                    hand_class_info = json.load(f)
                    self.hand_class_names = hand_class_info
                    self.hand_num_classes = len(hand_class_info)
                
                self.hand_model = HandGestureModel(num_classes=self.hand_num_classes)
                self.hand_model.load_model(str(self.hand_model_path))
                self.hand_model_loaded = True
                print(f"Hand gesture model loaded with {self.hand_num_classes} classes")
            except Exception as e:
                print(f"Error loading hand model: {e}")
                self.hand_model_loaded = False
        else:
            self.hand_model_loaded = False
            print("Hand gesture model not found, skipping hand recognition")
        
        # Load face gesture model
        self.face_model_path = Path("face_models/face_gesture_model_468.h5")
        self.face_class_names_path = Path("processed_face_data/class_names.json")
        
        if self.face_model_path.exists() and self.face_class_names_path.exists():
            try:
                with open(self.face_class_names_path, "r") as f:
                    face_class_info = json.load(f)
                    self.face_class_names = face_class_info["class_names"]
                    self.face_num_classes = face_class_info["num_classes"]
                
                self.face_model = FaceGestureModel(num_classes=self.face_num_classes)
                self.face_model.load_model(str(self.face_model_path))
                self.face_model_loaded = True
                print(f"Face gesture model loaded with {self.face_num_classes} classes")
                print(f"Face classes: {self.face_class_names}")
            except Exception as e:
                print(f"Error loading face model: {e}")
                self.face_model_loaded = False
        else:
            self.face_model_loaded = False
            print("Face gesture model not found, skipping face recognition")
        
        # Initialize detectors
        self.hand_detector = HandLandmarkDetector()
        self.face_detector = FaceLandmarkDetector(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        
        # Debug settings
        self.confidence_threshold = 0.3  # Very low threshold for debugging
        self.show_hand_landmarks = True
        self.show_face_landmarks = True
        
        print("Debug unified gesture recognition system initialized!")
    
    def predict_hand_gesture(self, landmarks: np.ndarray) -> tuple:
        """Predict hand gesture from landmarks"""
        if not self.hand_model_loaded or landmarks is None:
            return None, 0.0, "No Hand"
        
        try:
            # Normalize landmarks
            normalized_landmarks = self.hand_detector.normalize_landmarks(landmarks)
            
            # Make prediction
            predicted_class, confidence = self.hand_model.predict(normalized_landmarks)
            
            # Get class name
            class_name = self.hand_class_names[predicted_class] if predicted_class < len(self.hand_class_names) else "Unknown"
            
            return predicted_class, confidence, class_name
        except Exception as e:
            print(f"Error predicting hand gesture: {e}")
            return None, 0.0, "Error"
    
    def predict_face_gesture(self, landmarks: np.ndarray) -> tuple:
        """Predict face gesture from landmarks"""
        if not self.face_model_loaded:
            return None, 0.0, "Model Not Loaded"
        
        if landmarks is None:
            return None, 0.0, "No Face"
        
        try:
            # Check if we have the correct number of landmarks (468 or 478)
            if landmarks.shape not in [(468, 3), (478, 3)]:
                print(f"Face landmarks shape mismatch: {landmarks.shape}, expected (468, 3) or (478, 3)")
                return None, 0.0, "Invalid Shape"
            
            # If we have 478 landmarks, take only the first 468 (standard MediaPipe face mesh)
            if landmarks.shape == (478, 3):
                landmarks = landmarks[:468, :]
            
            # Normalize landmarks
            normalized_landmarks = self.face_detector.normalize_landmarks(landmarks)
            
            # Flatten landmarks for model input (468, 3) -> (1404,)
            flattened_landmarks = normalized_landmarks.flatten().reshape(1, -1)
            
            # Make prediction
            predicted_class, confidence = self.face_model.predict(flattened_landmarks)
            
            # Get class name
            class_name = self.face_class_names[predicted_class] if predicted_class < len(self.face_class_names) else "Unknown"
            
            return predicted_class, confidence, class_name
        except Exception as e:
            print(f"Error predicting face gesture: {e}")
            import traceback
            traceback.print_exc()
            return None, 0.0, "Error"
    
    def draw_debug_info(self, frame: np.ndarray, hand_landmarks, face_landmarks, hand_prediction: tuple, face_prediction: tuple):
        """Draw comprehensive debug information on frame"""
        debug_info = []
        
        # Model status
        debug_info.append(f"Hand Model: {'Loaded' if self.hand_model_loaded else 'Not Loaded'}")
        debug_info.append(f"Face Model: {'Loaded' if self.face_model_loaded else 'Not Loaded'}")
        debug_info.append(f"Confidence Threshold: {self.confidence_threshold}")
        
        # Landmark detection info
        if hand_landmarks is not None:
            debug_info.append(f"Hand Landmarks: {hand_landmarks.shape}")
        else:
            debug_info.append("Hand Landmarks: None")
        
        if face_landmarks is not None:
            debug_info.append(f"Face Landmarks: {face_landmarks.shape}")
        else:
            debug_info.append("Face Landmarks: None")
        
        # Prediction results
        if hand_prediction[0] is not None:
            debug_info.append(f"Hand: {hand_prediction[2]} (conf: {hand_prediction[1]:.3f})")
        else:
            debug_info.append(f"Hand: {hand_prediction[2]}")
        
        if face_prediction[0] is not None:
            debug_info.append(f"Face: {face_prediction[2]} (conf: {face_prediction[1]:.3f})")
        else:
            debug_info.append(f"Face: {face_prediction[2]}")
        
        # Draw debug info
        y_offset = 30
        for i, info in enumerate(debug_info):
            color = (255, 255, 0)  # Yellow for debug info
            cv2.putText(frame, info, (10, y_offset + i * 20), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def run_demo(self):
        """Run the debug gesture recognition demo"""
        print("Starting debug unified gesture recognition demo...")
        print("Controls:")
        print("  'q' - Quit")
        print("  'h' - Toggle hand landmarks")
        print("  'f' - Toggle face landmarks")
        
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                continue
            
            frame_count += 1
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect hand landmarks
            hand_landmarks = None
            if self.hand_model_loaded:
                hand_landmarks = self.hand_detector.detect_landmarks(frame)
                if hand_landmarks is not None and self.show_hand_landmarks:
                    frame = self.hand_detector.draw_landmarks(frame, hand_landmarks)
            
            # Detect face landmarks
            face_landmarks = None
            if self.face_model_loaded:
                face_landmarks = self.face_detector.detect_landmarks(frame)
                if face_landmarks is not None and self.show_face_landmarks:
                    frame = self.face_detector.draw_landmarks(frame, face_landmarks)
            
            # Predict gestures
            hand_prediction = self.predict_hand_gesture(hand_landmarks)
            face_prediction = self.predict_face_gesture(face_landmarks)
            
            # Draw debug information
            self.draw_debug_info(frame, hand_landmarks, face_landmarks, hand_prediction, face_prediction)
            
            # Draw main results
            if hand_prediction[0] is not None:
                class_idx, confidence, class_name = hand_prediction
                color = (0, 255, 0) if confidence > self.confidence_threshold else (0, 255, 255)
                cv2.putText(frame, f"HAND: {class_name}", (10, frame.shape[0] - 80), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                cv2.putText(frame, "HAND: No Detection", (10, frame.shape[0] - 80), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if face_prediction[0] is not None:
                class_idx, confidence, class_name = face_prediction
                color = (255, 0, 0) if confidence > self.confidence_threshold else (255, 255, 0)
                cv2.putText(frame, f"FACE: {class_name}", (10, frame.shape[0] - 50), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                cv2.putText(frame, "FACE: No Detection", (10, frame.shape[0] - 50), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Add frame count
            cv2.putText(frame, f"Frame: {frame_count}", (10, frame.shape[0] - 20), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Debug Unified Gesture Recognition', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('h'):
                self.show_hand_landmarks = not self.show_hand_landmarks
                print(f"Hand landmarks: {'ON' if self.show_hand_landmarks else 'OFF'}")
            elif key == ord('f'):
                self.show_face_landmarks = not self.show_face_landmarks
                print(f"Face landmarks: {'ON' if self.show_face_landmarks else 'OFF'}")
        
        self._cleanup()
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.hand_detector.release()
        self.face_detector.release()
        print("Debug unified gesture recognition demo stopped.")

def main():
    """Main function to run debug unified gesture recognition demo"""
    try:
        demo = DebugUnifiedGestureRecognition()
        demo.run_demo()
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")
    except Exception as e:
        print(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
