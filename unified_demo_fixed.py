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

class UnifiedGestureRecognitionFixed:
    """
    Fixed unified hand and face gesture recognition system
    """
    
    def __init__(self, 
                 hand_model_path: str = "models/hand_gesture_model.h5",
                 face_model_path: str = "face_models/face_gesture_model_468.h5",
                 hand_class_names_path: str = "processed_data/class_names.json",
                 face_class_names_path: str = "processed_face_data/class_names.json"):
        """
        Initialize the unified gesture recognition system
        
        Args:
            hand_model_path: Path to the trained hand gesture model
            face_model_path: Path to the trained face gesture model
            hand_class_names_path: Path to hand gesture class names
            face_class_names_path: Path to face gesture class names
        """
        # Load hand gesture model
        self.hand_model_path = Path(hand_model_path)
        self.hand_class_names_path = Path(hand_class_names_path)
        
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
        self.face_model_path = Path(face_model_path)
        self.face_class_names_path = Path(face_class_names_path)
        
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
            except Exception as e:
                print(f"Error loading face model: {e}")
                self.face_model_loaded = False
        else:
            self.face_model_loaded = False
            print("Face gesture model not found, skipping face recognition")
        
        # Initialize detectors with lower confidence thresholds
        self.hand_detector = HandLandmarkDetector()
        self.face_detector = FaceLandmarkDetector(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.3,  # Lower threshold for better detection
            min_tracking_confidence=0.3
        )
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        
        # Prediction history for smoothing
        self.hand_prediction_history = []
        self.face_prediction_history = []
        self.history_size = 5
        
        # Lower confidence thresholds for better detection
        self.confidence_threshold = 0.5  # Lowered from 0.7
        
        # Display settings
        self.show_hand_landmarks = True
        self.show_face_landmarks = True
        
        # Debug mode
        self.debug_mode = True
        
        print("Fixed unified gesture recognition system initialized!")
    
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
            if self.debug_mode:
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
                if self.debug_mode:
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
            if self.debug_mode:
                print(f"Error predicting face gesture: {e}")
                import traceback
                traceback.print_exc()
            return None, 0.0, "Error"
    
    def smooth_predictions(self, prediction: tuple, history: list) -> tuple:
        """Smooth predictions using history"""
        if prediction[0] is None:
            return prediction
        
        # Add to history
        history.append(prediction[0])
        
        # Keep only recent predictions
        if len(history) > self.history_size:
            history.pop(0)
        
        # Get most common prediction
        if len(history) > 0:
            smoothed_class = max(set(history), key=history.count)
            # Return the smoothed prediction with the original confidence and class name
            return smoothed_class, prediction[1], prediction[2]
        
        return prediction
    
    def draw_results(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple) -> np.ndarray:
        """Draw prediction results on frame"""
        # Draw hand gesture results (top left)
        if hand_prediction[0] is not None:
            class_idx, confidence, class_name = hand_prediction
            color = (0, 255, 0) if confidence > self.confidence_threshold else (0, 255, 255)
            
            cv2.putText(frame, f"Hand: {class_name}", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Conf: {confidence:.3f}", (10, 55), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            cv2.putText(frame, "No Hand Detected", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw face gesture results (top right)
        if face_prediction[0] is not None:
            class_idx, confidence, class_name = face_prediction
            color = (255, 0, 0) if confidence > self.confidence_threshold else (255, 255, 0)
            
            # Calculate position for right-aligned text
            text = f"Face: {class_name}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = frame.shape[1] - text_size[0] - 10
            
            cv2.putText(frame, text, (text_x, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Conf: {confidence:.3f}", (text_x, 55), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            text = "No Face Detected"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = frame.shape[1] - text_size[0] - 10
            
            cv2.putText(frame, text, (text_x, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw combined gesture interpretation
        self.draw_combined_interpretation(frame, hand_prediction, face_prediction)
        
        # Draw debug info if enabled
        if self.debug_mode:
            self.draw_debug_info(frame, hand_prediction, face_prediction)
        
        # Draw controls
        cv2.putText(frame, "Press 'q' to quit, 'h' to toggle hand landmarks, 'f' to toggle face landmarks, 'd' to toggle debug", 
                  (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame
    
    def draw_debug_info(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple):
        """Draw debug information on frame"""
        debug_info = []
        debug_info.append(f"Hand Model: {'Loaded' if self.hand_model_loaded else 'Not Loaded'}")
        debug_info.append(f"Face Model: {'Loaded' if self.face_model_loaded else 'Not Loaded'}")
        debug_info.append(f"Confidence Threshold: {self.confidence_threshold}")
        
        if hand_prediction[0] is not None:
            debug_info.append(f"Hand Raw: {hand_prediction}")
        if face_prediction[0] is not None:
            debug_info.append(f"Face Raw: {face_prediction}")
        
        # Draw debug info in bottom left
        y_offset = frame.shape[0] - 120
        for i, info in enumerate(debug_info):
            cv2.putText(frame, info, (10, y_offset + i * 15), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    def draw_combined_interpretation(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple):
        """Draw combined interpretation of hand and face gestures"""
        hand_gesture = hand_prediction[2] if hand_prediction[0] is not None else "None"
        face_gesture = face_prediction[2] if face_prediction[0] is not None else "None"
        
        # Create interpretation based on combinations
        interpretation = self.get_gesture_interpretation(hand_gesture, face_gesture)
        
        # Draw interpretation in center bottom
        text = f"Combined: {interpretation}"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        text_y = frame.shape[0] - 50
        
        cv2.putText(frame, text, (text_x, text_y), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    def get_gesture_interpretation(self, hand_gesture: str, face_gesture: str) -> str:
        """Get interpretation of combined hand and face gestures"""
        # Define gesture combinations and their meanings
        combinations = {
            ("thumbs_up", "smile"): "Positive Feedback",
            ("thumbs_up", "neutral"): "Approval",
            ("thumbs_up", "frown"): "Sarcastic Approval",
            ("fist", "frown"): "Disagreement",
            ("fist", "smile"): "Playful Disagreement",
            ("peace_sign", "smile"): "Peace and Joy",
            ("peace_sign", "wink_left"): "Playful Peace",
            ("peace_sign", "wink_right"): "Playful Peace",
            ("pointing", "neutral"): "Directing Attention",
            ("pointing", "mouth_open"): "Surprised Pointing",
            ("open_palm", "smile"): "Welcoming",
            ("open_palm", "neutral"): "Open to Discussion",
            ("open_palm", "frown"): "Reluctant Acceptance"
        }
        
        # Check for exact combination
        if (hand_gesture, face_gesture) in combinations:
            return combinations[(hand_gesture, face_gesture)]
        
        # Check for partial matches
        if hand_gesture != "None" and face_gesture != "None":
            return f"{hand_gesture} + {face_gesture}"
        elif hand_gesture != "None":
            return f"Hand: {hand_gesture}"
        elif face_gesture != "None":
            return f"Face: {face_gesture}"
        else:
            return "No Gestures Detected"
    
    def run_demo(self):
        """Run the unified gesture recognition demo"""
        print("Starting fixed unified gesture recognition demo...")
        print("Controls:")
        print("  'q' - Quit")
        print("  'h' - Toggle hand landmarks")
        print("  'f' - Toggle face landmarks")
        print("  'd' - Toggle debug mode")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                continue
            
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
            
            # Smooth predictions
            smoothed_hand = self.smooth_predictions(hand_prediction, self.hand_prediction_history)
            smoothed_face = self.smooth_predictions(face_prediction, self.face_prediction_history)
            
            # Draw results
            frame = self.draw_results(frame, smoothed_hand, smoothed_face)
            
            # Show frame
            cv2.imshow('Fixed Unified Gesture Recognition', frame)
            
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
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode
                print(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
        
        self._cleanup()
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.hand_detector.release()
        self.face_detector.release()
        print("Fixed unified gesture recognition demo stopped.")

def main():
    """Main function to run fixed unified gesture recognition demo"""
    try:
        demo = UnifiedGestureRecognitionFixed()
        demo.run_demo()
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")
    except Exception as e:
        print(f"Error during demo: {e}")

if __name__ == "__main__":
    main()
