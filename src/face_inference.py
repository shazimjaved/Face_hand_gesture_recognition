import cv2
import numpy as np
import tensorflow as tf
import json
from pathlib import Path
import sys
import time

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.face_landmarks import FaceLandmarkDetector
from src.face_model import FaceGestureModel
import config

class FaceGestureInference:
    """
    Real-time face gesture recognition inference
    """
    
    def __init__(self, model_path: str = "face_models/face_gesture_model.h5", 
                 class_names_path: str = "processed_face_data/class_names.json"):
        """
        Initialize the inference system
        
        Args:
            model_path: Path to the trained face gesture model
            class_names_path: Path to class names JSON file
        """
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        
        # Load class names
        with open(self.class_names_path, "r") as f:
            class_info = json.load(f)
            self.class_names = class_info["class_names"]
            self.num_classes = class_info["num_classes"]
        
        # Initialize face detector
        self.detector = FaceLandmarkDetector()
        
        # Load model
        self.model = FaceGestureModel(num_classes=self.num_classes)
        self.model.load_model(str(self.model_path))
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        
        # Prediction history for smoothing
        self.prediction_history = []
        self.history_size = 5
        
        # Confidence threshold
        self.confidence_threshold = 0.7
        
        print(f"Face gesture inference initialized with {self.num_classes} classes:")
        for i, name in enumerate(self.class_names):
            print(f"  {i}: {name}")
    
    def predict_gesture(self, landmarks: np.ndarray) -> tuple:
        """
        Predict face gesture from landmarks
        
        Args:
            landmarks: Face landmarks array
            
        Returns:
            Tuple of (predicted_class, confidence, class_name)
        """
        if landmarks is None:
            return None, 0.0, "No Face"
        
        # Normalize landmarks
        normalized_landmarks = self.detector.normalize_landmarks(landmarks)
        
        # Reshape for model input (478, 3)
        if normalized_landmarks.shape != (478, 3):
            return None, 0.0, "Invalid Shape"
        
        # Flatten landmarks for model input (478, 3) -> (1434,)
        flattened_landmarks = normalized_landmarks.flatten().reshape(1, -1)
        
        # Make prediction
        predicted_class, confidence = self.model.predict(flattened_landmarks)
        
        # Get class name
        class_name = self.class_names[predicted_class] if predicted_class < len(self.class_names) else "Unknown"
        
        return predicted_class, confidence, class_name
    
    def smooth_predictions(self, prediction: tuple) -> tuple:
        """
        Smooth predictions using history
        
        Args:
            prediction: Current prediction (class, confidence, name)
            
        Returns:
            Smoothed prediction
        """
        if prediction[0] is None:
            return prediction
        
        # Add to history
        self.prediction_history.append(prediction[0])
        
        # Keep only recent predictions
        if len(self.prediction_history) > self.history_size:
            self.prediction_history.pop(0)
        
        # Get most common prediction
        if len(self.prediction_history) > 0:
            smoothed_class = max(set(self.prediction_history), key=self.prediction_history.count)
            smoothed_name = self.class_names[smoothed_class]
            return smoothed_class, prediction[1], smoothed_name
        
        return prediction
    
    def draw_results(self, frame: np.ndarray, prediction: tuple) -> np.ndarray:
        """
        Draw prediction results on frame
        
        Args:
            frame: Input frame
            prediction: Prediction tuple (class, confidence, name)
            
        Returns:
            Frame with results drawn
        """
        if prediction[0] is None:
            cv2.putText(frame, "No Face Detected", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame
        
        class_idx, confidence, class_name = prediction
        
        # Draw prediction
        color = (0, 255, 0) if confidence > self.confidence_threshold else (0, 255, 255)
        
        cv2.putText(frame, f"Gesture: {class_name}", (10, 30), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.3f}", (10, 60), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw confidence bar
        bar_width = 200
        bar_height = 20
        bar_x, bar_y = 10, 90
        
        # Background bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                     (100, 100, 100), -1)
        
        # Confidence bar
        filled_width = int(bar_width * confidence)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), 
                     color, -1)
        
        # Border
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                     (255, 255, 255), 2)
        
        # Add instructions
        cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def run_inference(self):
        """Run real-time face gesture inference"""
        print("Starting face gesture inference...")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                continue
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect face landmarks
            landmarks = self.detector.detect_landmarks(frame)
            
            # Draw landmarks if detected
            if landmarks is not None:
                frame = self.detector.draw_landmarks(frame, landmarks)
            
            # Predict gesture
            prediction = self.predict_gesture(landmarks)
            
            # Smooth predictions
            smoothed_prediction = self.smooth_predictions(prediction)
            
            # Draw results
            frame = self.draw_results(frame, smoothed_prediction)
            
            # Show frame
            cv2.imshow('Face Gesture Recognition', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self._cleanup()
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.release()
        print("Face gesture inference stopped.")

def main():
    """Main function to run face gesture inference"""
    try:
        inference = FaceGestureInference()
        inference.run_inference()
    except KeyboardInterrupt:
        print("\nInference interrupted by user.")
    except Exception as e:
        print(f"Error during inference: {e}")

if __name__ == "__main__":
    main()
