import cv2
import numpy as np
import tensorflow as tf
import json
from pathlib import Path
import sys
import time
from collections import deque
import threading

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.face_landmarks import FaceLandmarkDetector
from src.enhanced_face_model import EnhancedFaceGestureModel
import config

class EnhancedFaceGestureInference:
    """
    Enhanced real-time face gesture recognition inference with optimized performance
    """
    
    def __init__(self, model_path: str = "enhanced_face_models/enhanced_face_model.h5", 
                 class_names_path: str = "processed_face_data/class_names.json",
                 use_enhanced_model: bool = True):
        """
        Initialize the enhanced inference system
        
        Args:
            model_path: Path to the trained enhanced face gesture model
            class_names_path: Path to class names JSON file
            use_enhanced_model: Whether to use enhanced model or fallback to original
        """
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.use_enhanced_model = use_enhanced_model
        
        # Load class names
        try:
            with open(self.class_names_path, "r") as f:
                class_info = json.load(f)
                self.class_names = class_info["class_names"]
                self.num_classes = class_info["num_classes"]
        except Exception as e:
            print(f"Error loading class names: {e}")
            # Fallback class names
            self.class_names = ["neutral", "smile", "frown", "wink_left", "wink_right", "mouth_open"]
            self.num_classes = len(self.class_names)
        
        # Initialize enhanced face detector with optimized settings
        self.detector = FaceLandmarkDetector(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.3,  # Lower threshold for better detection
            min_tracking_confidence=0.3
        )
        
        # Load enhanced model
        self.model = None
        self.load_model()
        
        # Initialize camera with optimized settings
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        # Optimize camera settings for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size for lower latency
        
        # Enhanced prediction history for better smoothing
        self.prediction_history = deque(maxlen=7)  # Increased history size
        self.confidence_history = deque(maxlen=7)
        
        # Adaptive confidence threshold
        self.confidence_threshold = 0.6  # Slightly lower for better detection
        self.min_confidence_threshold = 0.4
        self.max_confidence_threshold = 0.8
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Threading for better performance
        self.processing_thread = None
        self.latest_prediction = (None, 0.0, "No Face")
        self.prediction_lock = threading.Lock()
        
        # Debug and visualization settings
        self.show_landmarks = True
        self.show_fps = True
        self.show_confidence_bar = True
        self.debug_mode = False
        
        print(f"Enhanced face gesture inference initialized with {self.num_classes} classes:")
        for i, name in enumerate(self.class_names):
            print(f"  {i}: {name}")
        print(f"Model type: {'Enhanced' if self.use_enhanced_model else 'Original'}")
    
    def load_model(self):
        """Load the appropriate model based on availability"""
        try:
            if self.use_enhanced_model and self.model_path.exists():
                # Load enhanced model
                self.model = EnhancedFaceGestureModel(num_classes=self.num_classes)
                self.model.load_model(str(self.model_path))
                print(f"Enhanced face gesture model loaded from {self.model_path}")
            else:
                # Fallback to original model
                fallback_path = "face_models/face_gesture_model_468.h5"
                if Path(fallback_path).exists():
                    from src.face_model import FaceGestureModel
                    self.model = FaceGestureModel(num_classes=self.num_classes)
                    self.model.load_model(fallback_path)
                    print(f"Fallback face gesture model loaded from {fallback_path}")
                else:
                    raise FileNotFoundError("No face gesture model found")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def predict_gesture_enhanced(self, landmarks: np.ndarray) -> tuple:
        """
        Enhanced face gesture prediction with better error handling
        
        Args:
            landmarks: Face landmarks array
            
        Returns:
            Tuple of (predicted_class, confidence, class_name)
        """
        if landmarks is None:
            return None, 0.0, "No Face"
        
        try:
            # Validate landmark shape
            if landmarks.shape not in [(468, 3), (478, 3)]:
                if self.debug_mode:
                    print(f"Invalid landmark shape: {landmarks.shape}")
                return None, 0.0, "Invalid Shape"
            
            # Normalize landmarks
            normalized_landmarks = self.detector.normalize_landmarks(landmarks)
            
            # Ensure correct shape for model input
            if normalized_landmarks.shape == (478, 3):
                normalized_landmarks = normalized_landmarks[:468, :]
            
            # Make prediction using appropriate method
            if isinstance(self.model, EnhancedFaceGestureModel):
                predicted_class, confidence = self.model.predict_fast(normalized_landmarks)
            else:
                # Fallback for original model
                flattened_landmarks = normalized_landmarks.flatten().reshape(1, -1)
                predicted_class, confidence = self.model.predict(flattened_landmarks)
            
            # Get class name
            class_name = self.class_names[predicted_class] if predicted_class < len(self.class_names) else "Unknown"
            
            return predicted_class, confidence, class_name
            
        except Exception as e:
            if self.debug_mode:
                print(f"Error in gesture prediction: {e}")
            return None, 0.0, "Error"
    
    def adaptive_smoothing(self, prediction: tuple) -> tuple:
        """
        Adaptive prediction smoothing based on confidence and history
        
        Args:
            prediction: Current prediction (class, confidence, name)
            
        Returns:
            Smoothed prediction
        """
        if prediction[0] is None:
            return prediction
        
        class_idx, confidence, class_name = prediction
        
        # Add to history
        self.prediction_history.append(class_idx)
        self.confidence_history.append(confidence)
        
        # Adaptive confidence threshold based on recent performance
        if len(self.confidence_history) >= 3:
            avg_confidence = np.mean(list(self.confidence_history)[-3:])
            if avg_confidence > 0.8:
                self.confidence_threshold = min(self.confidence_threshold + 0.01, self.max_confidence_threshold)
            elif avg_confidence < 0.6:
                self.confidence_threshold = max(self.confidence_threshold - 0.01, self.min_confidence_threshold)
        
        # Get most common prediction with confidence weighting
        if len(self.prediction_history) >= 3:
            # Count recent predictions with confidence weighting
            recent_predictions = list(self.prediction_history)[-5:]
            recent_confidences = list(self.confidence_history)[-5:]
            
            # Weighted voting
            vote_counts = {}
            for pred, conf in zip(recent_predictions, recent_confidences):
                if pred not in vote_counts:
                    vote_counts[pred] = 0
                vote_counts[pred] += conf
            
            # Get prediction with highest weighted votes
            if vote_counts:
                smoothed_class = max(vote_counts, key=vote_counts.get)
                smoothed_name = self.class_names[smoothed_class]
                return smoothed_class, confidence, smoothed_name
        
        return prediction
    
    def draw_enhanced_results(self, frame: np.ndarray, prediction: tuple) -> np.ndarray:
        """
        Enhanced visualization with better UI and performance metrics
        
        Args:
            frame: Input frame
            prediction: Prediction tuple (class, confidence, name)
            
        Returns:
            Frame with enhanced results drawn
        """
        # Update FPS counter
        self.fps_counter += 1
        if time.time() - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = time.time()
        
        if prediction[0] is None:
            # No face detected
            cv2.putText(frame, "No Face Detected", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            class_idx, confidence, class_name = prediction
            
            # Determine color based on confidence
            if confidence > self.confidence_threshold:
                color = (0, 255, 0)  # Green for high confidence
            elif confidence > self.min_confidence_threshold:
                color = (0, 255, 255)  # Yellow for medium confidence
            else:
                color = (0, 165, 255)  # Orange for low confidence
            
            # Draw main prediction
            cv2.putText(frame, f"Gesture: {class_name}", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Confidence: {confidence:.3f}", (10, 60), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Draw confidence threshold
            cv2.putText(frame, f"Threshold: {self.confidence_threshold:.3f}", (10, 90), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw confidence bar
            if self.show_confidence_bar:
                self.draw_confidence_bar(frame, confidence, color)
        
        # Draw FPS
        if self.show_fps:
            cv2.putText(frame, f"FPS: {self.current_fps}", (frame.shape[1] - 100, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw debug info
        if self.debug_mode:
            self.draw_debug_info(frame, prediction)
        
        # Draw controls
        cv2.putText(frame, "Press 'q' to quit, 'h' to toggle landmarks, 'f' to toggle FPS, 'd' to toggle debug", 
                  (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame
    
    def draw_confidence_bar(self, frame: np.ndarray, confidence: float, color: tuple):
        """Draw enhanced confidence bar"""
        bar_width = 250
        bar_height = 25
        bar_x, bar_y = 10, 120
        
        # Background bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                     (100, 100, 100), -1)
        
        # Confidence bar
        filled_width = int(bar_width * confidence)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), 
                     color, -1)
        
        # Threshold line
        threshold_x = bar_x + int(bar_width * self.confidence_threshold)
        cv2.line(frame, (threshold_x, bar_y), (threshold_x, bar_y + bar_height), 
                (255, 255, 255), 2)
        
        # Border
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), 
                     (255, 255, 255), 2)
        
        # Confidence percentage
        cv2.putText(frame, f"{confidence:.1%}", (bar_x + bar_width + 10, bar_y + 18), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def draw_debug_info(self, frame: np.ndarray, prediction: tuple):
        """Draw debug information"""
        debug_info = [
            f"Model: {'Enhanced' if isinstance(self.model, EnhancedFaceGestureModel) else 'Original'}",
            f"History Size: {len(self.prediction_history)}",
            f"Confidence Threshold: {self.confidence_threshold:.3f}",
            f"Camera Resolution: {frame.shape[1]}x{frame.shape[0]}"
        ]
        
        if prediction[0] is not None:
            debug_info.append(f"Raw Prediction: {prediction}")
        
        # Draw debug info in bottom left
        y_offset = frame.shape[0] - 150
        for i, info in enumerate(debug_info):
            cv2.putText(frame, info, (10, y_offset + i * 15), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    def run_enhanced_inference(self):
        """Run enhanced real-time face gesture inference"""
        print("Starting enhanced face gesture inference...")
        print("Controls:")
        print("  'q' - Quit")
        print("  'h' - Toggle landmarks")
        print("  'f' - Toggle FPS display")
        print("  'd' - Toggle debug mode")
        print("  'c' - Toggle confidence bar")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to grab frame")
                    continue
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect face landmarks
                landmarks = self.detector.detect_landmarks(frame)
                
                # Draw landmarks if enabled
                if landmarks is not None and self.show_landmarks:
                    frame = self.detector.draw_landmarks(frame, landmarks)
                
                # Predict gesture
                prediction = self.predict_gesture_enhanced(landmarks)
                
                # Apply adaptive smoothing
                smoothed_prediction = self.adaptive_smoothing(prediction)
                
                # Draw enhanced results
                frame = self.draw_enhanced_results(frame, smoothed_prediction)
                
                # Show frame
                cv2.imshow('Enhanced Face Gesture Recognition', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('h'):
                    self.show_landmarks = not self.show_landmarks
                    print(f"Landmarks: {'ON' if self.show_landmarks else 'OFF'}")
                elif key == ord('f'):
                    self.show_fps = not self.show_fps
                    print(f"FPS display: {'ON' if self.show_fps else 'OFF'}")
                elif key == ord('d'):
                    self.debug_mode = not self.debug_mode
                    print(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
                elif key == ord('c'):
                    self.show_confidence_bar = not self.show_confidence_bar
                    print(f"Confidence bar: {'ON' if self.show_confidence_bar else 'OFF'}")
        
        except KeyboardInterrupt:
            print("\nInference interrupted by user.")
        except Exception as e:
            print(f"Error during inference: {e}")
        finally:
            self._cleanup()
    
    def _cleanup(self):
        """Clean up resources"""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        if self.detector is not None:
            self.detector.release()
        print("Enhanced face gesture inference stopped.")

def main():
    """Main function to run enhanced face gesture inference"""
    try:
        inference = EnhancedFaceGestureInference()
        inference.run_enhanced_inference()
    except Exception as e:
        print(f"Error starting enhanced inference: {e}")

if __name__ == "__main__":
    main()
