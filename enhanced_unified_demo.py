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
sys.path.append(str(Path(__file__).parent))

from utils.hand_landmarks import HandLandmarkDetector
from utils.face_landmarks import FaceLandmarkDetector
from src.model import HandGestureModel
from src.enhanced_face_model import EnhancedFaceGestureModel
from src.face_model import FaceGestureModel
import config

class EnhancedUnifiedGestureRecognition:
    """
    Enhanced unified hand and face gesture recognition system
    with improved performance and accuracy
    """
    
    def __init__(self, 
                 hand_model_path: str = "models/hand_gesture_model.h5",
                 face_model_path: str = "enhanced_face_models/enhanced_face_model.h5",
                 hand_class_names_path: str = "processed_data/class_names.json",
                 face_class_names_path: str = "processed_face_data/class_names.json"):
        """
        Initialize the enhanced unified gesture recognition system
        
        Args:
            hand_model_path: Path to the trained hand gesture model
            face_model_path: Path to the trained enhanced face gesture model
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
        
        # Load enhanced face gesture model
        self.face_model_path = Path(face_model_path)
        self.face_class_names_path = Path(face_class_names_path)
        
        if self.face_class_names_path.exists():
            try:
                with open(self.face_class_names_path, "r") as f:
                    face_class_info = json.load(f)
                    self.face_class_names = face_class_info["class_names"]
                    self.face_num_classes = face_class_info["num_classes"]
                
                # Try to load enhanced model first, fallback to original
                if self.face_model_path.exists():
                    self.face_model = EnhancedFaceGestureModel(num_classes=self.face_num_classes)
                    self.face_model.load_model(str(self.face_model_path))
                    self.face_model_type = "Enhanced"
                    print(f"Enhanced face gesture model loaded with {self.face_num_classes} classes")
                else:
                    # Fallback to original model
                    fallback_path = "face_models/face_gesture_model_468.h5"
                    if Path(fallback_path).exists():
                        self.face_model = FaceGestureModel(num_classes=self.face_num_classes)
                        self.face_model.load_model(fallback_path)
                        self.face_model_type = "Original"
                        print(f"Original face gesture model loaded with {self.face_num_classes} classes")
                    else:
                        raise FileNotFoundError("No face gesture model found")
                
                self.face_model_loaded = True
            except Exception as e:
                print(f"Error loading face model: {e}")
                self.face_model_loaded = False
        else:
            self.face_model_loaded = False
            print("Face gesture model not found, skipping face recognition")
        
        # Initialize enhanced detectors with optimized settings for speed
        self.hand_detector = HandLandmarkDetector()
        self.face_detector = FaceLandmarkDetector(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,  # Higher threshold for faster detection
            min_tracking_confidence=0.5
        )
        
        # Initialize camera with optimized settings
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        # Optimize camera settings for maximum speed
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Lower resolution for speed
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size for lower latency
        
        # Reduced prediction history for faster response
        self.hand_prediction_history = deque(maxlen=3)  # Reduced for speed
        self.face_prediction_history = deque(maxlen=3)  # Reduced for speed
        self.hand_confidence_history = deque(maxlen=3)  # Reduced for speed
        self.face_confidence_history = deque(maxlen=3)  # Reduced for speed
        
        # Optimized confidence thresholds for speed
        self.hand_confidence_threshold = 0.5  # Lowered for faster detection
        self.face_confidence_threshold = 0.5  # Lowered for faster detection
        self.min_confidence_threshold = 0.3
        self.max_confidence_threshold = 0.9
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        self.frame_times = deque(maxlen=10)  # Reduced for faster updates
        
        # Display settings
        self.show_hand_landmarks = True
        self.show_face_landmarks = True
        self.show_fps = True
        self.show_confidence_bars = True
        self.debug_mode = False
        
        # Gesture combination tracking
        self.last_combined_gesture = "No Gestures"
        self.gesture_stability_counter = 0
        self.gesture_stability_threshold = 2  # Reduced for faster response
        
        # Enhanced visual quality settings
        self.enhanced_visualization = True
        self.landmark_colors = {
            'hand_primary': (240, 240, 240),    # Off-white for all hand landmarks
            'hand_secondary': (240, 240, 240),  # Off-white for all hand landmarks
            'hand_accent': (240, 240, 240),     # Off-white for all hand landmarks
            'face_primary': (240, 240, 240),    # Off-white for all face landmarks
            'face_secondary': (240, 240, 240),  # Off-white for all face landmarks
            'face_accent': (240, 240, 240),     # Off-white for all face landmarks
            'text_primary': (255, 255, 255),    # White
            'text_secondary': (200, 200, 200),  # Light gray
            'background': (0, 0, 0)             # Black
        }
        
        print("Enhanced unified gesture recognition system initialized!")
        print(f"Hand Model: {'Loaded' if self.hand_model_loaded else 'Not Loaded'}")
        print(f"Face Model: {self.face_model_type if self.face_model_loaded else 'Not Loaded'}")
    
    def predict_hand_gesture_enhanced(self, landmarks: np.ndarray) -> tuple:
        """Enhanced hand gesture prediction with better error handling"""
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
    
    def predict_face_gesture_enhanced(self, landmarks: np.ndarray) -> tuple:
        """Enhanced face gesture prediction with better error handling"""
        if not self.face_model_loaded:
            return None, 0.0, "Model Not Loaded"
        
        if landmarks is None:
            return None, 0.0, "No Face"
        
        try:
            # Validate landmark shape
            if landmarks.shape not in [(468, 3), (478, 3)]:
                if self.debug_mode:
                    print(f"Face landmarks shape mismatch: {landmarks.shape}")
                return None, 0.0, "Invalid Shape"
            
            # Normalize landmarks
            normalized_landmarks = self.face_detector.normalize_landmarks(landmarks)
            
            # Ensure correct shape for model input
            if normalized_landmarks.shape == (478, 3):
                normalized_landmarks = normalized_landmarks[:468, :]
            
            # Make prediction using appropriate method
            if isinstance(self.face_model, EnhancedFaceGestureModel):
                predicted_class, confidence = self.face_model.predict_fast(normalized_landmarks)
            else:
                # Fallback for original model
                flattened_landmarks = normalized_landmarks.flatten().reshape(1, -1)
                predicted_class, confidence = self.face_model.predict(flattened_landmarks)
            
            # Get class name
            class_name = self.face_class_names[predicted_class] if predicted_class < len(self.face_class_names) else "Unknown"
            
            return predicted_class, confidence, class_name
        except Exception as e:
            if self.debug_mode:
                print(f"Error predicting face gesture: {e}")
            return None, 0.0, "Error"
    
    def adaptive_smoothing(self, prediction: tuple, history: deque, confidence_history: deque) -> tuple:
        """Enhanced adaptive prediction smoothing"""
        if prediction[0] is None:
            return prediction
        
        class_idx, confidence, class_name = prediction
        
        # Add to history
        history.append(class_idx)
        confidence_history.append(confidence)
        
        # Adaptive confidence threshold based on recent performance
        if len(confidence_history) >= 3:
            avg_confidence = np.mean(list(confidence_history)[-3:])
            if avg_confidence > 0.8:
                # Increase threshold for high confidence
                pass
            elif avg_confidence < 0.6:
                # Decrease threshold for low confidence
                pass
        
        # Get most common prediction with confidence weighting
        if len(history) >= 3:
            # Count recent predictions with confidence weighting
            recent_predictions = list(history)[-5:]
            recent_confidences = list(confidence_history)[-5:]
            
            # Weighted voting
            vote_counts = {}
            for pred, conf in zip(recent_predictions, recent_confidences):
                if pred not in vote_counts:
                    vote_counts[pred] = 0
                vote_counts[pred] += conf
            
            # Get prediction with highest weighted votes
            if vote_counts:
                smoothed_class = max(vote_counts, key=vote_counts.get)
                # Return the smoothed prediction with the original confidence and class name
                return smoothed_class, confidence, class_name
        
        return prediction
    
    def get_enhanced_gesture_interpretation(self, hand_gesture: str, face_gesture: str) -> str:
        """Enhanced gesture combination interpretation with more sophisticated logic"""
        # Define comprehensive gesture combinations and their meanings
        combinations = {
            ("thumbs_up", "smile"): "Positive Feedback",
            ("thumbs_up", "neutral"): "Approval",
            ("thumbs_up", "frown"): "Sarcastic Approval",
            ("thumbs_up", "wink_left"): "Playful Approval",
            ("thumbs_up", "wink_right"): "Playful Approval",
            ("fist", "frown"): "Disagreement",
            ("fist", "smile"): "Playful Disagreement",
            ("fist", "neutral"): "Determination",
            ("peace_sign", "smile"): "Peace and Joy",
            ("peace_sign", "wink_left"): "Playful Peace",
            ("peace_sign", "wink_right"): "Playful Peace",
            ("peace_sign", "neutral"): "Peace",
            ("pointing", "neutral"): "Directing Attention",
            ("pointing", "mouth_open"): "Surprised Pointing",
            ("pointing", "smile"): "Friendly Pointing",
            ("open_palm", "smile"): "Welcoming",
            ("open_palm", "neutral"): "Open to Discussion",
            ("open_palm", "frown"): "Reluctant Acceptance",
            ("open_palm", "wink_left"): "Playful Welcome",
            ("open_palm", "wink_right"): "Playful Welcome"
        }
        
        # Check for exact combination
        if (hand_gesture, face_gesture) in combinations:
            return combinations[(hand_gesture, face_gesture)]
        
        # Check for partial matches with priority
        if hand_gesture != "None" and face_gesture != "None":
            # Try to find partial matches
            for (h, f), meaning in combinations.items():
                if hand_gesture == h or face_gesture == f:
                    return f"{hand_gesture} + {face_gesture}"
            return f"{hand_gesture} + {face_gesture}"
        elif hand_gesture != "None":
            return f"Hand: {hand_gesture}"
        elif face_gesture != "None":
            return f"Face: {face_gesture}"
        else:
            return "No Gestures Detected"
    
    def draw_enhanced_hand_landmarks(self, frame: np.ndarray, landmarks) -> np.ndarray:
        """Draw hand landmarks with optimized speed and off-white color"""
        if landmarks is None:
            return frame
        
        # Get MediaPipe results for drawing
        results = self.hand_detector.process(frame)
        if not results.multi_hand_landmarks:
            return frame
        
        hand_landmarks = results.multi_hand_landmarks[0]
        h, w = frame.shape[:2]
        
        # Optimized drawing with off-white color
        connections = self.hand_detector.mp_hands.HAND_CONNECTIONS
        
        # Draw connections with off-white color
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]
            
            start_point = hand_landmarks.landmark[start_idx]
            end_point = hand_landmarks.landmark[end_idx]
            
            start_px = int(start_point.x * w)
            start_py = int(start_point.y * h)
            end_px = int(end_point.x * w)
            end_py = int(end_point.y * h)
            
            # Single line drawing for speed
            cv2.line(frame, (start_px, start_py), (end_px, end_py), 
                    self.landmark_colors['hand_primary'], 2, cv2.LINE_AA)
        
        # Draw landmarks with off-white color
        for landmark in hand_landmarks.landmark:
            px = int(landmark.x * w)
            py = int(landmark.y * h)
            
            # Single circle drawing for speed
            cv2.circle(frame, (px, py), 4, self.landmark_colors['hand_primary'], -1, cv2.LINE_AA)
        
        return frame
    
    def draw_enhanced_face_landmarks(self, frame: np.ndarray, landmarks) -> np.ndarray:
        """Draw face landmarks with optimized speed and off-white color"""
        if landmarks is None:
            return frame
        
        # Get MediaPipe results for drawing
        results = self.face_detector.detect(frame)
        if not results.multi_face_landmarks:
            return frame
        
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Optimized face mesh drawing with off-white color
        connections = self.face_detector.mp_face_mesh.FACEMESH_TESSELATION
        
        # Draw mesh with off-white color
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]
            
            start_point = face_landmarks.landmark[start_idx]
            end_point = face_landmarks.landmark[end_idx]
            
            start_px = int(start_point.x * w)
            start_py = int(start_point.y * h)
            end_px = int(end_point.x * w)
            end_py = int(end_point.y * h)
            
            # Single line drawing for speed
            cv2.line(frame, (start_px, start_py), (end_px, end_py), 
                    self.landmark_colors['face_primary'], 1, cv2.LINE_AA)
        
        # Draw key facial features with off-white color
        # Eyes
        left_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        right_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # Draw eyes with off-white color
        for eye_indices in [left_eye_indices, right_eye_indices]:
            for idx in eye_indices:
                point = face_landmarks.landmark[idx]
                px = int(point.x * w)
                py = int(point.y * h)
                
                # Single circle drawing for speed
                cv2.circle(frame, (px, py), 3, self.landmark_colors['face_primary'], -1, cv2.LINE_AA)
        
        # Mouth
        mouth_indices = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        for idx in mouth_indices:
            point = face_landmarks.landmark[idx]
            px = int(point.x * w)
            py = int(point.y * h)
            
            # Single circle drawing for speed
            cv2.circle(frame, (px, py), 3, self.landmark_colors['face_primary'], -1, cv2.LINE_AA)
        
        return frame

    def predict_hand_gesture_enhanced(self, landmarks: np.ndarray) -> tuple:
        """Enhanced hand gesture prediction with better error handling"""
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
    
    def predict_face_gesture_enhanced(self, landmarks: np.ndarray) -> tuple:
        """Enhanced face gesture prediction with better error handling"""
        if not self.face_model_loaded:
            return None, 0.0, "Model Not Loaded"
        
        if landmarks is None:
            return None, 0.0, "No Face"
        
        try:
            # Validate landmark shape
            if landmarks.shape not in [(468, 3), (478, 3)]:
                if self.debug_mode:
                    print(f"Face landmarks shape mismatch: {landmarks.shape}")
                return None, 0.0, "Invalid Shape"
            
            # Normalize landmarks
            normalized_landmarks = self.face_detector.normalize_landmarks(landmarks)
            
            # Ensure correct shape for model input
            if normalized_landmarks.shape == (478, 3):
                normalized_landmarks = normalized_landmarks[:468, :]
            
            # Make prediction using appropriate method
            if isinstance(self.face_model, EnhancedFaceGestureModel):
                predicted_class, confidence = self.face_model.predict_fast(normalized_landmarks)
            else:
                # Fallback for original model
                flattened_landmarks = normalized_landmarks.flatten().reshape(1, -1)
                predicted_class, confidence = self.face_model.predict(flattened_landmarks)
            
            # Get class name
            class_name = self.face_class_names[predicted_class] if predicted_class < len(self.face_class_names) else "Unknown"
            
            return predicted_class, confidence, class_name
        except Exception as e:
            if self.debug_mode:
                print(f"Error predicting face gesture: {e}")
            return None, 0.0, "Error"
    
    def adaptive_smoothing(self, prediction: tuple, history: deque, confidence_history: deque) -> tuple:
        """Enhanced adaptive prediction smoothing"""
        if prediction[0] is None:
            return prediction
        
        class_idx, confidence, class_name = prediction
        
        # Add to history
        history.append(class_idx)
        confidence_history.append(confidence)
        
        # Adaptive confidence threshold based on recent performance
        if len(confidence_history) >= 3:
            avg_confidence = np.mean(list(confidence_history)[-3:])
            if avg_confidence > 0.8:
                # Increase threshold for high confidence
                pass
            elif avg_confidence < 0.6:
                # Decrease threshold for low confidence
                pass
        
        # Get most common prediction with confidence weighting
        if len(history) >= 3:
            # Count recent predictions with confidence weighting
            recent_predictions = list(history)[-5:]
            recent_confidences = list(confidence_history)[-5:]
            
            # Weighted voting
            vote_counts = {}
            for pred, conf in zip(recent_predictions, recent_confidences):
                if pred not in vote_counts:
                    vote_counts[pred] = 0
                vote_counts[pred] += conf
            
            # Get prediction with highest weighted votes
            if vote_counts:
                smoothed_class = max(vote_counts, key=vote_counts.get)
                # Return the smoothed prediction with the original confidence and class name
                return smoothed_class, confidence, class_name
        
        return prediction
    
    def get_enhanced_gesture_interpretation(self, hand_gesture: str, face_gesture: str) -> str:
        """Enhanced gesture combination interpretation with more sophisticated logic"""
        # Define comprehensive gesture combinations and their meanings
        combinations = {
            ("thumbs_up", "smile"): "Positive Feedback",
            ("thumbs_up", "neutral"): "Approval",
            ("thumbs_up", "frown"): "Sarcastic Approval",
            ("thumbs_up", "wink_left"): "Playful Approval",
            ("thumbs_up", "wink_right"): "Playful Approval",
            ("fist", "frown"): "Disagreement",
            ("fist", "smile"): "Playful Disagreement",
            ("fist", "neutral"): "Determination",
            ("peace_sign", "smile"): "Peace and Joy",
            ("peace_sign", "wink_left"): "Playful Peace",
            ("peace_sign", "wink_right"): "Playful Peace",
            ("peace_sign", "neutral"): "Peace",
            ("pointing", "neutral"): "Directing Attention",
            ("pointing", "mouth_open"): "Surprised Pointing",
            ("pointing", "smile"): "Friendly Pointing",
            ("open_palm", "smile"): "Welcoming",
            ("open_palm", "neutral"): "Open to Discussion",
            ("open_palm", "frown"): "Reluctant Acceptance",
            ("open_palm", "wink_left"): "Playful Welcome",
            ("open_palm", "wink_right"): "Playful Welcome"
        }
        
        # Check for exact combination
        if (hand_gesture, face_gesture) in combinations:
            return combinations[(hand_gesture, face_gesture)]
        
        # Check for partial matches with priority
        if hand_gesture != "None" and face_gesture != "None":
            # Try to find partial matches
            for (h, f), meaning in combinations.items():
                if hand_gesture == h or face_gesture == f:
                    return f"{hand_gesture} + {face_gesture}"
            return f"{hand_gesture} + {face_gesture}"
        elif hand_gesture != "None":
            return f"Hand: {hand_gesture}"
        elif face_gesture != "None":
            return f"Face: {face_gesture}"
        else:
            return "No Gestures Detected"

    def draw_confidence_bar(self, frame: np.ndarray, confidence: float, color: tuple, x: int, y: int, label: str):
        """Draw confidence bar with optimized speed"""
        bar_width = 150
        bar_height = 15
        
        # Background bar
        cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), 
                     (50, 50, 50), -1)
        
        # Confidence bar
        filled_width = int(bar_width * confidence)
        if filled_width > 0:
            cv2.rectangle(frame, (x, y), (x + filled_width, y + bar_height), 
                         color, -1)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), 
                     (255, 255, 255), 1)
        
        # Label
        cv2.putText(frame, label, (x, y - 5), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def draw_combined_interpretation(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple):
        """Draw enhanced combined interpretation with crystal clear styling"""
        hand_gesture = hand_prediction[2] if hand_prediction[0] is not None else "None"
        face_gesture = face_prediction[2] if face_prediction[0] is not None else "None"
        
        # Get interpretation
        interpretation = self.get_enhanced_gesture_interpretation(hand_gesture, face_gesture)
        
        # Check for gesture stability
        if interpretation == self.last_combined_gesture:
            self.gesture_stability_counter += 1
        else:
            self.gesture_stability_counter = 0
            self.last_combined_gesture = interpretation
        
        # Only show stable gestures
        if self.gesture_stability_counter >= self.gesture_stability_threshold:
            # Draw interpretation in center bottom with optimized styling
            text = f"Combined: {interpretation}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            text_x = (frame.shape[1] - text_size[0]) // 2
            text_y = frame.shape[0] - 80
            
            # Background rectangle
            padding = 15
            rect_x1 = text_x - padding
            rect_y1 = text_y - text_size[1] - padding
            rect_x2 = text_x + text_size[0] + padding
            rect_y2 = text_y + padding
            
            # Main background
            cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
            
            # Border
            cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), (255, 255, 255), 2)
            
            # Text
            cv2.putText(frame, text, (text_x, text_y), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    def draw_debug_info(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple):
        """Draw enhanced debug information with better styling"""
        debug_info = [
            f"Hand Model: {'Loaded' if self.hand_model_loaded else 'Not Loaded'}",
            f"Face Model: {self.face_model_type if self.face_model_loaded else 'Not Loaded'}",
            f"Hand Confidence Threshold: {self.hand_confidence_threshold:.3f}",
            f"Face Confidence Threshold: {self.face_confidence_threshold:.3f}",
            f"Gesture Stability: {self.gesture_stability_counter}/{self.gesture_stability_threshold}",
            f"Camera Resolution: {frame.shape[1]}x{frame.shape[0]}"
        ]
        
        if hand_prediction[0] is not None:
            debug_info.append(f"Hand Raw: {hand_prediction}")
        if face_prediction[0] is not None:
            debug_info.append(f"Face Raw: {face_prediction}")
        
        # Draw debug info in bottom left with enhanced styling
        y_offset = frame.shape[0] - 200
        for i, info in enumerate(debug_info):
            cv2.putText(frame, info, (10, y_offset + i * 15), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    def draw_enhanced_results(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple) -> np.ndarray:
        """Enhanced visualization with better UI and performance metrics"""
        # Update FPS counter
        self.fps_counter += 1
        if time.time() - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = time.time()
        
        # Draw hand gesture results (top left) with enhanced styling
        if hand_prediction[0] is not None:
            class_idx, confidence, class_name = hand_prediction
            color = (0, 255, 0) if confidence > self.hand_confidence_threshold else (0, 255, 255)
            
            # Text with optimized styling
            cv2.putText(frame, f"Hand: {class_name}", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Conf: {confidence:.3f}", (10, 55), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw confidence bar for hand
            if self.show_confidence_bars:
                self.draw_confidence_bar(frame, confidence, color, 10, 80, "Hand")
        else:
            cv2.putText(frame, "No Hand Detected", (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw face gesture results (top right) with enhanced styling
        if face_prediction[0] is not None:
            class_idx, confidence, class_name = face_prediction
            color = (255, 0, 0) if confidence > self.face_confidence_threshold else (255, 255, 0)
            
            # Calculate position for right-aligned text
            text = f"Face: {class_name}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = frame.shape[1] - text_size[0] - 10
            
            cv2.putText(frame, text, (text_x, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Conf: {confidence:.3f}", (text_x, 55), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw confidence bar for face
            if self.show_confidence_bars:
                self.draw_confidence_bar(frame, confidence, color, text_x, 80, "Face")
        else:
            text = "No Face Detected"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = frame.shape[1] - text_size[0] - 10
            
            cv2.putText(frame, text, (text_x, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw combined gesture interpretation
        self.draw_combined_interpretation(frame, hand_prediction, face_prediction)
        
        # Draw FPS with optimized styling
        if self.show_fps:
            cv2.putText(frame, f"FPS: {self.current_fps}", (frame.shape[1] - 100, frame.shape[0] - 50), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw model information with enhanced styling
        model_info = f"Hand: {'Loaded' if self.hand_model_loaded else 'None'}, Face: {self.face_model_type if self.face_model_loaded else 'None'}"
        cv2.putText(frame, model_info, (10, frame.shape[0] - 30), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw debug info if enabled
        if self.debug_mode:
            self.draw_debug_info(frame, hand_prediction, face_prediction)
        
        # Draw controls with enhanced styling
        cv2.putText(frame, "Press 'q' to quit, 'h' to toggle hand landmarks, 'f' to toggle face landmarks, 'd' to toggle debug", 
                  (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def draw_confidence_bar(self, frame: np.ndarray, confidence: float, color: tuple, x: int, y: int, label: str):
        """Draw confidence bar"""
        bar_width = 150
        bar_height = 15
        
        # Background bar
        cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), 
                     (100, 100, 100), -1)
        
        # Confidence bar
        filled_width = int(bar_width * confidence)
        cv2.rectangle(frame, (x, y), (x + filled_width, y + bar_height), 
                     color, -1)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height), 
                     (255, 255, 255), 1)
        
        # Label
        cv2.putText(frame, label, (x, y - 5), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    
    def draw_combined_interpretation(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple):
        """Draw enhanced combined interpretation"""
        hand_gesture = hand_prediction[2] if hand_prediction[0] is not None else "None"
        face_gesture = face_prediction[2] if face_prediction[0] is not None else "None"
        
        # Get interpretation
        interpretation = self.get_enhanced_gesture_interpretation(hand_gesture, face_gesture)
        
        # Check for gesture stability
        if interpretation == self.last_combined_gesture:
            self.gesture_stability_counter += 1
        else:
            self.gesture_stability_counter = 0
            self.last_combined_gesture = interpretation
        
        # Only show stable gestures
        if self.gesture_stability_counter >= self.gesture_stability_threshold:
            # Draw interpretation in center bottom with enhanced styling
            text = f"Combined: {interpretation}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            text_x = (frame.shape[1] - text_size[0]) // 2
            text_y = frame.shape[0] - 80
            
            # Draw background rectangle
            padding = 10
            cv2.rectangle(frame, 
                         (text_x - padding, text_y - text_size[1] - padding),
                         (text_x + text_size[0] + padding, text_y + padding),
                         (0, 0, 0), -1)
            
            # Draw text
            cv2.putText(frame, text, (text_x, text_y), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    def draw_debug_info(self, frame: np.ndarray, hand_prediction: tuple, face_prediction: tuple):
        """Draw enhanced debug information"""
        debug_info = [
            f"Hand Model: {'Loaded' if self.hand_model_loaded else 'Not Loaded'}",
            f"Face Model: {self.face_model_type if self.face_model_loaded else 'Not Loaded'}",
            f"Hand Confidence Threshold: {self.hand_confidence_threshold:.3f}",
            f"Face Confidence Threshold: {self.face_confidence_threshold:.3f}",
            f"Gesture Stability: {self.gesture_stability_counter}/{self.gesture_stability_threshold}",
            f"Camera Resolution: {frame.shape[1]}x{frame.shape[0]}"
        ]
        
        if hand_prediction[0] is not None:
            debug_info.append(f"Hand Raw: {hand_prediction}")
        if face_prediction[0] is not None:
            debug_info.append(f"Face Raw: {face_prediction}")
        
        # Draw debug info in bottom left
        y_offset = frame.shape[0] - 200
        for i, info in enumerate(debug_info):
            cv2.putText(frame, info, (10, y_offset + i * 15), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    def run_enhanced_demo(self):
        """Run the enhanced unified gesture recognition demo"""
        print("Starting enhanced unified gesture recognition demo...")
        print("Controls:")
        print("  'q' - Quit")
        print("  'h' - Toggle hand landmarks")
        print("  'f' - Toggle face landmarks")
        print("  'd' - Toggle debug mode")
        print("  'c' - Toggle confidence bars")
        print("  's' - Toggle FPS display")
        print("  'r' - Toggle video recording")
        
        # Video recording setup
        self.video_writer = None
        self.is_recording = True  # Start recording by default
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        self.video_output_path = str(output_dir / "output.mp4")
        
        try:
            while True:
                frame_start_time = time.time()
                
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to grab frame")
                    continue
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Initialize video writer after measuring actual FPS (defer until we have data)
                if self.video_writer is None and self.is_recording and self.current_fps > 0:
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    actual_fps = max(self.current_fps, 8)  # minimum 8 FPS
                    self.video_writer = cv2.VideoWriter(self.video_output_path, fourcc, float(actual_fps), (w, h))
                    print(f"Recording video to: {self.video_output_path} at {actual_fps} FPS")
                
                # Detect hand landmarks
                hand_landmarks = None
                if self.hand_model_loaded:
                    hand_landmarks = self.hand_detector.detect_landmarks(frame)
                    if hand_landmarks is not None and self.show_hand_landmarks:
                        frame = self.draw_enhanced_hand_landmarks(frame, hand_landmarks)
                
                # Detect face landmarks
                face_landmarks = None
                if self.face_model_loaded:
                    face_landmarks = self.face_detector.detect_landmarks(frame)
                    if face_landmarks is not None and self.show_face_landmarks:
                        frame = self.draw_enhanced_face_landmarks(frame, face_landmarks)
                
                # Predict gestures
                hand_prediction = self.predict_hand_gesture_enhanced(hand_landmarks)
                face_prediction = self.predict_face_gesture_enhanced(face_landmarks)
                
                # Apply adaptive smoothing
                smoothed_hand = self.adaptive_smoothing(hand_prediction, self.hand_prediction_history, self.hand_confidence_history)
                smoothed_face = self.adaptive_smoothing(face_prediction, self.face_prediction_history, self.face_confidence_history)
                
                # Draw enhanced results
                frame = self.draw_enhanced_results(frame, smoothed_hand, smoothed_face)
                
                # Calculate frame time
                frame_time = time.time() - frame_start_time
                self.frame_times.append(frame_time)
                
                # Write frame to video if recording
                if self.is_recording and self.video_writer is not None:
                    self.video_writer.write(frame)
                
                # Show recording indicator
                if self.is_recording:
                    cv2.circle(frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1)
                    cv2.putText(frame, "REC", (frame.shape[1] - 70, 35),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # Show frame
                cv2.imshow('Enhanced Unified Gesture Recognition', frame)
                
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
                elif key == ord('c'):
                    self.show_confidence_bars = not self.show_confidence_bars
                    print(f"Confidence bars: {'ON' if self.show_confidence_bars else 'OFF'}")
                elif key == ord('s'):
                    self.show_fps = not self.show_fps
                    print(f"FPS display: {'ON' if self.show_fps else 'OFF'}")
                elif key == ord('r'):
                    self.is_recording = not self.is_recording
                    if self.is_recording and self.video_writer is None:
                        h, w = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        actual_fps = max(self.current_fps, 8)
                        self.video_writer = cv2.VideoWriter(self.video_output_path, fourcc, float(actual_fps), (w, h))
                    print(f"Recording: {'ON' if self.is_recording else 'OFF'}")
        
        except KeyboardInterrupt:
            print("\nDemo interrupted by user.")
        except Exception as e:
            print(f"Error during demo: {e}")
        finally:
            self._cleanup()
    
    def _cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'video_writer') and self.video_writer is not None:
            self.video_writer.release()
            print(f"Video saved to: {self.video_output_path}")
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        if hasattr(self, 'hand_detector') and self.hand_detector is not None:
            self.hand_detector.release()
        if hasattr(self, 'face_detector') and self.face_detector is not None:
            self.face_detector.release()
        print("Enhanced unified gesture recognition demo stopped.")

def main():
    """Main function to run enhanced unified gesture recognition demo"""
    try:
        demo = EnhancedUnifiedGestureRecognition()
        demo.run_enhanced_demo()
    except Exception as e:
        print(f"Error starting enhanced demo: {e}")

if __name__ == "__main__":
    main()
