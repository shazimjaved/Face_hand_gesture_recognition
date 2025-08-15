import cv2
import numpy as np
import sys
from pathlib import Path
import time
import tensorflow as tf
import json
from collections import deque

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.hand_landmarks import HandLandmarkDetector
from utils.action_mapper import GestureActionMapper
from utils.motion_analyzer import MotionAnalyzer
from utils.face_landmarks import FaceLandmarkDetector
from utils.enhanced_visualization import EnhancedVisualizer
from src.model import HandGestureModel
import config

POINT_COLOR_FACE = getattr(config, 'REF_FACE_POINT_COLOR', (200, 200, 255))
POINT_COLOR_HAND = getattr(config, 'REF_HAND_POINT_COLOR', (200, 200, 255))
LINE_COLOR_HAND = getattr(config, 'REF_HAND_LINE_COLOR', (255, 255, 255))
POINT_RADIUS = getattr(config, 'REF_POINT_RADIUS', 3)
LINE_THICK = getattr(config, 'REF_LINE_THICKNESS', 2)

class HandGestureRecognizer:
    """
    Real-time hand gesture recognition using trained model
    """
    
    def __init__(self, model_path: str = "models/hand_gesture_model.h5"):
        """
        Initialize the recognizer
        
        Args:
            model_path: Path to the trained model
        """
        self.model_path = Path(model_path)
        # Detectors
        self.detector = HandLandmarkDetector()
        self.face_detector = FaceLandmarkDetector(max_num_faces=1)
        
        # Enhanced visualizer
        self.visualizer = EnhancedVisualizer()
        
        # Load gesture names from processed_data/class_names.json if available
        self.gesture_names = self._load_class_names()
        if not self.gesture_names:
            self.gesture_names = [
                "Fist", "Open Palm", "Thumbs Up", "Peace Sign", "Pointing"
            ]
        
        # Action mapper
        self.action_mapper = GestureActionMapper(
            class_to_action=self._build_action_mapping(),
            cooldown_seconds=config.ACTION_COOLDOWN_SECONDS
        )
        
        # Load model
        self.model = self._load_model()
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.fps = 0
        
        # Gesture tracking
        self.current_gesture = None
        self.gesture_confidence = 0.0
        self.gesture_history = []
        self.history_length = config.GESTURE_HISTORY_LENGTH
        self.last_action_status = ''
        self.actions_enabled = getattr(config, 'ACTIONS_ENABLED_DEFAULT', True)
        # Motion analyzers
        self.hand_motion = MotionAnalyzer(history_size=5)
        self.face_motion = MotionAnalyzer(history_size=5)  # placeholder, using hand proxy if no face landmarks
        self.hand_trail = deque(maxlen=getattr(config, 'HAND_TRAIL_POINTS', 20))
    
    def _load_class_names(self):
        json_path = Path("processed_data") / "class_names.json"
        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    names = json.load(f)
                    # Capitalize for display
                    return [name.replace("_", " ").title() for name in names]
            except Exception:
                return []
        return []

    def _build_action_mapping(self):
        """Build index->action mapping using class names saved during preprocessing.
        Falls back to index-based mapping from config if unavailable.
        """
        try:
            json_path = Path("processed_data") / "class_names.json"
            if json_path.exists():
                with open(json_path, "r", encoding="utf-8") as f:
                    names = json.load(f)  # raw names like 'fist', 'open_palm'
                return {i: config.ACTION_MAPPING_BY_NAME.get(name, 'none') for i, name in enumerate(names)}
        except Exception:
            pass
        return config.ACTION_MAPPING

    def _load_model(self) -> tf.keras.Model:
        """
        Load the trained model
        
        Returns:
            Loaded Keras model
        """
        try:
            if self.model_path.exists():
                model = tf.keras.models.load_model(str(self.model_path))
                print(f"Model loaded from: {self.model_path}")
                return model
            else:
                print(f"Model not found at: {self.model_path}")
                print("Please train a model first or provide correct path.")
                return None
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    
    def _preprocess_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Preprocess landmarks for model input
        
        Args:
            landmarks: Raw landmarks from detector
            
        Returns:
            Preprocessed landmarks
        """
        if landmarks is None:
            return None
        
        # Normalize landmarks
        normalized = self.detector.normalize_landmarks(landmarks)
        
        # Ensure correct shape
        if normalized is not None and normalized.shape[0] == 63:
            return normalized.reshape(1, -1)
        
        return None
    
    def _predict_gesture(self, landmarks: np.ndarray) -> tuple:
        """
        Predict gesture from landmarks
        
        Args:
            landmarks: Preprocessed landmarks
            
        Returns:
            Tuple of (gesture_class, confidence)
        """
        if self.model is None or landmarks is None:
            return None, 0.0
        
        try:
            # Make prediction
            predictions = self.model.predict(landmarks, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            
            return predicted_class, confidence
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None, 0.0
    
    def _update_gesture_history(self, gesture_class: int, confidence: float):
        """
        Update gesture history for smoothing
        
        Args:
            gesture_class: Predicted gesture class
            confidence: Prediction confidence
        """
        self.gesture_history.append((gesture_class, confidence))
        
        # Keep only recent history
        if len(self.gesture_history) > self.history_length:
            self.gesture_history.pop(0)
        
        # Update current gesture based on most frequent in history
        if len(self.gesture_history) >= 3:
            gesture_counts = {}
            for g, c in self.gesture_history:
                if g not in gesture_counts:
                    gesture_counts[g] = {'count': 0, 'total_confidence': 0}
                gesture_counts[g]['count'] += 1
                gesture_counts[g]['total_confidence'] += c
            
            # Find most frequent gesture
            most_frequent = max(gesture_counts.items(), 
                              key=lambda x: (x[1]['count'], x[1]['total_confidence']))
            
            self.current_gesture = most_frequent[0]
            self.gesture_confidence = most_frequent[1]['total_confidence'] / most_frequent[1]['count']
    
    def _current_threshold(self) -> float:
        # Try per-class threshold by raw name from processed_data
        try:
            json_path = Path("processed_data") / "class_names.json"
            if json_path.exists() and self.current_gesture is not None:
                with open(json_path, "r", encoding="utf-8") as f:
                    names = json.load(f)
                idx = int(self.current_gesture)
                raw_name = names[idx] if idx < len(names) else None
                if raw_name:
                    return getattr(config, 'PER_CLASS_CONFIDENCE', {}).get(raw_name, config.CONFIDENCE_THRESHOLD)
        except Exception:
            pass
        return config.CONFIDENCE_THRESHOLD

    def _draw_interface(self, frame: np.ndarray):
        # Small shadowed text drawer
        def shadow_text(img, text, org, color, scale=0.6, thick=2):
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick+2)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)

        # If reference overlay and user hides UI entirely
        if getattr(config, 'REFERENCE_OVERLAY', False) and getattr(config, 'HIDE_ACTION_UI', False):
            fps_text = f"FPS: {self.fps:.1f}"
            shadow_text(frame, fps_text, (10, config.CAMERA_HEIGHT - 20), (0, 255, 255))
            actions_state = 'ON' if self.actions_enabled else 'OFF'
            color = (0, 200, 0) if self.actions_enabled else (0, 0, 200)
            shadow_text(frame, f"Actions: {actions_state} (press 'a' to toggle)", (10, config.CAMERA_HEIGHT - 45), color)
            return

        # Compact panel (top-left) for gesture/confidence/action
        if self.current_gesture is not None:
            idx = int(self.current_gesture)
            gesture_name = self.gesture_names[idx] if idx < len(self.gesture_names) else str(idx)
            line1 = f"Gesture:  {gesture_name}"
            line2 = f"Confidence: {self.gesture_confidence:.2f} (thr {self._current_threshold():.2f})"
            line3 = f"Action: {self.last_action_status}" if self.last_action_status else ""

            font = cv2.FONT_HERSHEY_SIMPLEX
            s1 = 0.8; s2 = 0.7; s3 = 0.7
            pad = 8; gap = 6

            (w1, h1), _ = cv2.getTextSize(line1, font, s1, 2)
            (w2, h2), _ = cv2.getTextSize(line2, font, s2, 2)
            (w3, h3), _ = cv2.getTextSize(line3, font, s3, 2) if line3 else ((0, 0), None)
            panel_w = max(w1, w2, w3) + 2 * pad
            panel_h = h1 + h2 + (h3 if line3 else 0) + (2 * pad) + (gap * (2 if line3 else 1))
            x, y = 10, 10

            # Semi-transparent background
            overlay = frame.copy()
            cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (0, 0, 0), -1)
            alpha = 0.6
            frame[:] = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
            cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), (255, 255, 255), 2)

            # Draw lines
            shadow_text(frame, line1, (x + pad, y + pad + h1), (0, 255, 0), scale=s1, thick=2)
            shadow_text(frame, line2, (x + pad, y + pad + h1 + gap + h2), (255, 255, 255), scale=s2, thick=2)
            if line3:
                shadow_text(frame, line3, (x + pad, y + pad + h1 + gap + h2 + gap + h3), (0, 255, 255), scale=s3, thick=2)

        # Bottom info (FPS + actions only)
        fps_text = f"FPS: {self.fps:.1f}"
        shadow_text(frame, fps_text, (10, config.CAMERA_HEIGHT - 20), (0, 255, 255))
        actions_state = 'ON' if self.actions_enabled else 'OFF'
        color = (0, 200, 0) if self.actions_enabled else (0, 0, 200)
        shadow_text(frame, f"Actions: {actions_state} (press 'a' to toggle)", (10, config.CAMERA_HEIGHT - 45), color)
    
    def _save_frame(self, frame: np.ndarray):
        """Save current frame"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"gesture_capture_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Frame saved as: {filename}")
    
    def run_recognition(self):
        """Main recognition loop"""
        print("=== Hand Gesture Recognition ===")
        print("Press 'q' to quit, 's' to save frame, 'r' to reset gesture")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                continue
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Enhanced landmark detection and visualization
            face_landmarks = None
            hand_landmarks = None
            landmarks = None
            
            # Detect face landmarks
            if getattr(config, 'SHOW_FACE', True):
                face_results = self.face_detector.detect(frame)
                if face_results and face_results.multi_face_landmarks:
                    face_landmarks = face_results.multi_face_landmarks[0]
            
            # Detect hand landmarks
            if getattr(config, 'SHOW_HAND', True):
                hand_results = self.detector.process(frame)
                hand_landmarks = self.detector.get_first_landmarks(hand_results)
                if hand_landmarks and hasattr(hand_landmarks, 'landmark'):
                    # Build flattened landmarks (x,y,z) for classification
                    lm = []
                    for l in hand_landmarks.landmark:
                        lm.extend([l.x, l.y, l.z])
                    landmarks = np.array(lm, dtype=np.float32)
            
            # Process hand gesture recognition
            if landmarks is not None:
                processed_landmarks = self._preprocess_landmarks(landmarks)
                if processed_landmarks is not None:
                    gesture_class, confidence = self._predict_gesture(processed_landmarks)
                    if gesture_class is not None:
                        self._update_gesture_history(gesture_class, confidence)
                        if self.actions_enabled and self.current_gesture is not None and self.gesture_confidence >= self._current_threshold():
                            status = self.action_mapper.trigger(int(self.current_gesture))
                            if status not in ('none', 'cooldown', 'unknown'):
                                self.last_action_status = status
            
            # Apply enhanced visualization
            frame = self.visualizer.create_landmark_overlay(
                frame, 
                hand_landmarks=hand_landmarks, 
                face_landmarks=face_landmarks,
                add_effects=getattr(config, 'ENABLE_VISUAL_EFFECTS', True)
            )
            
            # Add motion tracking and additional UI elements
            if hand_landmarks and hasattr(hand_landmarks, 'landmark'):
                # Update hand motion
                index_tip = hand_landmarks.landmark[8]
                self.hand_motion.update((index_tip.x, index_tip.y))
                
                # Draw hand trail if enabled
                if getattr(config, 'ENABLE_HAND_TRAIL', False):
                    h, w = frame.shape[:2]
                    ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                    self.hand_trail.append((ix, iy))
                    for i in range(1, len(self.hand_trail)):
                        cv2.line(frame, self.hand_trail[i-1], self.hand_trail[i], 
                                getattr(config, 'HAND_TRAIL_COLOR', (255, 255, 255)), 
                                getattr(config, 'HAND_TRAIL_THICKNESS', 2))
                
                # Show motion direction
                motion_label = self.hand_motion.get_direction()
                cv2.putText(frame, f"Hand motion: {motion_label}", (20, 165), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            
            # Handle face motion tracking
            if face_landmarks and hasattr(face_landmarks, 'landmark'):
                try:
                    nose = face_landmarks.landmark[1]
                    self.face_motion.update((nose.x, nose.y))
                    p0 = self.face_motion.first_point()
                    p1 = self.face_motion.last_point()
                    if p0 and p1:
                        h, w = frame.shape[:2]
                        x0, y0 = int(p0[0] * w), int(p0[1] * h)
                        x1, y1 = int(p1[0] * w), int(p1[1] * h)
                        cv2.arrowedLine(frame, (x0, y0), (x1, y1), (0, 200, 0), 
                                      getattr(config, 'FACE_LINE_THICKNESS', 1), tipLength=0.3)
                except Exception:
                    pass
            
            # Show status messages
            if not hand_landmarks and getattr(config, 'SHOW_HAND', True):
                if getattr(config, 'REFERENCE_OVERLAY', False):
                    cv2.putText(frame, "Show your hand clearly in front of camera", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                else:
                    self.current_gesture = None
                    self.gesture_confidence = 0.0
                    self.last_action_status = ''
                    cv2.putText(frame, "No hand detected", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Draw interface
            self._draw_interface(frame)
            
            # Update FPS
            self.fps_counter += 1
            if time.time() - self.fps_start_time >= 1.0:
                self.fps = self.fps_counter
                self.fps_counter = 0
                self.fps_start_time = time.time()
            
            # Show frame
            cv2.imshow('Hand Gesture Recognition', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                self._save_frame(frame)
            elif key == ord('r'):
                self.current_gesture = None
                self.gesture_confidence = 0.0
                self.gesture_history.clear()
                self.last_action_status = ''
                print("Gesture reset")
            elif key == ord('a'):
                self.actions_enabled = not self.actions_enabled
                print(f"Actions {'enabled' if self.actions_enabled else 'disabled'}")
        
        self._cleanup()
    
    def _convert_to_mp_landmarks(self, landmarks: np.ndarray):
        """Convert numpy array back to MediaPipe landmarks for drawing"""
        # This is a simplified conversion for visualization purposes
        return None  # For now, we'll skip drawing to avoid complexity
    
    def _annotate_points(self, frame, mp_landmarks):
        if mp_landmarks and hasattr(mp_landmarks, 'landmark'):
            h, w = frame.shape[:2]
            try:
                wrist = mp_landmarks.landmark[0]
                index_tip = mp_landmarks.landmark[8]
                wx, wy = int(wrist.x * w), int(wrist.y * h)
                ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                node_size = getattr(config, 'HAND_NODE_SIZE', 8)
                cv2.circle(frame, (wx, wy), node_size, (50, 220, 255), -1)
                cv2.circle(frame, (ix, iy), node_size, getattr(config, 'FINGER_TIP_COLORS', {}).get('index', (255, 120, 50)), -1)
                self.hand_motion.update((index_tip.x, index_tip.y))
                p0 = self.hand_motion.first_point()
                p1 = self.hand_motion.last_point()
                if p0 and p1:
                    x0, y0 = int(p0[0] * w), int(p0[1] * h)
                    x1, y1 = int(p1[0] * w), int(p1[1] * h)
                    cv2.arrowedLine(frame, (x0, y0), (x1, y1), (0, 255, 255), getattr(config, 'HAND_LINE_THICKNESS', 3), tipLength=0.3)
            except Exception:
                pass
        return frame
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.release()
        self.face_detector.release()
        print("Recognition stopped.")

def main():
    """Main function to run gesture recognition"""
    try:
        recognizer = HandGestureRecognizer()
        recognizer.run_recognition()
    except KeyboardInterrupt:
        print("\nRecognition interrupted by user.")
    except Exception as e:
        print(f"Error during recognition: {e}")

if __name__ == "__main__":
    main()
