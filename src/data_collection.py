import cv2
import numpy as np
import os
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.hand_landmarks import HandLandmarkDetector
import config

class GestureDataCollector:
    """
    Collect hand gesture data for training the model
    """
    
    def __init__(self, data_dir: str = "data", num_classes: int = 5, samples_per_class: int = 100):
        """
        Initialize the data collector
        
        Args:
            data_dir: Directory to save collected data
            num_classes: Number of gesture classes
            samples_per_class: Number of samples to collect per class
        """
        self.data_dir = Path(data_dir)
        self.num_classes = num_classes
        self.samples_per_class = samples_per_class
        
        # Gesture class names
        self.gesture_names = [
            "fist",           # Class 0
            "open_palm",      # Class 1
            "thumbs_up",      # Class 2
            "peace_sign",     # Class 3
            "pointing"        # Class 4
        ]
        
        # Create data directory structure
        self._create_directories()
        
        # Initialize hand detector
        self.detector = HandLandmarkDetector()
        
        # Auto-capture settings
        self.auto_capture = config.AUTO_CAPTURE_ENABLED
        self.auto_interval_ms = config.AUTO_CAPTURE_INTERVAL_MS
        self.last_capture_ms = 0
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
    
    def _create_directories(self):
        """Create necessary directories for data storage"""
        for class_name in self.gesture_names:
            class_dir = self.data_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
    
    def collect_data(self):
        """Main data collection loop"""
        print("=== Hand Gesture Data Collection ===")
        print("Press 'q' to quit, 'n' to move to next class, SPACE to capture")
        if self.auto_capture:
            print("Auto-capture is ENABLED. It will capture automatically when stable.")
        
        current_class = 0
        current_sample = 0
        
        while current_class < self.num_classes:
            print(f"\nCollecting data for: {self.gesture_names[current_class]} (Class {current_class})")
            print(f"Sample {current_sample + 1}/{self.samples_per_class}")
            print("Press 'n' when ready for next class, 'q' to quit")
            
            while current_sample < self.samples_per_class:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to grab frame")
                    continue
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect hand landmarks
                landmarks = self.detector.detect_landmarks(frame)
                
                # Draw landmarks if detected
                if landmarks is not None:
                    # Convert landmarks back to MediaPipe format for drawing
                    mp_landmarks = self._convert_to_mp_landmarks(landmarks)
                    frame = self.detector.draw_landmarks(frame, mp_landmarks)
                    
                    # Draw collection info
                    cv2.putText(frame, f"Class: {self.gesture_names[current_class]}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Sample: {current_sample + 1}/{self.samples_per_class}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, "Press SPACE to capture", 
                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    
                    # Check for key presses
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        self._cleanup()
                        return
                    elif key == ord('n'):
                        current_class += 1
                        current_sample = 0
                        break
                    elif key == ord(' '):  # Spacebar to capture
                        # Save landmarks
                        self._save_sample(current_class, current_sample, landmarks)
                        current_sample += 1
                        print(f"Captured sample {current_sample}/{self.samples_per_class}")
                        
                        # Add visual feedback
                        cv2.putText(frame, "CAPTURED!", (200, 240), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                        cv2.imshow('Data Collection', frame)
                        cv2.waitKey(500)  # Show feedback for 500ms
                else:
                    # No hand detected
                    cv2.putText(frame, "No hand detected", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "Make sure your hand is visible", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Show frame
                cv2.imshow('Data Collection', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self._cleanup()
                    return
            
            # Move to next class
            current_class += 1
            current_sample = 0
        
        print("\nData collection completed!")
        self._cleanup()
    
    def _save_sample(self, class_idx: int, sample_idx: int, landmarks: np.ndarray):
        """Save a single sample"""
        # Normalize landmarks
        normalized_landmarks = self.detector.normalize_landmarks(landmarks)
        
        # Save as numpy array
        filename = f"sample_{sample_idx:03d}.npy"
        class_dir = self.data_dir / self.gesture_names[class_idx]
        filepath = class_dir / filename
        
        np.save(filepath, normalized_landmarks)
    
    def _convert_to_mp_landmarks(self, landmarks: np.ndarray):
        """Convert numpy array back to MediaPipe landmarks for drawing"""
        # This is a simplified conversion for visualization purposes
        # In practice, you might want to store the original MediaPipe landmarks
        return None  # For now, we'll skip drawing to avoid complexity
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.release()
        print("Data collection stopped.")

def main():
    """Main function to run data collection"""
    try:
        collector = GestureDataCollector()
        collector.collect_data()
    except KeyboardInterrupt:
        print("\nData collection interrupted by user.")
    except Exception as e:
        print(f"Error during data collection: {e}")

if __name__ == "__main__":
    main()
