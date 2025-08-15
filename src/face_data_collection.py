import cv2
import numpy as np
import os
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.face_landmarks import FaceLandmarkDetector
import config

class FaceGestureDataCollector:
    """
    Collect face gesture data for training the model
    """
    
    def __init__(self, data_dir: str = "face_data", num_classes: int = 6, samples_per_class: int = 100):
        """
        Initialize the data collector
        
        Args:
            data_dir: Directory to save collected data
            num_classes: Number of face gesture classes
            samples_per_class: Number of samples to collect per class
        """
        self.data_dir = Path(data_dir)
        self.num_classes = num_classes
        self.samples_per_class = samples_per_class
        
        # Face gesture class names
        self.gesture_names = [
            "neutral",         # Class 0 - Normal face
            "smile",           # Class 1 - Smiling
            "frown",           # Class 2 - Frowning
            "wink_left",       # Class 3 - Left eye wink
            "wink_right",      # Class 4 - Right eye wink
            "mouth_open"       # Class 5 - Mouth open
        ]
        
        # Create data directory structure
        self._create_directories()
        
        # Initialize face detector
        self.detector = FaceLandmarkDetector()
        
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
        print("=== Face Gesture Data Collection ===")
        print("Press 'q' to quit, 'n' to move to next class, SPACE to capture")
        if self.auto_capture:
            print("Auto-capture is ENABLED. It will capture automatically when stable.")
        
        print("\nFace Gesture Classes:")
        for i, name in enumerate(self.gesture_names):
            print(f"  {i}: {name}")
        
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
                
                # Detect face landmarks
                landmarks = self.detector.detect_landmarks(frame)
                
                # Draw landmarks if detected
                if landmarks is not None:
                    frame = self.detector.draw_landmarks(frame, landmarks)
                    
                    # Draw collection info
                    cv2.putText(frame, f"Class: {self.gesture_names[current_class]}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Sample: {current_sample + 1}/{self.samples_per_class}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, "Press SPACE to capture", 
                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    
                    # Add gesture instructions
                    self._draw_gesture_instructions(frame, current_class)
                    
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
                        cv2.imshow('Face Data Collection', frame)
                        cv2.waitKey(500)  # Show feedback for 500ms
                else:
                    # No face detected
                    cv2.putText(frame, "No face detected", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "Make sure your face is visible", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Show frame
                cv2.imshow('Face Data Collection', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self._cleanup()
                    return
            
            # Move to next class
            current_class += 1
            current_sample = 0
        
        print("\nFace gesture data collection completed!")
        self._cleanup()
    
    def _draw_gesture_instructions(self, frame, class_idx):
        """Draw instructions for the current gesture"""
        instructions = {
            0: "Show a neutral face",
            1: "Smile naturally",
            2: "Frown or show sadness",
            3: "Wink with your left eye",
            4: "Wink with your right eye", 
            5: "Open your mouth wide"
        }
        
        instruction = instructions.get(class_idx, "")
        cv2.putText(frame, instruction, (10, 120), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    def _save_sample(self, class_idx: int, sample_idx: int, landmarks: np.ndarray):
        """Save a single sample"""
        # Normalize landmarks
        normalized_landmarks = self.detector.normalize_landmarks(landmarks)
        
        # Save as numpy array
        filename = f"sample_{sample_idx:03d}.npy"
        class_dir = self.data_dir / self.gesture_names[class_idx]
        filepath = class_dir / filename
        
        np.save(filepath, normalized_landmarks)
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.release()
        print("Face data collection stopped.")

def main():
    """Main function to run face data collection"""
    try:
        collector = FaceGestureDataCollector()
        collector.collect_data()
    except KeyboardInterrupt:
        print("\nFace data collection interrupted by user.")
    except Exception as e:
        print(f"Error during face data collection: {e}")

if __name__ == "__main__":
    main()
