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

class EnhancedFaceGestureDataCollector:
    """
    Enhanced face gesture data collection with quality validation
    """
    
    def __init__(self, data_dir: str = "enhanced_face_data", num_classes: int = 6, samples_per_class: int = 300):
        """
        Initialize the enhanced data collector
        
        Args:
            data_dir: Directory to save collected data
            num_classes: Number of face gesture classes
            samples_per_class: Number of samples to collect per class
        """
        self.data_dir = Path(data_dir)
        self.num_classes = num_classes
        self.samples_per_class = samples_per_class
        
        # Create directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize face detector
        self.detector = FaceLandmarkDetector()
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        
        # Gesture classes
        self.gesture_classes = [
            "neutral", "smile", "frown", "wink_left", "wink_right", "mouth_open"
        ]
        
        # Quality thresholds
        self.min_landmark_confidence = 0.7
        self.min_face_size = 100  # minimum face bounding box size
        
        print(f"Enhanced face gesture data collector initialized")
        print(f"Target: {self.samples_per_class} samples per class")
        print(f"Total: {self.num_classes * self.samples_per_class} samples")
    
    def check_landmark_quality(self, landmarks: np.ndarray) -> bool:
        """
        Check if landmarks meet quality standards - Very lenient version
        
        Args:
            landmarks: Face landmarks array
            
        Returns:
            True if landmarks are good quality
        """
        if landmarks is None:
            return False
        
        # Check shape - accept both 468 (without iris) and 478 (with iris) landmarks
        if landmarks.shape not in [(468, 3), (478, 3)]:
            return False
        
        # Check for NaN or infinite values
        if np.any(np.isnan(landmarks)) or np.any(np.isinf(landmarks)):
            return False
        
        # Check face size (distance between eyes in pixels)
        left_eye = landmarks[33]  # Left eye center
        right_eye = landmarks[263]  # Right eye center
        
        # Convert to pixel coordinates
        left_eye_px = left_eye[:2] * np.array([config.CAMERA_WIDTH, config.CAMERA_HEIGHT])
        right_eye_px = right_eye[:2] * np.array([config.CAMERA_WIDTH, config.CAMERA_HEIGHT])
        eye_distance = np.linalg.norm(left_eye_px - right_eye_px)
        
        # Very reduced minimum face size requirement
        if eye_distance < 10:  # Reduced from 50 to 10
            return False
        
        # Check if face is reasonably centered - Very flexible
        face_center = np.mean(landmarks[:, :2], axis=0)
        face_center_px = face_center * np.array([config.CAMERA_WIDTH, config.CAMERA_HEIGHT])
        frame_center = np.array([config.CAMERA_WIDTH // 2, config.CAMERA_HEIGHT // 2])
        distance_from_center = np.linalg.norm(face_center_px - frame_center)
        
        # Very increased tolerance for face position
        if distance_from_center > config.CAMERA_WIDTH * 0.8:  # Increased to 80% of frame width
            return False
        
        return True
    
    def collect_class_data(self, class_name: str, class_idx: int):
        """
        Collect data for a specific gesture class
        
        Args:
            class_name: Name of the gesture class
            class_idx: Index of the gesture class
        """
        class_dir = self.data_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # Count existing samples
        existing_samples = len(list(class_dir.glob("*.npy")))
        samples_needed = self.samples_per_class - existing_samples
        
        if samples_needed <= 0:
            print(f"✓ {class_name}: Already has {existing_samples} samples")
            return
        
        print(f"\n📸 Collecting {samples_needed} samples for '{class_name}'")
        print(f"Instructions:")
        
        if class_name == "neutral":
            print("  - Keep a neutral, relaxed face")
            print("  - Look straight at the camera")
            print("  - Vary head position slightly")
        elif class_name == "smile":
            print("  - Show a natural smile")
            print("  - Vary smile intensity")
            print("  - Keep eyes open and natural")
        elif class_name == "frown":
            print("  - Furrow your eyebrows")
            print("  - Show slight displeasure")
            print("  - Keep mouth neutral or slightly down")
        elif class_name == "wink_left":
            print("  - Close your left eye")
            print("  - Keep right eye open")
            print("  - Vary wink duration")
        elif class_name == "wink_right":
            print("  - Close your right eye")
            print("  - Keep left eye open")
            print("  - Vary wink duration")
        elif class_name == "mouth_open":
            print("  - Open your mouth naturally")
            print("  - Vary mouth opening size")
            print("  - Keep face relaxed")
        
        print(f"  - Press 'c' to capture when ready")
        print(f"  - Press 'q' to quit")
        print(f"  - Press 's' to skip this class")
        print(f"  - Press 'a' to toggle auto-capture mode")
        
        samples_collected = 0
        frame_count = 0
        auto_capture = False
        auto_capture_delay = 0  # Frames to wait before auto-capturing
        
        while samples_collected < samples_needed:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect face landmarks
            landmarks = self.detector.detect_landmarks(frame)
            
            # Draw landmarks if detected
            if landmarks is not None:
                frame = self.detector.draw_landmarks(frame, landmarks)
                
                # Check quality with detailed feedback
                quality_good = self.check_landmark_quality(landmarks)
                quality_color = (0, 255, 0) if quality_good else (0, 0, 255)
                quality_text = "Quality: GOOD" if quality_good else "Quality: POOR"
                
                cv2.putText(frame, quality_text, (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, quality_color, 2)
                
                # Add debugging information
                if not quality_good:
                    # Check specific issues
                    left_eye = landmarks[33]
                    right_eye = landmarks[263]
                    left_eye_px = left_eye[:2] * np.array([config.CAMERA_WIDTH, config.CAMERA_HEIGHT])
                    right_eye_px = right_eye[:2] * np.array([config.CAMERA_WIDTH, config.CAMERA_HEIGHT])
                    eye_distance = np.linalg.norm(left_eye_px - right_eye_px)
                    
                    face_center = np.mean(landmarks[:, :2], axis=0)
                    face_center_px = face_center * np.array([config.CAMERA_WIDTH, config.CAMERA_HEIGHT])
                    frame_center = np.array([config.CAMERA_WIDTH // 2, config.CAMERA_HEIGHT // 2])
                    distance_from_center = np.linalg.norm(face_center_px - frame_center)
                    
                    cv2.putText(frame, f"Eye distance: {eye_distance:.1f} (min: 10)", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    cv2.putText(frame, f"Center distance: {distance_from_center:.1f} (max: {int(config.CAMERA_WIDTH*0.8)})", (10, 80), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    
                    # Show guidance
                    if eye_distance < 10:
                        cv2.putText(frame, "Move closer to camera", (10, 100), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    elif distance_from_center > config.CAMERA_WIDTH * 0.8:
                        cv2.putText(frame, "Center your face", (10, 100), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            else:
                cv2.putText(frame, "No Face Detected", (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Draw progress
            progress_text = f"Class: {class_name} | Collected: {samples_collected}/{samples_needed}"
            cv2.putText(frame, progress_text, (10, frame.shape[0] - 60), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw instructions
            instructions = "Press 'c' to capture, 'q' to quit, 's' to skip"
            if auto_capture:
                instructions += f", 'a' to toggle auto-capture (ON)"
            else:
                instructions += f", 'a' to toggle auto-capture (OFF)"
            
            cv2.putText(frame, instructions, (10, frame.shape[0] - 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Enhanced Face Data Collection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print(f"\n⚠️  Data collection interrupted. Collected {samples_collected} samples for {class_name}")
                break
            elif key == ord('s'):
                print(f"\n⏭️  Skipping {class_name}")
                break
            elif key == ord('a'):
                auto_capture = not auto_capture
                print(f"  {'🔵' if auto_capture else '⚪'} Auto-capture: {'ON' if auto_capture else 'OFF'}")
            elif key == ord('c'):
                if landmarks is not None and self.check_landmark_quality(landmarks):
                    # Save landmark data
                    sample_path = class_dir / f"sample_{samples_collected:03d}.npy"
                    np.save(sample_path, landmarks)
                    
                    samples_collected += 1
                    print(f"  ✓ Captured sample {samples_collected}/{samples_needed}")
                    
                    # Add small delay to avoid duplicate captures
                    time.sleep(0.1)
                else:
                    print(f"  ❌ Poor quality - try again")
            
            # Auto-capture logic
            if auto_capture and landmarks is not None and self.check_landmark_quality(landmarks):
                auto_capture_delay += 1
                if auto_capture_delay >= 30:  # Wait 30 frames (about 1 second) for stability
                    # Save landmark data
                    sample_path = class_dir / f"sample_{samples_collected:03d}.npy"
                    np.save(sample_path, landmarks)
                    
                    samples_collected += 1
                    print(f"  ✓ Auto-captured sample {samples_collected}/{samples_needed}")
                    
                    # Reset delay
                    auto_capture_delay = 0
                    time.sleep(0.2)  # Slightly longer delay for auto-capture
            else:
                auto_capture_delay = 0
            
            frame_count += 1
        
        print(f"✓ Completed {class_name}: {samples_collected} samples collected")
    
    def collect_all_data(self):
        """Collect data for all gesture classes"""
        print("🎭 Enhanced Face Gesture Data Collection")
        print("=" * 50)
        
        for i, class_name in enumerate(self.gesture_classes):
            if i < self.num_classes:
                self.collect_class_data(class_name, i)
        
        print("\n🎉 Data collection completed!")
        self._print_summary()
    
    def _print_summary(self):
        """Print summary of collected data"""
        print("\n📊 Data Collection Summary:")
        print("-" * 30)
        
        total_samples = 0
        for class_name in self.gesture_classes:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                samples = len(list(class_dir.glob("*.npy")))
                total_samples += samples
                print(f"  {class_name}: {samples} samples")
        
        print(f"\nTotal samples: {total_samples}")
        print(f"Expected: {self.num_classes * self.samples_per_class}")
        
        if total_samples >= self.num_classes * self.samples_per_class * 0.8:
            print("✅ Good data collection!")
        else:
            print("⚠️  Consider collecting more data for better model performance")
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.release()

def main():
    """Main function to run enhanced data collection"""
    try:
        collector = EnhancedFaceGestureDataCollector()
        collector.collect_all_data()
    except KeyboardInterrupt:
        print("\nData collection interrupted by user.")
    except Exception as e:
        print(f"Error during data collection: {e}")
    finally:
        collector._cleanup()

if __name__ == "__main__":
    main()
