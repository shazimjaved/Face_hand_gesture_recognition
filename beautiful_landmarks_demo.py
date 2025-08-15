import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from pathlib import Path
import sys
import time

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from utils.professional_visualization import ProfessionalVisualizer
import config

class BeautifulLandmarksDemo:
    """
    Beautiful landmarks demo showcasing professional visualization
    """
    
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize hands and face detection
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Initialize professional visualizer
        self.visualizer = ProfessionalVisualizer()
        
        # Demo settings
        self.show_hand_landmarks = True
        self.show_face_landmarks = True
        self.show_confidence_bars = True
        self.show_fps = True
        self.debug_mode = False
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Color scheme cycling
        self.color_schemes = ['modern_blue', 'neon_purple', 'golden_hour', 'ocean_wave', 'minimal_white']
        self.current_scheme_index = 0
        
        # Demo gesture names (for display purposes)
        self.hand_gestures = ["Fist", "Open Palm", "Peace Sign", "Pointing", "Thumbs Up"]
        self.face_gestures = ["Neutral", "Smile", "Frown", "Wink Left", "Wink Right", "Mouth Open"]
        
        print("Beautiful Landmarks Demo initialized!")
        print("Available color schemes:", self.color_schemes)
        print("This demo showcases beautiful landmark visualization")
    
    def cycle_color_scheme(self):
        """Cycle through available color schemes"""
        self.current_scheme_index = (self.current_scheme_index + 1) % len(self.color_schemes)
        scheme = self.color_schemes[self.current_scheme_index]
        self.visualizer.set_color_scheme(scheme)
        print(f"Color scheme changed to: {scheme}")
    
    def calculate_fps(self):
        """Calculate and update FPS"""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def draw_ui_overlay(self, frame):
        """Draw UI elements and controls info"""
        h, w = frame.shape[:2]
        
        # Draw controls info
        controls = [
            "Beautiful Landmarks Demo",
            "Q - Quit",
            "H - Toggle hand landmarks",
            "F - Toggle face landmarks", 
            "C - Toggle confidence bars",
            "S - Toggle FPS display",
            "D - Toggle debug mode",
            "SPACE - Cycle color scheme"
        ]
        
        # Background for controls
        control_bg_height = len(controls) * 25 + 20
        cv2.rectangle(frame, (w - 280, 20), (w - 10, control_bg_height), 
                     (0, 0, 0), -1)
        cv2.rectangle(frame, (w - 280, 20), (w - 10, control_bg_height), 
                     self.visualizer.colors['primary'], 2)
        
        # Draw control text
        for i, control in enumerate(controls):
            y_pos = 40 + i * 25
            if i == 0:
                color = self.visualizer.colors['accent']
                font_scale = 0.6
            elif i == 1:
                color = self.visualizer.colors['primary']
                font_scale = 0.5
            else:
                color = (255, 255, 255)
                font_scale = 0.5
            cv2.putText(frame, control, (w - 270, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1)
        
        # Draw FPS
        if self.show_fps:
            fps_text = f"FPS: {self.current_fps}"
            cv2.putText(frame, fps_text, (20, h - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.visualizer.colors['accent'], 2)
        
        # Draw current color scheme
        scheme_text = f"Scheme: {self.color_schemes[self.current_scheme_index]}"
        cv2.putText(frame, scheme_text, (20, h - 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.visualizer.colors['secondary'], 1)
        
        # Draw demo info
        demo_text = "Beautiful Professional Landmarks"
        cv2.putText(frame, demo_text, (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.visualizer.colors['primary'], 2)
        
        # Draw debug info
        if self.debug_mode:
            debug_info = [
                f"Hand landmarks: {'ON' if self.show_hand_landmarks else 'OFF'}",
                f"Face landmarks: {'ON' if self.show_face_landmarks else 'OFF'}",
                f"Confidence bars: {'ON' if self.show_confidence_bars else 'OFF'}",
                f"FPS display: {'ON' if self.show_fps else 'OFF'}"
            ]
            
            for i, info in enumerate(debug_info):
                y_pos = 60 + i * 20
                cv2.putText(frame, info, (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def run_demo(self):
        """Run the beautiful landmarks demo"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Beautiful Landmarks Demo started!")
        print("Controls:")
        print("  Q - Quit")
        print("  H - Toggle hand landmarks")
        print("  F - Toggle face landmarks")
        print("  C - Toggle confidence bars")
        print("  S - Toggle FPS display")
        print("  D - Toggle debug mode")
        print("  SPACE - Cycle color scheme")
        print("\nThis demo showcases beautiful, professional landmark visualization!")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hands
            hand_results = self.hands.process(rgb_frame)
            hand_landmarks = hand_results.multi_hand_landmarks
            hand_gesture = None
            hand_confidence = 0.0
            
            if hand_landmarks:
                # Simulate gesture detection for demo purposes
                hand_gesture = "Hand Detected"
                hand_confidence = 0.85
            
            # Process face
            face_results = self.face_mesh.process(rgb_frame)
            face_landmarks = face_results.multi_face_landmarks
            face_gesture = None
            face_confidence = 0.0
            
            if face_landmarks:
                # Simulate gesture detection for demo purposes
                face_gesture = "Face Detected"
                face_confidence = 0.92
            
            # Create professional overlay
            frame = self.visualizer.create_professional_overlay(
                frame=frame,
                hand_landmarks=hand_landmarks if self.show_hand_landmarks else None,
                face_landmarks=face_landmarks if self.show_face_landmarks else None,
                hand_gesture=hand_gesture,
                face_gesture=face_gesture,
                hand_confidence=hand_confidence,
                face_confidence=face_confidence,
                show_landmarks=True,
                show_labels=self.show_confidence_bars
            )
            
            # Draw UI overlay
            self.draw_ui_overlay(frame)
            
            # Calculate FPS
            self.calculate_fps()
            
            # Display frame
            cv2.imshow('Beautiful Professional Landmarks', frame)
            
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
            elif key == ord('c'):
                self.show_confidence_bars = not self.show_confidence_bars
                print(f"Confidence bars: {'ON' if self.show_confidence_bars else 'OFF'}")
            elif key == ord('s'):
                self.show_fps = not self.show_fps
                print(f"FPS display: {'ON' if self.show_fps else 'OFF'}")
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode
                print(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
            elif key == ord(' '):  # Spacebar
                self.cycle_color_scheme()
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Beautiful Landmarks Demo stopped.")

def main():
    """Main function to run the beautiful landmarks demo"""
    try:
        demo = BeautifulLandmarksDemo()
        demo.run_demo()
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Error running demo: {e}")

if __name__ == "__main__":
    main()


