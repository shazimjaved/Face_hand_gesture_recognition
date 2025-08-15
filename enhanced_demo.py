#!/usr/bin/env python3
"""
Enhanced Hand and Face Gesture Recognition Demo

This demo showcases the enhanced visualization features including:
- Multiple color schemes (unified, neon, sunset, ocean)
- Image quality enhancement (denoising, sharpening, contrast)
- Glowing landmark points and enhanced lines
- Visual effects (vignette, border glow)
"""

import cv2
import sys
from pathlib import Path
import time

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from utils.enhanced_visualization import EnhancedVisualizer
from utils.hand_landmarks import HandLandmarkDetector
from utils.face_landmarks import FaceLandmarkDetector
import config

class EnhancedDemo:
    def __init__(self):
        """Initialize the enhanced demo"""
        self.visualizer = EnhancedVisualizer()
        self.hand_detector = HandLandmarkDetector()
        self.face_detector = FaceLandmarkDetector(max_num_faces=1)
        
        # Camera setup
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        
        # Demo state
        self.current_scheme = 0
        self.schemes = ['unified', 'neon', 'sunset', 'ocean']
        self.show_effects = True
        self.show_quality_enhancement = True
        
        print("=== Enhanced Hand & Face Gesture Recognition Demo ===")
        print("Controls:")
        print("  'q' - Quit")
        print("  'c' - Cycle through color schemes")
        print("  'e' - Toggle visual effects")
        print("  'q' - Toggle quality enhancement")
        print("  '1-4' - Direct color scheme selection")
        print("  's' - Save current frame")
        print(f"Current scheme: {self.schemes[self.current_scheme]}")
    
    def run(self):
        """Main demo loop"""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                continue
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect landmarks
            face_landmarks = None
            hand_landmarks = None
            
            # Face detection
            face_results = self.face_detector.detect(frame)
            if face_results and face_results.multi_face_landmarks:
                face_landmarks = face_results.multi_face_landmarks[0]
            
            # Hand detection
            hand_results = self.hand_detector.process(frame)
            hand_landmarks = self.hand_detector.get_first_landmarks(hand_results)
            
            # Apply enhanced visualization
            if self.show_quality_enhancement:
                enhanced_frame = self.visualizer.create_landmark_overlay(
                    frame,
                    hand_landmarks=hand_landmarks,
                    face_landmarks=face_landmarks,
                    add_effects=self.show_effects
                )
            else:
                # Use basic visualization without quality enhancement
                enhanced_frame = self.visualizer.draw_unified_landmarks(
                    frame,
                    hand_landmarks=hand_landmarks,
                    face_landmarks=face_landmarks
                )
            
            # Add UI overlay
            self._draw_ui_overlay(enhanced_frame)
            
            # Show frame
            cv2.imshow('Enhanced Hand & Face Gesture Recognition', enhanced_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c'):
                self._cycle_color_scheme()
            elif key == ord('e'):
                self.show_effects = not self.show_effects
                print(f"Visual effects: {'ON' if self.show_effects else 'OFF'}")
            elif key == ord('q'):
                self.show_quality_enhancement = not self.show_quality_enhancement
                print(f"Quality enhancement: {'ON' if self.show_quality_enhancement else 'OFF'}")
            elif key == ord('s'):
                self._save_frame(enhanced_frame)
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                scheme_idx = key - ord('1')
                if scheme_idx < len(self.schemes):
                    self._set_color_scheme(scheme_idx)
        
        self._cleanup()
    
    def _cycle_color_scheme(self):
        """Cycle to the next color scheme"""
        self.current_scheme = (self.current_scheme + 1) % len(self.schemes)
        scheme_name = self.schemes[self.current_scheme]
        self.visualizer.set_color_scheme(scheme_name)
        print(f"Color scheme: {scheme_name}")
    
    def _set_color_scheme(self, scheme_idx):
        """Set color scheme by index"""
        if 0 <= scheme_idx < len(self.schemes):
            self.current_scheme = scheme_idx
            scheme_name = self.schemes[scheme_idx]
            self.visualizer.set_color_scheme(scheme_name)
            print(f"Color scheme: {scheme_name}")
    
    def _draw_ui_overlay(self, frame):
        """Draw UI overlay with current settings"""
        h, w = frame.shape[:2]
        
        # Background for text
        cv2.rectangle(frame, (10, 10), (400, 120), (0, 0, 0, 180), -1)
        
        # Current settings
        y_offset = 30
        cv2.putText(frame, f"Scheme: {self.schemes[self.current_scheme].upper()}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 25
        effects_status = "ON" if self.show_effects else "OFF"
        cv2.putText(frame, f"Effects: {effects_status}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 25
        quality_status = "ON" if self.show_quality_enhancement else "OFF"
        cv2.putText(frame, f"Quality: {quality_status}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Instructions
        y_offset += 35
        cv2.putText(frame, "Press 'c' to cycle schemes, 'e' for effects, 'q' to quit", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    def _save_frame(self, frame):
        """Save current frame"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"enhanced_demo_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Frame saved as: {filename}")
    
    def _cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.hand_detector.release()
        self.face_detector.release()
        print("Demo stopped.")

def main():
    """Main function"""
    try:
        demo = EnhancedDemo()
        demo.run()
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")
    except Exception as e:
        print(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
