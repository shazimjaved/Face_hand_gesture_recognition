import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Optional, Dict, Any
import math

class ProfessionalVisualizer:
    """
    Professional-grade visualization for hand and face landmarks
    with beautiful, modern styling like real-world applications
    """
    
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.mp_hands = mp.solutions.hands
        self.mp_face_mesh = mp.solutions.face_mesh
        
        # Professional color schemes inspired by modern apps
        self.color_schemes = {
            'modern_blue': {
                'primary': (255, 140, 0),      # Deep blue
                'secondary': (255, 255, 255),   # White
                'accent': (0, 255, 255),        # Cyan
                'glow': (255, 255, 255),        # White glow
                'background': (0, 0, 0)         # Black
            },
            'neon_purple': {
                'primary': (255, 0, 255),       # Magenta
                'secondary': (0, 255, 255),     # Cyan
                'accent': (255, 255, 0),        # Yellow
                'glow': (255, 255, 255),        # White glow
                'background': (0, 0, 0)         # Black
            },
            'golden_hour': {
                'primary': (0, 165, 255),       # Orange
                'secondary': (255, 215, 0),     # Gold
                'accent': (255, 20, 147),       # Deep pink
                'glow': (255, 255, 255),        # White glow
                'background': (0, 0, 0)         # Black
            },
            'ocean_wave': {
                'primary': (255, 191, 0),       # Deep sky blue
                'secondary': (0, 255, 127),     # Spring green
                'accent': (255, 105, 180),      # Hot pink
                'glow': (255, 255, 255),        # White glow
                'background': (0, 0, 0)         # Black
            },
            'minimal_white': {
                'primary': (255, 255, 255),     # White
                'secondary': (200, 200, 200),   # Light gray
                'accent': (0, 255, 255),        # Cyan
                'glow': (255, 255, 255),        # White glow
                'background': (0, 0, 0)         # Black
            }
        }
        
        # Current color scheme
        self.current_scheme = 'modern_blue'
        self.colors = self.color_schemes[self.current_scheme]
        
        # Professional drawing parameters
        self.point_radius = 6
        self.line_thickness = 3
        self.glow_radius = 12
        self.alpha_blend = 0.8
        self.pulse_speed = 0.1
        self.pulse_offset = 0
        
        # Animation parameters
        self.animation_time = 0
        self.animation_speed = 0.05
        
    def set_color_scheme(self, scheme_name: str):
        """Set the color scheme for visualization"""
        if scheme_name in self.color_schemes:
            self.current_scheme = scheme_name
            self.colors = self.color_schemes[scheme_name]
            return True
        return False
    
    def create_glow_effect(self, frame: np.ndarray, center: Tuple[int, int], 
                          radius: int, color: Tuple[int, int, int], 
                          intensity: float = 1.0) -> np.ndarray:
        """Create a beautiful glow effect around points"""
        x, y = center
        h, w = frame.shape[:2]
        
        # Create glow mask
        glow_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(glow_mask, (x, y), radius, 255, -1)
        
        # Apply Gaussian blur for glow effect
        glow_mask = cv2.GaussianBlur(glow_mask, (radius*2+1, radius*2+1), radius//2)
        
        # Create colored glow
        glow_color = np.array(color, dtype=np.uint8)
        glow_frame = np.zeros_like(frame)
        glow_frame[glow_mask > 0] = glow_color
        
        # Blend glow with original frame
        alpha = intensity * 0.3
        frame = cv2.addWeighted(frame, 1.0, glow_frame, alpha, 0)
        
        return frame
    
    def draw_professional_point(self, frame: np.ndarray, point: Tuple[int, int], 
                               color: Tuple[int, int, int], size: int = None) -> np.ndarray:
        """Draw a professional-looking landmark point with glow and pulse effects"""
        if size is None:
            size = self.point_radius
        
        x, y = point
        h, w = frame.shape[:2]
        
        # Ensure point is within frame bounds
        if x < 0 or x >= w or y < 0 or y >= h:
            return frame
        
        # Calculate pulse effect
        pulse = 1.0 + 0.3 * math.sin(self.animation_time + self.pulse_offset)
        current_size = int(size * pulse)
        
        # Create glow effect
        frame = self.create_glow_effect(frame, (x, y), self.glow_radius, color, 0.5)
        
        # Draw outer ring (white)
        cv2.circle(frame, (x, y), current_size + 2, (255, 255, 255), -1)
        
        # Draw inner circle (colored)
        cv2.circle(frame, (x, y), current_size, color, -1)
        
        # Draw center highlight
        cv2.circle(frame, (x, y), max(1, current_size // 3), (255, 255, 255), -1)
        
        return frame
    
    def draw_professional_line(self, frame: np.ndarray, start_point: Tuple[int, int], 
                              end_point: Tuple[int, int], color: Tuple[int, int, int], 
                              thickness: int = None) -> np.ndarray:
        """Draw a professional-looking line with glow effect"""
        if thickness is None:
            thickness = self.line_thickness
        
        x1, y1 = start_point
        x2, y2 = end_point
        h, w = frame.shape[:2]
        
        # Ensure points are within frame bounds
        if (x1 < 0 or x1 >= w or y1 < 0 or y1 >= h or 
            x2 < 0 or x2 >= w or y2 < 0 or y2 >= h):
            return frame
        
        # Draw glow line (thicker, semi-transparent)
        glow_color = tuple(int(c * 0.3) for c in color)
        cv2.line(frame, (x1, y1), (x2, y2), glow_color, thickness + 4)
        
        # Draw main line
        cv2.line(frame, (x1, y1), (x2, y2), color, thickness)
        
        # Draw line highlights
        highlight_color = (255, 255, 255)
        cv2.line(frame, (x1, y1), (x2, y2), highlight_color, max(1, thickness // 2))
        
        return frame
    
    def draw_hand_landmarks_professional(self, frame: np.ndarray, 
                                       hand_landmarks,
                                       show_connections: bool = True) -> np.ndarray:
        """Draw hand landmarks with professional styling"""
        if hand_landmarks is None:
            return frame
        
        h, w = frame.shape[:2]
        
        # Hand landmark connections (MediaPipe Hands)
        hand_connections = [
            # Thumb
            (0, 1), (1, 2), (2, 3), (3, 4),
            # Index finger
            (0, 5), (5, 6), (6, 7), (7, 8),
            # Middle finger
            (0, 9), (9, 10), (10, 11), (11, 12),
            # Ring finger
            (0, 13), (13, 14), (14, 15), (15, 16),
            # Pinky
            (0, 17), (17, 18), (18, 19), (19, 20),
            # Palm connections
            (5, 9), (9, 13), (13, 17)
        ]
        
        # Convert landmarks to pixel coordinates
        landmark_points = []
        for landmark in hand_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmark_points.append((x, y))
        
        # Draw connections first (so they appear behind points)
        if show_connections:
            for connection in hand_connections:
                start_point = landmark_points[connection[0]]
                end_point = landmark_points[connection[1]]
                frame = self.draw_professional_line(frame, start_point, end_point, 
                                                  self.colors['secondary'])
        
        # Draw landmark points
        for i, point in enumerate(landmark_points):
            # Different colors for different parts of the hand
            if i in [4, 8, 12, 16, 20]:  # Fingertips
                color = self.colors['accent']
                size = self.point_radius + 2
            elif i in [0]:  # Wrist
                color = self.colors['primary']
                size = self.point_radius + 1
            else:  # Other joints
                color = self.colors['primary']
                size = self.point_radius
            
            frame = self.draw_professional_point(frame, point, color, size)
        
        return frame
    
    def draw_face_landmarks_professional(self, frame: np.ndarray, 
                                       face_landmarks,
                                       show_connections: bool = True) -> np.ndarray:
        """Draw face landmarks with professional styling"""
        if face_landmarks is None:
            return frame
        
        h, w = frame.shape[:2]
        
        # Face mesh connections (MediaPipe Face Mesh)
        face_connections = mp.solutions.face_mesh.FACEMESH_TESSELATION
        
        # Convert landmarks to pixel coordinates
        landmark_points = []
        for landmark in face_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmark_points.append((x, y))
        
        # Draw connections first (so they appear behind points)
        if show_connections:
            for connection in face_connections:
                start_point = landmark_points[connection[0]]
                end_point = landmark_points[connection[1]]
                frame = self.draw_professional_line(frame, start_point, end_point, 
                                                  self.colors['secondary'], 1)
        
        # Draw landmark points (only key points for performance)
        key_points = [10, 33, 61, 93, 152, 234, 263, 362, 389, 468]  # Key facial features
        
        for i, point in enumerate(landmark_points):
            if i in key_points or i % 20 == 0:  # Draw key points and every 20th point
                # Different colors for different facial features
                if i in [10, 152]:  # Eyes
                    color = self.colors['accent']
                    size = self.point_radius + 1
                elif i in [61, 291]:  # Nose
                    color = self.colors['primary']
                    size = self.point_radius
                elif i in [93, 323]:  # Mouth
                    color = self.colors['accent']
                    size = self.point_radius + 1
                else:  # Other points
                    color = self.colors['primary']
                    size = self.point_radius - 1
                
                frame = self.draw_professional_point(frame, point, color, size)
        
        return frame
    
    def draw_confidence_bar(self, frame: np.ndarray, confidence: float, 
                           position: Tuple[int, int], size: Tuple[int, int] = (200, 20)) -> np.ndarray:
        """Draw a beautiful confidence bar"""
        x, y = position
        width, height = size
        
        # Background bar
        cv2.rectangle(frame, (x, y), (x + width, y + height), (50, 50, 50), -1)
        cv2.rectangle(frame, (x, y), (x + width, y + height), (100, 100, 100), 2)
        
        # Progress bar
        progress_width = int(width * confidence)
        if confidence > 0.7:
            color = (0, 255, 0)  # Green
        elif confidence > 0.4:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        cv2.rectangle(frame, (x, y), (x + progress_width, y + height), color, -1)
        
        # Add glow effect to progress bar
        frame = self.create_glow_effect(frame, (x + progress_width//2, y + height//2), 
                                       height//2, color, 0.3)
        
        # Text
        text = f"{confidence:.1%}"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = x + (width - text_size[0]) // 2
        text_y = y + (height + text_size[1]) // 2
        
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, (255, 255, 255), 2)
        
        return frame
    
    def draw_gesture_label(self, frame: np.ndarray, gesture_name: str, 
                          confidence: float, position: Tuple[int, int]) -> np.ndarray:
        """Draw a beautiful gesture label with background"""
        x, y = position
        
        # Get text size
        text_size = cv2.getTextSize(gesture_name, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        
        # Background rectangle with rounded corners effect
        padding = 20
        rect_width = text_size[0] + padding * 2
        rect_height = text_size[1] + padding * 2
        
        # Background
        cv2.rectangle(frame, (x, y), (x + rect_width, y + rect_height), 
                     (0, 0, 0), -1)
        cv2.rectangle(frame, (x, y), (x + rect_width, y + rect_height), 
                     self.colors['primary'], 3)
        
        # Add glow effect
        frame = self.create_glow_effect(frame, (x + rect_width//2, y + rect_height//2), 
                                       rect_width//2, self.colors['primary'], 0.2)
        
        # Text
        cv2.putText(frame, gesture_name, (x + padding, y + padding + text_size[1]), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, self.colors['primary'], 3)
        
        # Confidence bar below
        confidence_pos = (x, y + rect_height + 10)
        frame = self.draw_confidence_bar(frame, confidence, confidence_pos, (rect_width, 15))
        
        return frame
    
    def update_animation(self):
        """Update animation parameters"""
        self.animation_time += self.animation_speed
        self.pulse_offset += self.pulse_speed
    
    def create_professional_overlay(self, frame: np.ndarray, 
                                  hand_landmarks: List = None,
                                  face_landmarks: List = None,
                                  hand_gesture: str = None,
                                  face_gesture: str = None,
                                  hand_confidence: float = 0.0,
                                  face_confidence: float = 0.0,
                                  show_landmarks: bool = True,
                                  show_labels: bool = True) -> np.ndarray:
        """Create a complete professional overlay with all elements"""
        # Update animation
        self.update_animation()
        
        # Draw hand landmarks
        if show_landmarks and hand_landmarks:
            for hand_landmark in hand_landmarks:
                frame = self.draw_hand_landmarks_professional(frame, hand_landmark)
        
        # Draw face landmarks
        if show_landmarks and face_landmarks:
            for face_landmark in face_landmarks:
                frame = self.draw_face_landmarks_professional(frame, face_landmark)
        
        # Draw gesture labels
        if show_labels:
            h, w = frame.shape[:2]
            
            if hand_gesture and hand_confidence > 0.3:
                frame = self.draw_gesture_label(frame, hand_gesture, hand_confidence, (20, 20))
            
            if face_gesture and face_confidence > 0.3:
                label_y = 120 if hand_gesture else 20
                frame = self.draw_gesture_label(frame, face_gesture, face_confidence, (20, label_y))
        
        return frame
