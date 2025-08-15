import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Optional, Dict, Any
import config

class EnhancedVisualizer:
    """
    Enhanced visualization for hand and face landmarks with filters and improved quality
    """
    
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.mp_hands = mp.solutions.hands
        
        # Enhanced color schemes
        self.color_schemes = {
            'neon': {
                'hand_points': (0, 255, 255),      # Cyan
                'hand_lines': (255, 0, 255),       # Magenta
                'face_points': (0, 255, 0),        # Green
                'face_lines': (255, 255, 0),       # Yellow
                'glow': (255, 255, 255)            # White glow
            },
            'sunset': {
                'hand_points': (0, 165, 255),      # Orange
                'hand_lines': (255, 20, 147),      # Deep pink
                'face_points': (255, 69, 0),       # Red-orange
                'face_lines': (255, 215, 0),       # Gold
                'glow': (255, 255, 255)            # White glow
            },
            'ocean': {
                'hand_points': (255, 191, 0),      # Deep sky blue
                'hand_lines': (255, 140, 0),       # Dark orange
                'face_points': (255, 105, 180),    # Hot pink
                'face_lines': (0, 255, 127),       # Spring green
                'glow': (255, 255, 255)            # White glow
            },
            'unified': {
                'hand_points': (200, 200, 255),    # Light blue
                'hand_lines': (255, 255, 255),     # White
                'face_points': (200, 200, 255),    # Light blue (same as hand)
                'face_lines': (255, 255, 255),     # White (same as hand)
                'glow': (255, 255, 255)            # White glow
            }
        }
        
        # Current color scheme
        self.current_scheme = getattr(config, 'VISUALIZATION_SCHEME', 'unified')
        self.colors = self.color_schemes[self.current_scheme]
        
        # Enhanced drawing parameters
        self.point_radius = getattr(config, 'ENHANCED_POINT_RADIUS', 4)
        self.line_thickness = getattr(config, 'ENHANCED_LINE_THICKNESS', 2)
        self.glow_radius = getattr(config, 'ENHANCED_GLOW_RADIUS', 6)
        self.alpha_blend = getattr(config, 'ENHANCED_ALPHA_BLEND', 0.7)
        
        # Filter settings
        self.enable_blur = getattr(config, 'ENABLE_BLUR_FILTER', False)
        self.enable_sharpen = getattr(config, 'ENABLE_SHARPEN_FILTER', True)
        self.enable_contrast = getattr(config, 'ENABLE_CONTRAST_ENHANCEMENT', True)
        self.enable_saturation = getattr(config, 'ENABLE_SATURATION_ENHANCEMENT', True)
        
        # Quality enhancement
        self.upscale_factor = getattr(config, 'UPSCALE_FACTOR', 1.0)
        self.denoise_strength = getattr(config, 'DENOISE_STRENGTH', 10)
        
    def set_color_scheme(self, scheme_name: str):
        """Set the color scheme for visualization"""
        if scheme_name in self.color_schemes:
            self.current_scheme = scheme_name
            self.colors = self.color_schemes[scheme_name]
            return True
        return False
    
    def enhance_image_quality(self, frame: np.ndarray) -> np.ndarray:
        """Apply various filters to enhance image quality"""
        # If all filters are disabled, return the original frame (natural camera)
        if (self.denoise_strength == 0 and 
            not self.enable_sharpen and 
            not self.enable_contrast and 
            not self.enable_saturation and 
            not self.enable_blur and 
            self.upscale_factor == 1.0):
            return frame.copy()
        
        enhanced = frame.copy()
        
        # Upscale if needed
        if self.upscale_factor > 1.0:
            h, w = enhanced.shape[:2]
            new_h, new_w = int(h * self.upscale_factor), int(w * self.upscale_factor)
            enhanced = cv2.resize(enhanced, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Denoise
        if self.denoise_strength > 0:
            enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 
                                                     self.denoise_strength, 
                                                     self.denoise_strength, 7, 21)
        
        # Sharpen filter
        if self.enable_sharpen:
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        # Contrast enhancement
        if self.enable_contrast:
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Saturation enhancement
        if self.enable_saturation:
            hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            s = cv2.multiply(s, 1.2)  # Increase saturation by 20%
            enhanced = cv2.merge([h, s, v])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_HSV2BGR)
        
        # Blur filter (optional, for artistic effect)
        if self.enable_blur:
            enhanced = cv2.GaussianBlur(enhanced, (5, 5), 0)
        
        return enhanced
    
    def draw_glowing_point(self, frame: np.ndarray, point: Tuple[int, int], 
                          color: Tuple[int, int, int], radius: int = None) -> np.ndarray:
        """Draw a point with a glowing effect"""
        if radius is None:
            radius = self.point_radius
        
        x, y = point
        
        # Draw outer glow (larger, semi-transparent)
        cv2.circle(frame, (x, y), radius + 2, self.colors['glow'], -1)
        
        # Draw main point
        cv2.circle(frame, (x, y), radius, color, -1)
        
        # Draw inner highlight
        cv2.circle(frame, (x, y), max(1, radius // 2), (255, 255, 255), -1)
        
        return frame
    
    def draw_enhanced_line(self, frame: np.ndarray, start_point: Tuple[int, int], 
                          end_point: Tuple[int, int], color: Tuple[int, int, int], 
                          thickness: int = None) -> np.ndarray:
        """Draw a line with enhanced visual effects"""
        if thickness is None:
            thickness = self.line_thickness
        
        # Draw shadow/glow line
        cv2.line(frame, start_point, end_point, self.colors['glow'], thickness + 1)
        
        # Draw main line
        cv2.line(frame, start_point, end_point, color, thickness)
        
        return frame
    
    def draw_hand_landmarks_enhanced(self, frame: np.ndarray, landmarks) -> np.ndarray:
        """Draw hand landmarks with enhanced visualization"""
        if landmarks is None or not hasattr(landmarks, 'landmark'):
            return frame
        
        h, w = frame.shape[:2]
        points = [(int(l.x * w), int(l.y * h)) for l in landmarks.landmark]
        
        # Draw connections with enhanced lines
        for connection in self.mp_hands.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(points) and end_idx < len(points):
                start_point = points[start_idx]
                end_point = points[end_idx]
                self.draw_enhanced_line(frame, start_point, end_point, 
                                      self.colors['hand_lines'])
        
        # Draw points with glow effect
        for point in points:
            self.draw_glowing_point(frame, point, self.colors['hand_points'])
        
        # Draw fingertip highlights
        fingertip_indices = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        for idx in fingertip_indices:
            if idx < len(points):
                # Larger glow for fingertips
                cv2.circle(frame, points[idx], self.point_radius + 4, self.colors['glow'], -1)
                cv2.circle(frame, points[idx], self.point_radius + 2, self.colors['hand_points'], -1)
                cv2.circle(frame, points[idx], self.point_radius, (255, 255, 255), -1)
        
        return frame
    
    def draw_face_landmarks_enhanced(self, frame: np.ndarray, landmarks) -> np.ndarray:
        """Draw face landmarks with enhanced visualization"""
        if landmarks is None or not hasattr(landmarks, 'landmark'):
            return frame
        
        h, w = frame.shape[:2]
        points = [(int(l.x * w), int(l.y * h)) for l in landmarks.landmark]
        
        # Draw key facial features with enhanced lines
        # Face contour
        contour_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 
                          397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 
                          172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
        
        for i in range(len(contour_indices) - 1):
            start_idx = contour_indices[i]
            end_idx = contour_indices[i + 1]
            if start_idx < len(points) and end_idx < len(points):
                self.draw_enhanced_line(frame, points[start_idx], points[end_idx], 
                                      self.colors['face_lines'])
        
        # Draw key points with glow
        key_points = [1, 33, 61, 199, 263, 291, 419]  # Nose, eyes, mouth corners
        for idx in key_points:
            if idx < len(points):
                self.draw_glowing_point(frame, points[idx], self.colors['face_points'], 
                                      self.point_radius + 1)
        
        # Draw all other points
        for i, point in enumerate(points):
            if i not in key_points:
                cv2.circle(frame, point, max(1, self.point_radius - 1), 
                          self.colors['face_points'], -1)
        
        return frame
    
    def draw_unified_landmarks(self, frame: np.ndarray, hand_landmarks=None, 
                              face_landmarks=None) -> np.ndarray:
        """Draw both hand and face landmarks with unified styling"""
        enhanced_frame = self.enhance_image_quality(frame)
        
        # Draw face landmarks
        if face_landmarks is not None:
            enhanced_frame = self.draw_face_landmarks_enhanced(enhanced_frame, face_landmarks)
        
        # Draw hand landmarks
        if hand_landmarks is not None:
            enhanced_frame = self.draw_hand_landmarks_enhanced(enhanced_frame, hand_landmarks)
        
        return enhanced_frame
    
    def add_visual_effects(self, frame: np.ndarray) -> np.ndarray:
        """Add additional visual effects to the frame"""
        # Add subtle vignette effect
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Create vignette mask
        Y, X = np.ogrid[:h, :w]
        mask = 1 - np.sqrt((X - center_x)**2 + (Y - center_y)**2) / np.sqrt(center_x**2 + center_y**2)
        mask = np.clip(mask, 0.7, 1.0)  # Keep brightness between 70% and 100%
        
        # Apply vignette
        frame = (frame * mask[:, :, np.newaxis]).astype(np.uint8)
        
        # Add subtle border glow
        border_size = 2
        frame = cv2.copyMakeBorder(frame, border_size, border_size, border_size, border_size,
                                  cv2.BORDER_CONSTANT, value=self.colors['glow'])
        
        return frame
    
    def create_landmark_overlay(self, frame: np.ndarray, hand_landmarks=None, 
                               face_landmarks=None, add_effects: bool = True) -> np.ndarray:
        """Create a complete enhanced landmark overlay"""
        # Start with quality enhancement
        enhanced_frame = self.enhance_image_quality(frame)
        
        # Draw landmarks
        enhanced_frame = self.draw_unified_landmarks(enhanced_frame, hand_landmarks, face_landmarks)
        
        # Add visual effects if requested
        if add_effects:
            enhanced_frame = self.add_visual_effects(enhanced_frame)
        
        return enhanced_frame
