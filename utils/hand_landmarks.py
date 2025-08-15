import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional

class HandLandmarkDetector:
    """
    Hand landmark detection and processing using MediaPipe
    """
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,  # Lowered for speed
            min_tracking_confidence=0.5
        )
    
    def process(self, image: np.ndarray):
        """Return full MediaPipe results for advanced use cases."""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.hands.process(rgb_image)

    def get_first_landmarks(self, results) -> Optional[object]:
        """Extract the first hand landmarks object from results (for drawing)."""
        if results and results.multi_hand_landmarks:
            return results.multi_hand_landmarks[0]
        return None
    
    def detect_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect hand landmarks in the given image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Array of hand landmarks (21 points with x, y, z coordinates) or None
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.hands.process(rgb_image)
        
        if results.multi_hand_landmarks:
            # Get the first hand landmarks
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Extract landmark coordinates
            landmarks = []
            for landmark in hand_landmarks.landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            
            return np.array(landmarks)
        
        return None
    
    def draw_landmarks(self, image: np.ndarray, landmarks) -> np.ndarray:
        """
        Draw hand landmarks on the image
        
        Args:
            image: Input image
            landmarks: Hand landmarks (numpy array or MediaPipe object)
            
        Returns:
            Image with drawn landmarks
        """
        if landmarks is not None:
            # If landmarks is a numpy array, we need to get the MediaPipe object
            if isinstance(landmarks, np.ndarray):
                # Get the MediaPipe results first
                results = self.process(image)
                if results.multi_hand_landmarks:
                    # Draw using the MediaPipe object
                    self.mp_drawing.draw_landmarks(
                        image,
                        results.multi_hand_landmarks[0],
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
            else:
                # If it's already a MediaPipe object, draw directly
                self.mp_drawing.draw_landmarks(
                    image,
                    landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        
        return image
    
    def get_hand_bbox(self, landmarks) -> Optional[Tuple[int, int, int, int]]:
        """
        Get bounding box coordinates for the detected hand
        
        Args:
            landmarks: Hand landmarks from MediaPipe
            
        Returns:
            Tuple of (x_min, y_min, x_max, y_max) or None
        """
        if not landmarks:
            return None
        
        h, w = 480, 640  # Default image dimensions
        
        x_coords = [landmark.x * w for landmark in landmarks.landmark]
        y_coords = [landmark.y * h for landmark in landmarks.landmark]
        
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        # Add padding
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        return (x_min, y_min, x_max, y_max)
    
    def normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmark coordinates to be scale and position invariant
        
        Args:
            landmarks: Raw landmark coordinates
            
        Returns:
            Normalized landmark coordinates
        """
        if landmarks is None:
            return landmarks
        
        if len(landmarks) == 0:
            return landmarks
        
        # Reshape to (21, 3) for easier processing
        landmarks_3d = landmarks.reshape(-1, 3)
        
        # Center the hand by subtracting the wrist position (landmark 0)
        wrist = landmarks_3d[0]
        centered_landmarks = landmarks_3d - wrist
        
        # Scale to make the hand size consistent
        max_distance = np.max(np.linalg.norm(centered_landmarks, axis=1))
        if max_distance > 0:
            normalized_landmarks = centered_landmarks / max_distance
        else:
            normalized_landmarks = centered_landmarks
        
        return normalized_landmarks.flatten()
    
    def release(self):
        """Release MediaPipe resources"""
        self.hands.close()
