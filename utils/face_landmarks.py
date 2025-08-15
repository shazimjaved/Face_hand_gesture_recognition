import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, List, Tuple

class FaceLandmarkDetector:
    """
    Face landmark detection using MediaPipe Face Mesh.
    """
    def __init__(self, static_image_mode: bool = False, max_num_faces: int = 1,
                 min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=False,  # Disabled for speed
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def detect(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return self.face_mesh.process(rgb)

    def detect_landmarks(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect face landmarks and return as numpy array
        
        Args:
            image_bgr: Input BGR image
            
        Returns:
            Numpy array of landmarks (468, 3) or None if no face detected
        """
        results = self.detect(image_bgr)
        
        if results.multi_face_landmarks:
            # Get the first face
            face_landmarks = results.multi_face_landmarks[0]
            
            # Convert to numpy array
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in face_landmarks.landmark])
            return landmarks
        
        return None

    def normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks to be invariant to face position and size
        
        Args:
            landmarks: Face landmarks array (468, 3)
            
        Returns:
            Normalized landmarks array
        """
        if landmarks is None:
            return landmarks
        
        if len(landmarks) == 0:
            return landmarks
        
        # Center the face by subtracting the mean
        center = np.mean(landmarks, axis=0)
        centered = landmarks - center
        
        # Scale by the maximum distance from center
        max_dist = np.max(np.linalg.norm(centered, axis=1))
        if max_dist > 0:
            normalized = centered / max_dist
        else:
            normalized = centered
        
        return normalized

    def extract_face_gesture_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract features relevant for face gesture recognition
        
        Args:
            landmarks: Face landmarks array (468, 3)
            
        Returns:
            Feature array for gesture recognition
        """
        if landmarks is None:
            return None
        
        # Key facial regions for gesture recognition
        # Eye regions
        left_eye = landmarks[33:46]  # Left eye landmarks
        right_eye = landmarks[362:375]  # Right eye landmarks
        
        # Mouth region
        mouth = landmarks[61:85]  # Outer mouth landmarks
        inner_mouth = landmarks[78:88]  # Inner mouth landmarks
        
        # Eyebrow regions
        left_eyebrow = landmarks[70:83]  # Left eyebrow
        right_eyebrow = landmarks[300:313]  # Right eyebrow
        
        # Nose region
        nose = landmarks[1:10]  # Nose landmarks
        
        # Extract features
        features = []
        
        # Eye openness (distance between upper and lower eyelids)
        left_eye_openness = np.mean([np.linalg.norm(left_eye[i] - left_eye[i+6]) for i in range(6)])
        right_eye_openness = np.mean([np.linalg.norm(right_eye[i] - right_eye[i+6]) for i in range(6)])
        features.extend([left_eye_openness, right_eye_openness])
        
        # Mouth openness
        mouth_openness = np.mean([np.linalg.norm(mouth[i] - mouth[i+12]) for i in range(12)])
        features.append(mouth_openness)
        
        # Eyebrow position
        left_eyebrow_height = np.mean(left_eyebrow[:, 1])
        right_eyebrow_height = np.mean(right_eyebrow[:, 1])
        features.extend([left_eyebrow_height, right_eyebrow_height])
        
        # Face orientation (using nose and eye positions)
        face_orientation = np.mean([landmarks[1][0], landmarks[33][0], landmarks[362][0]])  # X-coordinate
        features.append(face_orientation)
        
        # Add all normalized landmarks
        normalized_landmarks = self.normalize_landmarks(landmarks)
        features.extend(normalized_landmarks.flatten())
        
        return np.array(features)

    def get_face_gesture_landmarks(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Get face landmarks optimized for gesture recognition
        
        Args:
            image_bgr: Input BGR image
            
        Returns:
            Normalized landmarks array or None if no face detected
        """
        landmarks = self.detect_landmarks(image_bgr)
        if landmarks is not None:
            return self.normalize_landmarks(landmarks)
        return None

    def draw(self, image_bgr: np.ndarray, results) -> np.ndarray:
        if results and results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                self.mp_drawing.draw_landmarks(
                    image=image_bgr,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_styles.get_default_face_mesh_tesselation_style()
                )
                self.mp_drawing.draw_landmarks(
                    image=image_bgr,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_styles.get_default_face_mesh_contours_style()
                )
        return image_bgr

    def draw_landmarks(self, image_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        Draw face landmarks on image
        
        Args:
            image_bgr: Input BGR image
            landmarks: Face landmarks array
            
        Returns:
            Image with landmarks drawn
        """
        if landmarks is not None:
            # If landmarks is a numpy array, draw using MediaPipe
            if isinstance(landmarks, np.ndarray):
                # Get the MediaPipe results first
                results = self.detect(image_bgr)
                if results.multi_face_landmarks:
                    # Draw using MediaPipe
                    self.mp_drawing.draw_landmarks(
                        image=image_bgr,
                        landmark_list=results.multi_face_landmarks[0],
                        connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_styles.get_default_face_mesh_tesselation_style()
                    )
                    self.mp_drawing.draw_landmarks(
                        image=image_bgr,
                        landmark_list=results.multi_face_landmarks[0],
                        connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_styles.get_default_face_mesh_contours_style()
                    )
            else:
                # Fallback to manual drawing
                h, w = image_bgr.shape[:2]
                
                # Draw key landmarks
                for i, (x, y, z) in enumerate(landmarks):
                    # Convert normalized coordinates to pixel coordinates
                    px, py = int(x * w), int(y * h)
                    
                    # Draw different colors for different regions
                    if i < 33:  # Face contour
                        cv2.circle(image_bgr, (px, py), 2, (0, 255, 0), -1)
                    elif i < 61:  # Eyes and eyebrows
                        cv2.circle(image_bgr, (px, py), 2, (255, 0, 0), -1)
                    elif i < 85:  # Mouth
                        cv2.circle(image_bgr, (px, py), 2, (0, 0, 255), -1)
                    else:  # Other landmarks
                        cv2.circle(image_bgr, (px, py), 1, (128, 128, 128), -1)
        
        return image_bgr

    def release(self):
        self.face_mesh.close()
