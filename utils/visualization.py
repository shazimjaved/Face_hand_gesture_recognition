import matplotlib.pyplot as plt
import numpy as np
import cv2
from typing import List, Tuple, Optional

def plot_hand_landmarks_2d(landmarks: np.ndarray, 
                           title: str = "Hand Landmarks 2D",
                           save_path: Optional[str] = None):
    """
    Plot 2D hand landmarks
    
    Args:
        landmarks: Hand landmarks array (63 elements: 21 points × 3 coordinates)
        title: Plot title
        save_path: Optional path to save the plot
    """
    if landmarks is None or len(landmarks) == 0:
        print("No landmarks to plot")
        return
    
    # Reshape to (21, 3)
    landmarks_3d = landmarks.reshape(-1, 3)
    
    # Extract x, y coordinates (normalized 0-1)
    x_coords = landmarks_3d[:, 0]
    y_coords = landmarks_3d[:, 1]
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot landmarks
    plt.scatter(x_coords, y_coords, c='red', s=100, alpha=0.7)
    
    # Add landmark numbers
    for i, (x, y) in enumerate(zip(x_coords, y_coords)):
        plt.annotate(str(i), (x, y), xytext=(5, 5), 
                    textcoords='offset points', fontsize=8)
    
    # Draw hand connections (simplified)
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17)  # Palm connections
    ]
    
    for start_idx, end_idx in connections:
        if start_idx < len(x_coords) and end_idx < len(x_coords):
            plt.plot([x_coords[start_idx], x_coords[end_idx]], 
                    [y_coords[start_idx], y_coords[end_idx]], 
                    'b-', alpha=0.5, linewidth=1)
    
    # Customize plot
    plt.title(title, fontsize=16)
    plt.xlabel('X Coordinate (normalized)', fontsize=12)
    plt.ylabel('Y Coordinate (normalized)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.xlim(-0.1, 1.1)
    plt.ylim(-0.1, 1.1)
    
    # Invert y-axis to match image coordinates
    plt.gca().invert_yaxis()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()

def plot_hand_landmarks_3d(landmarks: np.ndarray,
                           title: str = "Hand Landmarks 3D",
                           save_path: Optional[str] = None):
    """
    Plot 3D hand landmarks
    
    Args:
        landmarks: Hand landmarks array (63 elements: 21 points × 3 coordinates)
        title: Plot title
        save_path: Optional path to save the plot
    """
    if landmarks is None or len(landmarks) == 0:
        print("No landmarks to plot")
        return
    
    # Reshape to (21, 3)
    landmarks_3d = landmarks.reshape(-1, 3)
    
    # Extract coordinates
    x_coords = landmarks_3d[:, 0]
    y_coords = landmarks_3d[:, 1]
    z_coords = landmarks_3d[:, 2]
    
    # Create 3D figure
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot landmarks
    scatter = ax.scatter(x_coords, y_coords, z_coords, 
                        c=z_coords, cmap='viridis', s=100, alpha=0.7)
    
    # Add landmark numbers
    for i, (x, y, z) in enumerate(zip(x_coords, y_coords, z_coords)):
        ax.text(x, y, z, str(i), fontsize=8)
    
    # Draw hand connections (simplified)
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17)  # Palm connections
    ]
    
    for start_idx, end_idx in connections:
        if start_idx < len(x_coords) and end_idx < len(x_coords):
            ax.plot([x_coords[start_idx], x_coords[end_idx]], 
                   [y_coords[start_idx], y_coords[end_idx]], 
                   [z_coords[start_idx], z_coords[end_idx]], 
                   'b-', alpha=0.5, linewidth=1)
    
    # Customize plot
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('X Coordinate', fontsize=12)
    ax.set_ylabel('Y Coordinate', fontsize=12)
    ax.set_zlabel('Z Coordinate', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20)
    cbar.set_label('Z Coordinate', rotation=270, labelpad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"3D plot saved to: {save_path}")
    
    plt.show()

def plot_gesture_samples(landmarks_list: List[np.ndarray],
                        labels: List[int],
                        gesture_names: List[str],
                         samples_per_class: int = 5,
                         save_path: Optional[str] = None):
    """
    Plot sample landmarks for each gesture class
    
    Args:
        landmarks_list: List of landmark arrays
        labels: List of corresponding labels
        gesture_names: Names of gesture classes
        samples_per_class: Number of samples to show per class
        save_path: Optional path to save the plot
    """
    num_classes = len(gesture_names)
    
    # Create subplots
    fig, axes = plt.subplots(num_classes, samples_per_class, 
                            figsize=(samples_per_class * 3, num_classes * 3))
    
    if num_classes == 1:
        axes = axes.reshape(1, -1)
    
    for class_idx in range(num_classes):
        # Get samples for this class
        class_samples = [landmarks_list[i] for i, label in enumerate(labels) if label == class_idx]
        
        # Limit samples per class
        class_samples = class_samples[:samples_per_class]
        
        for sample_idx, landmarks in enumerate(class_samples):
            ax = axes[class_idx, sample_idx]
            
            if landmarks is not None:
                if len(landmarks) > 0:
                    # Reshape to (21, 3)
                    landmarks_3d = landmarks.reshape(-1, 3)
                
                # Extract x, y coordinates
                x_coords = landmarks_3d[:, 0]
                y_coords = landmarks_3d[:, 1]
                
                # Plot landmarks
                ax.scatter(x_coords, y_coords, c='red', s=50, alpha=0.7)
                
                # Draw simple connections
                connections = [(0, 5), (5, 9), (9, 13), (13, 17)]  # Palm outline
                for start_idx, end_idx in connections:
                    if start_idx < len(x_coords) and end_idx < len(x_coords):
                        ax.plot([x_coords[start_idx], x_coords[end_idx]], 
                               [y_coords[start_idx], y_coords[end_idx]], 
                               'b-', alpha=0.5, linewidth=1)
                
                ax.set_xlim(-0.1, 1.1)
                ax.set_ylim(-0.1, 1.1)
                ax.invert_yaxis()
                ax.grid(True, alpha=0.3)
                ax.set_title(f"Sample {sample_idx + 1}")
            
            if sample_idx == 0:
                ax.set_ylabel(gesture_names[class_idx], fontsize=12, rotation=0, ha='right')
    
    plt.suptitle("Hand Gesture Samples", fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Gesture samples plot saved to: {save_path}")
    
    plt.show()

def create_landmark_video(landmarks_sequence: List[np.ndarray],
                         output_path: str = "landmarks_video.mp4",
                         fps: int = 30):
    """
    Create a video visualization of landmark sequences
    
    Args:
        landmarks_sequence: List of landmark arrays over time
        output_path: Path to save the video
        fps: Frames per second
    """
    if not landmarks_sequence:
        print("No landmarks sequence provided")
        return
    
    # Video parameters
    width, height = 640, 480
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame_idx, landmarks in enumerate(landmarks_sequence):
        # Create blank frame
        frame = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        if landmarks is not None:
            if len(landmarks) > 0:
                # Reshape to (21, 3)
                landmarks_3d = landmarks.reshape(-1, 3)
            
            # Scale coordinates to image dimensions
            x_coords = (landmarks_3d[:, 0] * width).astype(int)
            y_coords = (landmarks_3d[:, 1] * height).astype(int)
            
            # Draw landmarks
            for i, (x, y) in enumerate(zip(x_coords, y_coords)):
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(frame, str(i), (x + 10, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
            
            # Draw connections
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
                (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
                (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
                (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
                (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
                (5, 9), (9, 13), (13, 17)  # Palm connections
            ]
            
            for start_idx, end_idx in connections:
                if (start_idx < len(x_coords) and end_idx < len(x_coords) and
                    x_coords[start_idx] >= 0 and y_coords[start_idx] >= 0 and
                    x_coords[end_idx] >= 0 and y_coords[end_idx] >= 0):
                    cv2.line(frame, (x_coords[start_idx], y_coords[start_idx]),
                            (x_coords[end_idx], y_coords[end_idx]), (255, 0, 0), 2)
        
        # Add frame number
        cv2.putText(frame, f"Frame: {frame_idx}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        # Write frame
        out.write(frame)
    
    # Release video writer
    out.release()
    print(f"Landmark video saved to: {output_path}")

def plot_training_metrics(history, save_path: Optional[str] = None):
    """
    Plot training metrics (loss and accuracy)
    
    Args:
        history: Training history from Keras model.fit()
        save_path: Optional path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    ax1.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracy
    ax2.plot(history.history['accuracy'], label='Training Accuracy')
    if 'val_accuracy' in history.history:
        ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training metrics plot saved to: {save_path}")
    
    plt.show()
