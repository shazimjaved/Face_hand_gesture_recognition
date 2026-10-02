import numpy as np
import tensorflow as tf
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import os
from pathlib import Path
import sys
import time

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.enhanced_face_model import EnhancedFaceGestureModel
from src.face_preprocessing import FaceGesturePreprocessor
import config

class EnhancedFaceTrainer:
    """
    Enhanced face gesture recognition trainer with advanced techniques
    """
    
    def __init__(self, data_dir: str = "enhanced_face_data", 
                 processed_data_dir: str = "processed_face_data",
                 model_save_dir: str = "enhanced_face_models"):
        """
        Initialize the enhanced trainer
        
        Args:
            data_dir: Directory containing face gesture data
            processed_data_dir: Directory for processed data
            model_save_dir: Directory to save trained models
        """
        self.data_dir = Path(data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.model_save_dir = Path(model_save_dir)
        
        # Create directories if they don't exist
        self.model_save_dir.mkdir(exist_ok=True)
        
        # Initialize preprocessor
        self.preprocessor = FaceGesturePreprocessor(data_dir=str(self.data_dir))
        
        # Training parameters
        self.batch_size = 32
        self.epochs = 150
        self.patience = 20
        self.learning_rate = 0.001
        
        # Data augmentation parameters
        self.augmentation_factor = 3  # Multiply dataset size by this factor
        self.noise_factor = 0.005
        self.rotation_factor = 0.01
        
        print("Enhanced Face Gesture Trainer initialized")
    
    def load_and_preprocess_data(self):
        """Load and preprocess face gesture data with enhanced techniques"""
        print("Loading and preprocessing face gesture data...")
        
        # Check if processed data already exists
        processed_files = [
            "X_train.npy", "X_val.npy", "X_test.npy",
            "y_train.npy", "y_val.npy", "y_test.npy",
            "class_names.json"
        ]
        
        all_processed = all((self.processed_data_dir / f).exists() for f in processed_files)
        
        if all_processed:
            print("Loading preprocessed data...")
            X_train = np.load(self.processed_data_dir / "X_train.npy")
            X_val = np.load(self.processed_data_dir / "X_val.npy")
            X_test = np.load(self.processed_data_dir / "X_test.npy")
            y_train = np.load(self.processed_data_dir / "y_train.npy")
            y_val = np.load(self.processed_data_dir / "y_val.npy")
            y_test = np.load(self.processed_data_dir / "y_test.npy")
            
            with open(self.processed_data_dir / "class_names.json", "r") as f:
                class_info = json.load(f)
                class_names = class_info["class_names"]
                num_classes = class_info["num_classes"]
        else:
            print("Processing raw data...")
            # Load and preprocess raw data
            self.preprocessor.load_data()
            X = self.preprocessor.X
            y = self.preprocessor.y
            class_names = self.preprocessor.gesture_names
            
            # Enhanced data preprocessing
            X_processed = self.enhanced_preprocessing(X)
            
            # Split data
            X_temp, X_test, y_temp, y_test = train_test_split(
                X_processed, y, test_size=0.15, random_state=42, stratify=y
            )
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
            )
            
            # Apply data augmentation to training set
            X_train_aug, y_train_aug = self.enhanced_data_augmentation(X_train, y_train)
            
            # Save processed data
            np.save(self.processed_data_dir / "X_train.npy", X_train_aug)
            np.save(self.processed_data_dir / "X_val.npy", X_val)
            np.save(self.processed_data_dir / "X_test.npy", X_test)
            np.save(self.processed_data_dir / "y_train.npy", y_train_aug)
            np.save(self.processed_data_dir / "y_val.npy", y_val)
            np.save(self.processed_data_dir / "y_test.npy", y_test)
            
            # Save class information
            class_info = {
                "class_names": class_names,
                "num_classes": len(class_names)
            }
            with open(self.processed_data_dir / "class_names.json", "w") as f:
                json.dump(class_info, f, indent=2)
            
            X_train, X_val, X_test = X_train_aug, X_val, X_test
            y_train, y_val, y_test = y_train_aug, y_val, y_test
            num_classes = len(class_names)
        
        print(f"Data loaded successfully:")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}")
        print(f"  Test samples: {len(X_test)}")
        print(f"  Number of classes: {num_classes}")
        print(f"  Class names: {class_names}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, class_names, num_classes
    
    def enhanced_preprocessing(self, X: np.ndarray) -> np.ndarray:
        """
        Enhanced preprocessing with better normalization and feature extraction
        
        Args:
            X: Raw landmark data (flattened)
            
        Returns:
            Preprocessed landmark data of shape (N, 468, 3)
        """
        print("Applying enhanced preprocessing...")
        
        processed_data = []
        
        for landmarks_flat in X:
            # Reshape back to (N, 3)
            num_points = len(landmarks_flat) // 3
            landmarks = landmarks_flat.reshape((num_points, 3))
            
            # Ensure correct shape
            if landmarks.shape == (478, 3):
                landmarks = landmarks[:468, :]  # Use standard 468 landmarks
            
            # Enhanced normalization
            normalized = self.enhanced_normalization(landmarks)
            
            # Feature enhancement
            enhanced = self.enhance_features(normalized)
            
            processed_data.append(enhanced)
        
        return np.array(processed_data)
    
    def enhanced_normalization(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Enhanced landmark normalization with better scaling
        
        Args:
            landmarks: Face landmarks array
            
        Returns:
            Normalized landmarks
        """
        if landmarks is None or len(landmarks) == 0:
            return landmarks
        
        # Center the face
        center = np.mean(landmarks, axis=0)
        centered = landmarks - center
        
        # Scale by face size (distance from center to furthest point)
        distances = np.linalg.norm(centered, axis=1)
        max_distance = np.max(distances)
        
        if max_distance > 0:
            normalized = centered / max_distance
        else:
            normalized = centered
        
        return normalized
    
    def enhance_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Enhance facial features for better gesture recognition
        
        Args:
            landmarks: Normalized landmarks
            
        Returns:
            Enhanced landmarks
        """
        # Add feature engineering here if needed
        # For now, return the normalized landmarks
        return landmarks
    
    def enhanced_data_augmentation(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """
        Enhanced data augmentation with multiple techniques
        
        Args:
            X: Training data
            y: Training labels
            
        Returns:
            Augmented data and labels
        """
        print(f"Applying enhanced data augmentation (factor: {self.augmentation_factor})...")
        
        augmented_X = []
        augmented_y = []
        
        for i, (landmarks, label) in enumerate(zip(X, y)):
            # Original data
            augmented_X.append(landmarks)
            augmented_y.append(label)
            
            # Generate augmented versions
            for j in range(self.augmentation_factor - 1):
                augmented_landmarks = self.apply_augmentation(landmarks)
                augmented_X.append(augmented_landmarks)
                augmented_y.append(label)
        
        print(f"Augmentation complete: {len(X)} -> {len(augmented_X)} samples")
        return np.array(augmented_X), np.array(augmented_y)
    
    def apply_augmentation(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply single augmentation to landmarks
        
        Args:
            landmarks: Input landmarks (shape N, 3)
            
        Returns:
            Augmented landmarks
        """
        # Add noise
        noise = np.random.normal(0, self.noise_factor, landmarks.shape)
        augmented = landmarks + noise
        
        # Small rotation around Z-axis
        angle = np.random.uniform(-self.rotation_factor, self.rotation_factor)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rotation_matrix = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
        
        # Apply rotation to each landmark
        for i in range(len(augmented)):
            augmented[i] = rotation_matrix @ augmented[i]
        
        # Small scaling variation
        scale_factor = np.random.uniform(0.95, 1.05)
        augmented = augmented * scale_factor
        
        return augmented
    
    def train_enhanced_model(self, X_train, X_val, y_train, y_val, num_classes, class_names):
        """Train the enhanced face gesture model"""
        print("Training enhanced face gesture model...")
        
        # Create enhanced model
        model = EnhancedFaceGestureModel(num_classes=num_classes)
        
        # Compile with optimized settings
        model.compile_model(learning_rate=self.learning_rate, model_type="optimized")
        
        # Print model summary
        print("\nModel Architecture:")
        print(model.get_model_summary())
        
        # Train with enhanced techniques
        print(f"\nStarting training with {len(X_train)} samples...")
        start_time = time.time()
        
        history = model.train_with_optimization(
            X_train, y_train, X_val, y_val,
            epochs=self.epochs,
            batch_size=self.batch_size,
            patience=self.patience
        )
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        
        # Save the trained model
        model_path = self.model_save_dir / "enhanced_face_model.h5"
        model.save_model(str(model_path))
        
        # Plot training history
        history_path = self.model_save_dir / "enhanced_training_history.png"
        model.plot_training_history(str(history_path))
        
        return model, history
    
    def evaluate_model(self, model, X_test, y_test, class_names):
        """Comprehensive model evaluation"""
        print("Evaluating enhanced model...")
        
        # Make predictions
        predictions = []
        confidences = []
        
        for landmarks in X_test:
            if isinstance(model, EnhancedFaceGestureModel):
                pred_class, confidence = model.predict_fast(landmarks)
            else:
                pred_class, confidence = model.predict(landmarks)
            predictions.append(pred_class)
            confidences.append(confidence)
        
        predictions = np.array(predictions)
        confidences = np.array(confidences)
        
        # Calculate accuracy
        accuracy = np.mean(predictions == y_test)
        print(f"Test Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        report = classification_report(y_test, predictions, target_names=class_names)
        print(report)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, predictions)
        self.plot_confusion_matrix(cm, class_names)
        
        # Confidence analysis
        self.analyze_confidence(confidences, predictions == y_test)
        
        return accuracy, predictions, confidences
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Enhanced Face Gesture Recognition - Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save confusion matrix
        cm_path = self.model_save_dir / "enhanced_confusion_matrix.png"
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Confusion matrix saved to {cm_path}")
    
    def analyze_confidence(self, confidences, correct_predictions):
        """Analyze prediction confidence"""
        plt.figure(figsize=(12, 5))
        
        # Confidence distribution
        plt.subplot(1, 2, 1)
        plt.hist(confidences[correct_predictions], alpha=0.7, label='Correct', bins=20)
        plt.hist(confidences[~correct_predictions], alpha=0.7, label='Incorrect', bins=20)
        plt.xlabel('Confidence')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution')
        plt.legend()
        
        # Accuracy vs Confidence
        plt.subplot(1, 2, 2)
        confidence_bins = np.linspace(0, 1, 11)
        accuracies = []
        bin_centers = []
        
        for i in range(len(confidence_bins) - 1):
            mask = (confidences >= confidence_bins[i]) & (confidences < confidence_bins[i + 1])
            if np.sum(mask) > 0:
                accuracy = np.mean(correct_predictions[mask])
                accuracies.append(accuracy)
                bin_centers.append((confidence_bins[i] + confidence_bins[i + 1]) / 2)
        
        plt.plot(bin_centers, accuracies, 'o-')
        plt.xlabel('Confidence')
        plt.ylabel('Accuracy')
        plt.title('Accuracy vs Confidence')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save confidence analysis
        conf_path = self.model_save_dir / "enhanced_confidence_analysis.png"
        plt.savefig(conf_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Confidence analysis saved to {conf_path}")
    
    def save_training_summary(self, accuracy, training_time, model_path):
        """Save training summary"""
        summary = {
            "accuracy": float(accuracy),
            "training_time_seconds": float(training_time),
            "model_path": str(model_path),
            "training_parameters": {
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "patience": self.patience,
                "learning_rate": self.learning_rate,
                "augmentation_factor": self.augmentation_factor
            }
        }
        
        summary_path = self.model_save_dir / "training_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"Training summary saved to {summary_path}")
    
    def run_training(self):
        """Run the complete enhanced training pipeline"""
        print("=" * 60)
        print("ENHANCED FACE GESTURE RECOGNITION TRAINING")
        print("=" * 60)
        
        try:
            # Load and preprocess data
            X_train, X_val, X_test, y_train, y_val, y_test, class_names, num_classes = self.load_and_preprocess_data()
            
            # Train model
            model, history = self.train_enhanced_model(X_train, X_val, y_train, y_val, num_classes, class_names)
            
            # Evaluate model
            accuracy, predictions, confidences = self.evaluate_model(model, X_test, y_test, class_names)
            
            # Save training summary
            model_path = self.model_save_dir / "enhanced_face_model.h5"
            self.save_training_summary(accuracy, 0, model_path)  # Training time calculated in train_enhanced_model
            
            print("\n" + "=" * 60)
            print("TRAINING COMPLETED SUCCESSFULLY!")
            print(f"Final Test Accuracy: {accuracy:.4f}")
            print(f"Model saved to: {model_path}")
            print("=" * 60)
            
        except Exception as e:
            print(f"Error during training: {e}")
            raise

def main():
    """Main function to run enhanced face gesture training"""
    trainer = EnhancedFaceTrainer()
    trainer.run_training()

if __name__ == "__main__":
    main()
