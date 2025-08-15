import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import json
import os
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.face_model import FaceGestureModel, create_simple_face_model
import config

class FaceGestureTrainer:
    """
    Train face gesture recognition model
    """
    
    def __init__(self, data_dir: str = "processed_face_data", model_dir: str = "face_models"):
        """
        Initialize the trainer
        
        Args:
            data_dir: Directory containing processed face gesture data
            model_dir: Directory to save trained models
        """
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Load class names
        with open(self.data_dir / "class_names.json", "r") as f:
            class_info = json.load(f)
            self.class_names = class_info["class_names"]
            self.num_classes = class_info["num_classes"]
        
        # Load data
        self.X_train = np.load(self.data_dir / "X_train.npy")
        self.X_val = np.load(self.data_dir / "X_val.npy")
        self.X_test = np.load(self.data_dir / "X_test.npy")
        self.y_train = np.load(self.data_dir / "y_train.npy")
        self.y_val = np.load(self.data_dir / "y_val.npy")
        self.y_test = np.load(self.data_dir / "y_test.npy")
        
        print(f"Loaded {len(self.X_train)} training samples")
        print(f"Loaded {len(self.X_val)} validation samples")
        print(f"Loaded {len(self.X_test)} test samples")
        print(f"Number of classes: {self.num_classes}")
        print(f"Classes: {self.class_names}")
        
        # Model and training history
        self.model = None
        self.history = None
    
    def create_model(self, model_type: str = "cnn"):
        """
        Create the face gesture model
        
        Args:
            model_type: Type of model ("cnn" or "simple")
        """
        print(f"Creating {model_type} model...")
        
        if model_type == "cnn":
            # Reshape data for CNN (flattened -> 478x3)
            X_train_reshaped = self.X_train.reshape(-1, 478, 3)
            X_val_reshaped = self.X_val.reshape(-1, 478, 3)
            X_test_reshaped = self.X_test.reshape(-1, 478, 3)
            
            # Create CNN model
            self.model = FaceGestureModel(num_classes=self.num_classes)
            self.model.build_model()
            self.model.compile_model(learning_rate=config.LEARNING_RATE)
            
            # Update data for CNN
            self.X_train_cnn = X_train_reshaped
            self.X_val_cnn = X_val_reshaped
            self.X_test_cnn = X_test_reshaped
            
        elif model_type == "simple":
            # Create simple dense model
            self.model = create_simple_face_model(num_classes=self.num_classes)
            
            # Keep data flattened for simple model
            self.X_train_cnn = self.X_train
            self.X_val_cnn = self.X_val
            self.X_test_cnn = self.X_test
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        print("Model created successfully!")
        # Print model summary for both model types
        if hasattr(self.model, 'get_model_summary'):
            print(self.model.get_model_summary())
        else:
            # For Sequential models, use the built-in summary method
            self.model.summary()
    
    def train_model(self, epochs: int = 50, batch_size: int = 32, patience: int = 10):
        """
        Train the face gesture model
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            patience: Early stopping patience
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model() first.")
        
        print("Starting model training...")
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=self.model_dir / "best_face_model.h5",
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            self.X_train_cnn,
            self.y_train,
            validation_data=(self.X_val_cnn, self.y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        print("Evaluating model...")
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(self.X_test_cnn, self.y_test, verbose=0)
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Test loss: {test_loss:.4f}")
        
        # Predictions
        y_pred = self.model.predict(self.X_test_cnn, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred_classes, target_names=self.class_names))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred_classes)
        self._plot_confusion_matrix(cm)
        
        return test_accuracy, test_loss
    
    def _plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Face Gesture Recognition Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(self.model_dir / "face_confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Confusion matrix saved to {self.model_dir / 'face_confusion_matrix.png'}")
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.model_dir / "face_training_history.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training history saved to {self.model_dir / 'face_training_history.png'}")
    
    def save_model(self, filename: str = "face_gesture_model.h5"):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        model_path = self.model_dir / filename
        # Save model for both model types
        if hasattr(self.model, 'save_model'):
            self.model.save_model(str(model_path))
        else:
            # For Sequential models, use the built-in save method
            self.model.save(str(model_path))
        
        # Save training history
        history_path = self.model_dir / "face_training_history.npy"
        np.save(history_path, self.history.history)
        print(f"Training history saved to {history_path}")
    
    def train_complete_pipeline(self, model_type: str = "cnn", epochs: int = 50, 
                               batch_size: int = 32, patience: int = 10):
        """Complete training pipeline"""
        print("=== Face Gesture Model Training Pipeline ===")
        
        # Create model
        self.create_model(model_type)
        
        # Train model
        self.train_model(epochs, batch_size, patience)
        
        # Evaluate model
        test_accuracy, test_loss = self.evaluate_model()
        
        # Plot training history
        self.plot_training_history()
        
        # Save model
        self.save_model()
        
        print(f"\nTraining completed!")
        print(f"Final test accuracy: {test_accuracy:.4f}")
        print(f"Final test loss: {test_loss:.4f}")
        print(f"Model saved to: {self.model_dir}")

def main():
    """Main function to run face gesture training"""
    try:
        trainer = FaceGestureTrainer()
        trainer.train_complete_pipeline(
            model_type="simple",  # Use simple model to avoid reshape issues
            epochs=50,
            batch_size=32,
            patience=10
        )
    except Exception as e:
        print(f"Error during training: {e}")

if __name__ == "__main__":
    main()
