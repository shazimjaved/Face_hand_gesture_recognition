import numpy as np
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
import json

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.model import HandGestureModel, create_simple_model
from src.preprocessing import DataPreprocessor

class ModelTrainer:
    """
    Train the hand gesture recognition model
    """
    
    def __init__(self, processed_data_dir: str = "processed_data", 
                 model_save_dir: str = "models"):
        """
        Initialize the trainer
        
        Args:
            processed_data_dir: Directory containing processed data
            model_save_dir: Directory to save trained models
        """
        self.processed_data_dir = Path(processed_data_dir)
        self.model_save_dir = Path(model_save_dir)
        self.model_save_dir.mkdir(exist_ok=True)
        
        # Load class names if available
        self.class_names = self._load_class_names()
        self.num_classes = len(self.class_names) if self.class_names else 5
        
        # Training parameters
        self.batch_size = 32
        self.epochs = 100
        self.learning_rate = 0.001
        self.patience = 15
        
        # Model
        self.model = None
        self.history = None
        
    def _load_class_names(self):
        json_path = self.processed_data_dir / "class_names.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                names = json.load(f)
                print(f"Loaded class names: {names}")
                return names
        return []
    
    def load_data(self) -> tuple:
        """
        Load processed training data
        
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        print("Loading processed data...")
        
        try:
            X_train = np.load(self.processed_data_dir / "X_train.npy")
            X_val = np.load(self.processed_data_dir / "X_val.npy")
            X_test = np.load(self.processed_data_dir / "X_test.npy")
            y_train = np.load(self.processed_data_dir / "y_train.npy")
            y_val = np.load(self.processed_data_dir / "y_val.npy")
            y_test = np.load(self.processed_data_dir / "y_test.npy")
            
            print(f"Data loaded successfully:")
            print(f"  Training: {X_train.shape[0]} samples")
            print(f"  Validation: {X_val.shape[0]} samples")
            print(f"  Test: {X_test.shape[0]} samples")
            print(f"  Features: {X_train.shape[1]} dimensions")
            print(f"  Classes: {self.num_classes}")
            
            return X_train, X_val, X_test, y_train, y_val, y_test
            
        except FileNotFoundError:
            print("Processed data not found! Please run preprocessing first.")
            return None, None, None, None, None, None
    
    def create_model(self, use_simple: bool = False) -> tf.keras.Model:
        """
        Create and compile the model
        
        Args:
            use_simple: Whether to use simple dense model instead of CNN
            
        Returns:
            Compiled Keras model
        """
        print("Creating model...")
        
        if use_simple:
            print("Using simple dense model")
            self.model = create_simple_model(num_classes=self.num_classes)
        else:
            print("Using CNN model")
            gesture_model = HandGestureModel(num_classes=self.num_classes)
            self.model = gesture_model.build_model()
            gesture_model.compile_model(learning_rate=self.learning_rate)
            self.model = gesture_model.model
        
        # Print model summary
        print("\nModel Architecture:")
        self.model.summary()
        
        return self.model
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray) -> tf.keras.callbacks.History:
        """
        Train the model
        """
        print("Starting model training...")
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=self.patience,
                restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=self.model_save_dir / "best_model.h5",
                monitor='val_accuracy', save_best_only=True, verbose=1
            ),
            tf.keras.callbacks.TensorBoard(
                log_dir=self.model_save_dir / "logs", histogram_freq=1
            )
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=self.batch_size,
            epochs=self.epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
        return self.history
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray):
        """
        Evaluate the trained model on test data
        """
        print("\nEvaluating model on test data...")
        
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        test_accuracy = np.mean(y_pred_classes == y_test)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        print("\nClassification Report:")
        names = self.class_names if self.class_names else ["fist", "open_palm", "thumbs_up", "peace_sign", "pointing"]
        print(classification_report(y_test, y_pred_classes, target_names=names))
        
        cm = confusion_matrix(y_test, y_pred_classes)
        self._plot_confusion_matrix(cm, names)
        
        return test_accuracy, y_pred_classes
    
    def _plot_confusion_matrix(self, cm: np.ndarray, class_names: list):
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plot_path = self.model_save_dir / "confusion_matrix.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {plot_path}")
        plt.show()
    
    def plot_training_history(self):
        if self.history is None:
            print("No training history available!")
            return
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        ax1.plot(self.history.history['loss'], label='Training Loss')
        ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss'); ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.legend(); ax1.grid(True)
        ax2.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax2.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy'); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy'); ax2.legend(); ax2.grid(True)
        plt.tight_layout()
        plot_path = self.model_save_dir / "training_history.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved to: {plot_path}")
        plt.show()
    
    def save_model(self, filename: str = "hand_gesture_model.h5"):
        if self.model is None:
            print("No model to save!")
            return
        model_path = self.model_save_dir / filename
        self.model.save(model_path)
        print(f"Model saved to: {model_path}")
        # Save in Keras format too
        keras_path = self.model_save_dir / "hand_gesture_model.keras"
        self.model.save(keras_path)
        print(f"Model also saved to: {keras_path}")
        history_path = self.model_save_dir / "training_history.npy"
        np.save(history_path, self.history.history)
        print(f"Training history saved to: {history_path}")
    
    def load_pretrained_model(self, model_path: str):
        try:
            self.model = tf.keras.models.load_model(model_path)
            print(f"Pretrained model loaded from: {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")


def main():
    try:
        trainer = ModelTrainer()
        data = trainer.load_data()
        if data[0] is None:
            return
        X_train, X_val, X_test, y_train, y_val, y_test = data
        
        # Use simple model for stability on small datasets
        trainer.create_model(use_simple=True)
        trainer.train_model(X_train, y_train, X_val, y_val)
        trainer.plot_training_history()
        test_accuracy, predictions = trainer.evaluate_model(X_test, y_test)
        trainer.save_model()
        print(f"\nTraining completed successfully!")
        print(f"Final test accuracy: {test_accuracy:.4f}")
        
    except Exception as e:
        print(f"Error during training: {e}")

if __name__ == "__main__":
    main()
