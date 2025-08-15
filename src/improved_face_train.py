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

from src.improved_face_model import ImprovedFaceGestureModel
import config

class ImprovedFaceGestureTrainer:
    """
    Train improved face gesture recognition model
    """
    
    def __init__(self, data_dir: str = "enhanced_face_data", model_dir: str = "improved_face_models"):
        """
        Initialize the improved trainer
        
        Args:
            data_dir: Directory containing enhanced face gesture data
            model_dir: Directory to save trained models
        """
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Data containers
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None
        self.class_names = None
        
        print(f"Improved face gesture trainer initialized")
        print(f"Data directory: {self.data_dir}")
        print(f"Model directory: {self.model_dir}")
    
    def load_enhanced_data(self):
        """Load enhanced face gesture data"""
        print("Loading enhanced face gesture data...")
        
        # Get class names
        class_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        self.class_names = [d.name for d in class_dirs]
        self.class_names.sort()
        
        print(f"Found {len(self.class_names)} classes: {self.class_names}")
        
        # Load data
        X_data = []
        y_data = []
        
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = self.data_dir / class_name
            sample_files = list(class_dir.glob("*.npy"))
            
            print(f"Loading {len(sample_files)} samples for class '{class_name}'")
            
            for sample_file in sample_files:
                try:
                    landmarks = np.load(sample_file)
                    
                    # Validate landmark shape
                    if landmarks.shape == (478, 3):
                        X_data.append(landmarks)
                        y_data.append(class_idx)
                    else:
                        print(f"Warning: Skipping {sample_file} - incorrect shape {landmarks.shape}")
                        
                except Exception as e:
                    print(f"Error loading {sample_file}: {e}")
        
        # Convert to numpy arrays
        X_data = np.array(X_data)
        y_data = np.array(y_data)
        
        print(f"Loaded {len(X_data)} total samples")
        print(f"Data shape: {X_data.shape}")
        print(f"Labels shape: {y_data.shape}")
        
        # Split data
        self._split_data(X_data, y_data)
        
        # Save class names
        class_info = {
            "class_names": self.class_names,
            "num_classes": len(self.class_names)
        }
        
        with open(self.model_dir / "class_names.json", "w") as f:
            json.dump(class_info, f, indent=2)
        
        print("Data loading completed!")
    
    def _split_data(self, X_data: np.ndarray, y_data: np.ndarray, 
                   train_ratio: float = 0.7, val_ratio: float = 0.15):
        """
        Split data into train, validation, and test sets
        
        Args:
            X_data: Feature data
            y_data: Label data
            train_ratio: Ratio for training data
            val_ratio: Ratio for validation data
        """
        # Calculate split indices
        n_samples = len(X_data)
        n_train = int(n_samples * train_ratio)
        n_val = int(n_samples * val_ratio)
        
        # Shuffle data
        indices = np.random.permutation(n_samples)
        X_shuffled = X_data[indices]
        y_shuffled = y_data[indices]
        
        # Split data
        self.X_train = X_shuffled[:n_train]
        self.y_train = y_shuffled[:n_train]
        self.X_val = X_shuffled[n_train:n_train + n_val]
        self.y_val = y_shuffled[n_train:n_train + n_val]
        self.X_test = X_shuffled[n_train + n_val:]
        self.y_test = y_shuffled[n_train + n_val:]
        
        print(f"Data split:")
        print(f"  Training: {len(self.X_train)} samples")
        print(f"  Validation: {len(self.X_val)} samples")
        print(f"  Test: {len(self.X_test)} samples")
    
    def train_improved_model(self, model_type: str = "improved", epochs: int = 100, 
                           batch_size: int = 32, learning_rate: float = 0.001):
        """
        Train the improved face gesture model
        
        Args:
            model_type: Type of model ("improved" or "residual")
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        print(f"\nTraining {model_type} face gesture model...")
        
        # Create and compile model
        model = ImprovedFaceGestureModel(num_classes=len(self.class_names))
        model.compile_model(learning_rate=learning_rate, model_type=model_type)
        
        print("Model architecture:")
        model.model.summary()
        
        # Train with augmentation
        history = model.train_with_augmentation(
            self.X_train, self.y_train,
            self.X_val, self.y_val,
            epochs=epochs,
            batch_size=batch_size,
            patience=15
        )
        
        # Evaluate on test set
        test_loss, test_accuracy = model.model.evaluate(self.X_test, self.y_test, verbose=0)
        print(f"\nTest Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Save model
        model_filename = f"improved_face_gesture_model_{model_type}.h5"
        model_path = self.model_dir / model_filename
        model.save_model(str(model_path))
        
        # Plot training history
        history_plot_path = self.model_dir / f"training_history_{model_type}.png"
        model.plot_training_history(str(history_plot_path))
        
        # Generate detailed evaluation
        self._evaluate_model(model, model_type)
        
        return model, history
    
    def _evaluate_model(self, model, model_type: str):
        """Generate detailed model evaluation"""
        print(f"\nDetailed evaluation for {model_type} model:")
        
        # Predictions
        y_pred_proba = model.model.predict(self.X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred, target_names=self.class_names))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(f'Confusion Matrix - {model_type.capitalize()} Model')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save confusion matrix
        cm_path = self.model_dir / f"confusion_matrix_{model_type}.png"
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {cm_path}")
        plt.show()
        
        # Per-class accuracy
        print("\nPer-class accuracy:")
        for i, class_name in enumerate(self.class_names):
            class_mask = self.y_test == i
            if np.any(class_mask):
                class_accuracy = np.mean(y_pred[class_mask] == i)
                print(f"  {class_name}: {class_accuracy:.3f}")
    
    def train_ensemble_model(self, epochs: int = 100, batch_size: int = 32):
        """Train an ensemble model"""
        print("\nTraining ensemble model...")
        
        # Train individual models
        improved_model, _ = self.train_improved_model("improved", epochs//2, batch_size)
        residual_model, _ = self.train_improved_model("residual", epochs//2, batch_size)
        
        # Create ensemble predictions
        improved_pred = improved_model.model.predict(self.X_test, verbose=0)
        residual_pred = residual_model.model.predict(self.X_test, verbose=0)
        
        # Average predictions
        ensemble_pred_proba = (improved_pred + residual_pred) / 2
        ensemble_pred = np.argmax(ensemble_pred_proba, axis=1)
        
        # Evaluate ensemble
        ensemble_accuracy = np.mean(ensemble_pred == self.y_test)
        print(f"\nEnsemble Test Accuracy: {ensemble_accuracy:.4f}")
        
        # Save ensemble info
        ensemble_info = {
            "model_type": "ensemble",
            "models": ["improved", "residual"],
            "test_accuracy": float(ensemble_accuracy)
        }
        
        with open(self.model_dir / "ensemble_info.json", "w") as f:
            json.dump(ensemble_info, f, indent=2)
        
        return ensemble_pred, ensemble_accuracy
    
    def compare_models(self):
        """Compare different model architectures"""
        print("Comparing different model architectures...")
        
        results = {}
        
        # Train and evaluate different models
        model_types = ["improved", "residual"]
        
        for model_type in model_types:
            print(f"\n{'='*50}")
            model, _ = self.train_improved_model(model_type, epochs=50, batch_size=32)
            
            # Evaluate
            test_loss, test_accuracy = model.model.evaluate(self.X_test, self.y_test, verbose=0)
            results[model_type] = {
                "accuracy": test_accuracy,
                "loss": test_loss
            }
        
        # Print comparison
        print(f"\n{'='*50}")
        print("MODEL COMPARISON")
        print(f"{'='*50}")
        
        for model_type, metrics in results.items():
            print(f"{model_type.capitalize()} Model:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Loss: {metrics['loss']:.4f}")
        
        # Find best model
        best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
        print(f"\nBest model: {best_model.capitalize()} (Accuracy: {results[best_model]['accuracy']:.4f})")
        
        return results
    
    def train_complete_pipeline(self):
        """Run complete training pipeline"""
        print("🎭 Improved Face Gesture Training Pipeline")
        print("=" * 50)
        
        # Load data
        self.load_enhanced_data()
        
        # Compare models
        results = self.compare_models()
        
        # Train ensemble
        ensemble_pred, ensemble_acc = self.train_ensemble_model()
        
        print(f"\n🎉 Training pipeline completed!")
        print(f"Best individual model accuracy: {max(r['accuracy'] for r in results.values()):.4f}")
        print(f"Ensemble model accuracy: {ensemble_acc:.4f}")
        
        return results

def main():
    """Main function to run improved training"""
    try:
        trainer = ImprovedFaceGestureTrainer()
        trainer.train_complete_pipeline()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
