import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from typing import Tuple
import matplotlib.pyplot as plt

class ImprovedFaceGestureModel:
    """
    Improved face gesture recognition model with better architecture
    """
    
    def __init__(self, num_classes: int = 6, input_shape: Tuple[int, ...] = (478, 3)):
        """
        Initialize the improved model
        
        Args:
            num_classes: Number of face gesture classes
            input_shape: Shape of input features (478 landmarks × 3 coordinates)
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self.history = None
        
    def build_improved_model(self) -> tf.keras.Model:
        """
        Build an improved model architecture for face gestures
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Feature extraction layers
        x = layers.Dense(512, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Attention mechanism for important landmarks
        attention_weights = layers.Dense(478, activation='softmax')(x)
        attention_weights = layers.Reshape((478, 1))(attention_weights)
        attended_features = layers.Multiply()([inputs, attention_weights])
        
        # Process attended features
        x = layers.Dense(256, activation='relu')(attended_features)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Global pooling
        x = layers.GlobalAveragePooling1D()(x)
        
        # Final classification layers
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs)
        
        return self.model
    
    def build_residual_model(self) -> tf.keras.Model:
        """
        Build a residual network model for face gestures
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial processing
        x = layers.Dense(256, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        
        # Residual blocks
        for i in range(3):
            residual = x
            
            # First dense layer in block
            x = layers.Dense(256, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            
            # Second dense layer in block
            x = layers.Dense(256, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            
            # Add residual connection
            x = layers.Add()([x, residual])
            x = layers.Activation('relu')(x)
        
        # Global pooling
        x = layers.GlobalAveragePooling1D()(x)
        
        # Final classification
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs)
        
        return self.model
    
    def compile_model(self, learning_rate: float = 0.001, model_type: str = "improved") -> None:
        """
        Compile the model with optimizer, loss, and metrics
        
        Args:
            learning_rate: Learning rate for the optimizer
            model_type: Type of model to build ("improved" or "residual")
        """
        if model_type == "improved":
            self.build_improved_model()
        elif model_type == "residual":
            self.build_residual_model()
        else:
            raise ValueError("model_type must be 'improved' or 'residual'")
        
        # Use Adam optimizer with learning rate scheduling
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        # Use label smoothing for better generalization
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'sparse_top_k_categorical_accuracy']
        )
    
    def train_with_augmentation(self, X_train, y_train, X_val, y_val, 
                               epochs=100, batch_size=32, patience=15):
        """
        Train the model with data augmentation and advanced techniques
        
        Args:
            X_train: Training data
            y_train: Training labels
            X_val: Validation data
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            patience: Early stopping patience
        """
        # Data augmentation
        def augment_landmarks(landmarks, noise_factor=0.01):
            """Add small random noise to landmarks"""
            noise = np.random.normal(0, noise_factor, landmarks.shape)
            return landmarks + noise
        
        # Create data generator with augmentation
        def data_generator(X, y, batch_size, augment=True):
            while True:
                indices = np.random.permutation(len(X))
                for i in range(0, len(X), batch_size):
                    batch_indices = indices[i:i + batch_size]
                    batch_X = X[batch_indices]
                    batch_y = y[batch_indices]
                    
                    if augment:
                        # Apply augmentation to training data
                        augmented_X = np.array([augment_landmarks(x) for x in batch_X])
                        yield augmented_X, batch_y
                    else:
                        yield batch_X, batch_y
        
        # Callbacks
        callbacks = [
            # Early stopping
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            # Learning rate reduction
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            # Model checkpoint
            tf.keras.callbacks.ModelCheckpoint(
                'best_face_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            data_generator(X_train, y_train, batch_size, augment=True),
            steps_per_epoch=len(X_train) // batch_size,
            validation_data=(X_val, y_val),
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, landmarks: np.ndarray) -> Tuple[int, float]:
        """
        Predict face gesture class for given landmarks
        
        Args:
            landmarks: Face landmark features (478×3 array)
            
        Returns:
            Tuple of (predicted_class, confidence_score)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Ensure correct shape
        if landmarks.ndim == 1:
            landmarks = landmarks.reshape(1, -1)
        elif landmarks.ndim == 2 and landmarks.shape[1] != 3:
            # Flatten if needed
            landmarks = landmarks.reshape(1, -1)
        
        # Make prediction
        predictions = self.model.predict(landmarks, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        return predicted_class, confidence
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model"""
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        self.model.save(filepath)
        print(f"Improved face gesture model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model"""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Improved face gesture model loaded from {filepath}")
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-5 Accuracy
        if 'sparse_top_k_categorical_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['sparse_top_k_categorical_accuracy'], 
                          label='Training Top-5 Accuracy')
            axes[1, 0].plot(self.history.history['val_sparse_top_k_categorical_accuracy'], 
                          label='Validation Top-5 Accuracy')
            axes[1, 0].set_title('Top-5 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-5 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning Rate
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()

def create_ensemble_model(num_classes: int = 6) -> tf.keras.Model:
    """
    Create an ensemble model combining multiple architectures
    
    Args:
        num_classes: Number of face gesture classes
        
    Returns:
        Compiled ensemble model
    """
    # Create multiple models
    model1 = ImprovedFaceGestureModel(num_classes)
    model1.build_improved_model()
    
    model2 = ImprovedFaceGestureModel(num_classes)
    model2.build_residual_model()
    
    # Create ensemble input
    inputs = layers.Input(shape=(478, 3))
    
    # Get predictions from both models
    pred1 = model1.model(inputs)
    pred2 = model2.model(inputs)
    
    # Average the predictions
    ensemble_output = layers.Average()([pred1, pred2])
    
    # Create ensemble model
    ensemble_model = models.Model(inputs=inputs, outputs=ensemble_output)
    
    ensemble_model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return ensemble_model
