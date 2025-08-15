import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from typing import Tuple

class HandGestureModel:
    """
    Convolutional Neural Network for hand gesture classification
    """
    
    def __init__(self, num_classes: int = 5, input_shape: Tuple[int, ...] = (63,)):
        """
        Initialize the model
        
        Args:
            num_classes: Number of gesture classes
            input_shape: Shape of input features (63 for 21 landmarks × 3 coordinates)
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        
    def build_model(self) -> tf.keras.Model:
        """
        Build the CNN model architecture
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Reshape input for CNN processing (63 -> 7x9)
        # This allows us to use 2D convolutions on the landmark data
        reshaped = layers.Reshape((7, 9, 1))(inputs)
        
        # First convolutional block
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(reshaped)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Second convolutional block
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        # Third convolutional block
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.25)(x)
        
        # Flatten and dense layers
        x = layers.Flatten()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs)
        
        return self.model
    
    def compile_model(self, learning_rate: float = 0.001) -> None:
        """
        Compile the model with optimizer, loss, and metrics
        
        Args:
            learning_rate: Learning rate for the optimizer
        """
        if self.model is None:
            self.build_model()
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def get_model_summary(self) -> str:
        """
        Get model summary as string
        
        Returns:
            Model summary string
        """
        if self.model is None:
            self.build_model()
        
        # Capture model summary
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return '\n'.join(summary_list)
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model
        
        Args:
            filepath: Path to the saved model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def predict(self, landmarks: np.ndarray) -> Tuple[int, float]:
        """
        Predict gesture class for given landmarks
        
        Args:
            landmarks: Hand landmark features (63-dimensional array)
            
        Returns:
            Tuple of (predicted_class, confidence_score)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Ensure correct shape
        if landmarks.ndim == 1:
            landmarks = landmarks.reshape(1, -1)
        
        # Make prediction
        predictions = self.model.predict(landmarks, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        return predicted_class, confidence
    
    def predict_batch(self, landmarks_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict gesture classes for a batch of landmarks
        
        Args:
            landmarks_batch: Batch of hand landmark features
            
        Returns:
            Tuple of (predicted_classes, confidence_scores)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Make predictions
        predictions = self.model.predict(landmarks_batch, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        confidence_scores = np.max(predictions, axis=1)
        
        return predicted_classes, confidence_scores

def create_simple_model(num_classes: int = 5) -> tf.keras.Model:
    """
    Create a simpler model for faster training and inference
    
    Args:
        num_classes: Number of gesture classes
        
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(63,)),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
