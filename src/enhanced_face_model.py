import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt

class EnhancedFaceGestureModel:
    """
    Enhanced face gesture recognition model with optimized architecture
    for faster and more accurate recognition
    """
    
    def __init__(self, num_classes: int = 6, input_shape: Tuple[int, ...] = (468, 3)):
        """
        Initialize the enhanced model
        
        Args:
            num_classes: Number of face gesture classes
            input_shape: Shape of input features (468 landmarks × 3 coordinates)
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self.history = None
        self.feature_extractor = None
        
    def extract_facial_features(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Extract optimized facial features for gesture recognition
        
        Args:
            landmarks: Face landmarks array (468, 3)
            
        Returns:
            Optimized feature array
        """
        if landmarks is None or len(landmarks) == 0:
            return None
        
        # Key facial regions for gesture recognition
        # Eye regions (more precise)
        left_eye_outer = landmarks[33:46]  # Left eye outer contour
        left_eye_inner = landmarks[133:145]  # Left eye inner contour
        right_eye_outer = landmarks[362:375]  # Right eye outer contour
        right_eye_inner = landmarks[263:275]  # Right eye inner contour
        
        # Mouth region (more precise)
        mouth_outer = landmarks[61:85]  # Outer mouth contour
        mouth_inner = landmarks[78:88]  # Inner mouth contour
        upper_lip = landmarks[0:17]  # Upper lip
        lower_lip = landmarks[17:22]  # Lower lip
        
        # Eyebrow regions
        left_eyebrow = landmarks[70:83]  # Left eyebrow
        right_eyebrow = landmarks[300:313]  # Right eyebrow
        
        # Nose and face contour
        nose = landmarks[1:10]  # Nose landmarks
        face_contour = landmarks[10:33]  # Face contour
        
        features = []
        
        # 1. Eye openness features (more robust)
        left_eye_height = np.mean([np.linalg.norm(left_eye_outer[i] - left_eye_outer[i+6]) 
                                  for i in range(6)])
        right_eye_height = np.mean([np.linalg.norm(right_eye_outer[i] - right_eye_outer[i+6]) 
                                   for i in range(6)])
        
        # Eye width features
        left_eye_width = np.mean([np.linalg.norm(left_eye_outer[i] - left_eye_outer[i+3]) 
                                 for i in range(3)])
        right_eye_width = np.mean([np.linalg.norm(right_eye_outer[i] - right_eye_outer[i+3]) 
                                  for i in range(3)])
        
        features.extend([left_eye_height, right_eye_height, left_eye_width, right_eye_width])
        
        # 2. Mouth features (more detailed)
        mouth_height = np.mean([np.linalg.norm(mouth_outer[i] - mouth_outer[i+12]) 
                               for i in range(12)])
        mouth_width = np.mean([np.linalg.norm(mouth_outer[i] - mouth_outer[i+6]) 
                              for i in range(6)])
        
        # Lip features
        upper_lip_height = np.mean(upper_lip[:, 1])
        lower_lip_height = np.mean(lower_lip[:, 1])
        
        features.extend([mouth_height, mouth_width, upper_lip_height, lower_lip_height])
        
        # 3. Eyebrow position and shape
        left_eyebrow_height = np.mean(left_eyebrow[:, 1])
        right_eyebrow_height = np.mean(right_eyebrow[:, 1])
        left_eyebrow_curve = np.std(left_eyebrow[:, 1])  # Eyebrow curvature
        right_eyebrow_curve = np.std(right_eyebrow[:, 1])
        
        features.extend([left_eyebrow_height, right_eyebrow_height, 
                        left_eyebrow_curve, right_eyebrow_curve])
        
        # 4. Face orientation and symmetry
        face_center_x = np.mean(face_contour[:, 0])
        face_center_y = np.mean(face_contour[:, 1])
        
        # Symmetry features
        left_side = np.mean(landmarks[0:17, 0])  # Left side of face
        right_side = np.mean(landmarks[17:34, 0])  # Right side of face
        symmetry_score = abs(left_side - right_side)
        
        features.extend([face_center_x, face_center_y, symmetry_score])
        
        # 5. Normalized landmark features (reduced set for efficiency)
        # Select key landmarks for gesture recognition
        key_landmarks = [
            33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,  # Left eye
            362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376,  # Right eye
            61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85,  # Mouth
            70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,  # Left eyebrow
            300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314  # Right eyebrow
        ]
        
        key_landmarks_data = landmarks[key_landmarks].flatten()
        features.extend(key_landmarks_data)
        
        return np.array(features)
    
    def build_optimized_model(self) -> tf.keras.Model:
        """
        Build an optimized model architecture for fast and accurate face gesture recognition
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Feature extraction branch
        # Extract key facial features first
        feature_input = layers.Flatten()(inputs)
        
        # Dense feature extraction with skip connections
        x1 = layers.Dense(256, activation='relu')(feature_input)
        x1 = layers.BatchNormalization()(x1)
        x1 = layers.Dropout(0.2)(x1)
        
        # Skip connection
        skip1 = layers.Dense(256, activation='relu')(feature_input)
        x1 = layers.Add()([x1, skip1])
        
        x2 = layers.Dense(128, activation='relu')(x1)
        x2 = layers.BatchNormalization()(x2)
        x2 = layers.Dropout(0.2)(x2)
        
        # Skip connection
        skip2 = layers.Dense(128, activation='relu')(feature_input)
        x2 = layers.Add()([x2, skip2])
        
        # Attention mechanism for important landmarks
        attention_weights = layers.Dense(468, activation='softmax')(x2)
        attention_weights = layers.Reshape((468, 1))(attention_weights)
        
        # Apply attention to landmarks
        reshaped_input = layers.Reshape((468, 3))(inputs)
        attended_landmarks = layers.Multiply()([reshaped_input, attention_weights])
        
        # Process attended landmarks
        x3 = layers.Dense(128, activation='relu')(attended_landmarks)
        x3 = layers.BatchNormalization()(x3)
        x3 = layers.Dropout(0.2)(x3)
        
        # Global pooling
        x3 = layers.GlobalAveragePooling1D()(x3)
        
        # Combine features
        combined = layers.Concatenate()([x2, x3])
        
        # Final classification layers
        x4 = layers.Dense(128, activation='relu')(combined)
        x4 = layers.BatchNormalization()(x4)
        x4 = layers.Dropout(0.3)(x4)
        
        x5 = layers.Dense(64, activation='relu')(x4)
        x5 = layers.BatchNormalization()(x5)
        x5 = layers.Dropout(0.3)(x5)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x5)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs)
        
        return self.model
    
    def build_lightweight_model(self) -> tf.keras.Model:
        """
        Build a lightweight model for faster inference
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(shape=self.input_shape)
        
        # Flatten input
        x = layers.Flatten()(inputs)
        
        # Lightweight dense layers
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs)
        
        return self.model
    
    def compile_model(self, learning_rate: float = 0.001, model_type: str = "optimized") -> None:
        """
        Compile the model with optimized settings
        
        Args:
            learning_rate: Learning rate for the optimizer
            model_type: Type of model to build ("optimized" or "lightweight")
        """
        if model_type == "optimized":
            self.build_optimized_model()
        elif model_type == "lightweight":
            self.build_lightweight_model()
        else:
            raise ValueError("model_type must be 'optimized' or 'lightweight'")
        
        # Use Adam optimizer with optimized settings
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        # Use label smoothing for better generalization
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'sparse_top_k_categorical_accuracy']
        )
    
    def train_with_optimization(self, X_train, y_train, X_val, y_val, 
                               epochs=100, batch_size=32, patience=15):
        """
        Train the model with advanced optimization techniques
        
        Args:
            X_train: Training data
            y_train: Training labels
            X_val: Validation data
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            patience: Early stopping patience
        """
        # Advanced data augmentation
        def advanced_augment_landmarks(landmarks, noise_factor=0.005, rotation_factor=0.01):
            """Advanced augmentation with noise and rotation"""
            # Add small random noise
            noise = np.random.normal(0, noise_factor, landmarks.shape)
            augmented = landmarks + noise
            
            # Small random rotation around Z-axis
            angle = np.random.uniform(-rotation_factor, rotation_factor)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
            
            # Apply rotation to each landmark
            for i in range(len(augmented)):
                augmented[i] = rotation_matrix @ augmented[i]
            
            return augmented
        
        # Create optimized data generator
        def optimized_data_generator(X, y, batch_size, augment=True):
            while True:
                indices = np.random.permutation(len(X))
                for i in range(0, len(X), batch_size):
                    batch_indices = indices[i:i + batch_size]
                    batch_X = X[batch_indices]
                    batch_y = y[batch_indices]
                    
                    if augment:
                        # Apply advanced augmentation
                        augmented_X = np.array([advanced_augment_landmarks(x) for x in batch_X])
                        yield augmented_X, batch_y
                    else:
                        yield batch_X, batch_y
        
        # Advanced callbacks
        callbacks = [
            # Early stopping with patience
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
                'enhanced_face_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            # TensorBoard logging
            tf.keras.callbacks.TensorBoard(
                log_dir='./logs/enhanced_face',
                histogram_freq=1,
                write_graph=True,
                write_images=True
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            optimized_data_generator(X_train, y_train, batch_size, augment=True),
            steps_per_epoch=len(X_train) // batch_size,
            validation_data=(X_val, y_val),
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict_fast(self, landmarks: np.ndarray) -> Tuple[int, float]:
        """
        Fast prediction for real-time inference
        
        Args:
            landmarks: Face landmark features (468×3 array)
            
        Returns:
            Tuple of (predicted_class, confidence_score)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Ensure correct shape - model expects (batch, 468, 3)
        if landmarks.ndim == 2:
            landmarks = np.expand_dims(landmarks, axis=0)  # (468, 3) -> (1, 468, 3)
        elif landmarks.ndim == 1:
            num_points = len(landmarks) // 3
            landmarks = landmarks.reshape(1, num_points, 3)
        
        # Fast prediction with minimal overhead
        predictions = self.model.predict(landmarks, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        return predicted_class, confidence
    
    def predict_with_features(self, landmarks: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """
        Prediction with extracted features for analysis
        
        Args:
            landmarks: Face landmark features (468×3 array)
            
        Returns:
            Tuple of (predicted_class, confidence_score, extracted_features)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Extract features
        features = self.extract_facial_features(landmarks)
        
        # Make prediction
        predicted_class, confidence = self.predict_fast(landmarks)
        
        return predicted_class, confidence, features
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model"""
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        self.model.save(filepath)
        print(f"Enhanced face gesture model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model"""
        self.model = tf.keras.models.load_model(filepath, safe_mode=False)
        print(f"Enhanced face gesture model loaded from {filepath}")
    
    def get_model_summary(self) -> str:
        """Get model summary as string"""
        if self.model is None:
            self.build_optimized_model()
        
        # Capture model summary
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return '\n'.join(summary_list)
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history with enhanced visualization"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Top-5 Accuracy
        if 'sparse_top_k_categorical_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['sparse_top_k_categorical_accuracy'], 
                          label='Training Top-5 Accuracy', linewidth=2)
            axes[1, 0].plot(self.history.history['val_sparse_top_k_categorical_accuracy'], 
                          label='Validation Top-5 Accuracy', linewidth=2)
            axes[1, 0].set_title('Top-5 Accuracy', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-5 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Learning Rate
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'], linewidth=2)
            axes[1, 1].set_title('Learning Rate', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Enhanced training history plot saved to {save_path}")
        
        plt.show()

def create_enhanced_ensemble_model(num_classes: int = 6) -> tf.keras.Model:
    """
    Create an enhanced ensemble model combining multiple optimized architectures
    
    Args:
        num_classes: Number of face gesture classes
        
    Returns:
        Compiled ensemble model
    """
    # Create multiple enhanced models
    model1 = EnhancedFaceGestureModel(num_classes)
    model1.build_optimized_model()
    
    model2 = EnhancedFaceGestureModel(num_classes)
    model2.build_lightweight_model()
    
    # Create ensemble input
    inputs = layers.Input(shape=(468, 3))
    
    # Get predictions from both models
    pred1 = model1.model(inputs)
    pred2 = model2.model(inputs)
    
    # Weighted average of predictions
    ensemble_output = layers.Average()([pred1, pred2])
    
    # Create ensemble model
    ensemble_model = models.Model(inputs=inputs, outputs=ensemble_output)
    
    ensemble_model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return ensemble_model
