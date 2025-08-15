#!/usr/bin/env python3
"""
Retrain Face Gesture Model with Correct Landmark Count

This script retrains the face gesture model to use 468 landmarks (1404 features)
instead of 478 landmarks (1434 features) to match MediaPipe Face Mesh.
"""

import numpy as np
import json
from pathlib import Path
import sys

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.face_model import FaceGestureModel, create_simple_face_model
from src.face_preprocessing import FaceGesturePreprocessor
import tensorflow as tf

def retrain_face_model():
    """Retrain the face gesture model with correct landmark count"""
    print("=== Retraining Face Gesture Model ===\n")
    
    # Step 1: Reprocess the face data to use 468 landmarks
    print("Step 1: Reprocessing face data...")
    preprocessor = FaceGesturePreprocessor()
    data = preprocessor.preprocess_all()
    
    if not data:
        print("Failed to preprocess data. Exiting.")
        return False
    
    # Step 2: Create and train the model
    print("\nStep 2: Creating and training model...")
    
    # Use simple model for faster training
    model = create_simple_face_model(num_classes=6)
    
    # Train the model
    print("Training model...")
    history = model.fit(
        data['X_train'], data['y_train'],
        validation_data=(data['X_val'], data['y_val']),
        epochs=50,
        batch_size=32,
        verbose=1
    )
    
    # Step 3: Evaluate the model
    print("\nStep 3: Evaluating model...")
    test_loss, test_accuracy = model.evaluate(data['X_test'], data['y_test'], verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    
    # Step 4: Save the model
    print("\nStep 4: Saving model...")
    model_path = "face_models/face_gesture_model_468.h5"
    Path("face_models").mkdir(exist_ok=True)
    model.save(model_path)
    print(f"Model saved to: {model_path}")
    
    # Step 5: Update the unified demo to use the new model
    print("\nStep 5: Updating unified demo...")
    update_unified_demo(model_path)
    
    print("\n=== Retraining Complete ===")
    print("The face gesture model has been retrained with 468 landmarks.")
    print("You can now run: python unified_demo.py")
    
    return True

def update_unified_demo(model_path):
    """Update the unified demo to use the new model path"""
    demo_file = "unified_demo.py"
    
    if Path(demo_file).exists():
        # Read the current file
        with open(demo_file, 'r') as f:
            content = f.read()
        
        # Replace the model path
        old_path = 'face_model_path: str = "face_models/face_gesture_model.h5"'
        new_path = f'face_model_path: str = "{model_path}"'
        
        if old_path in content:
            content = content.replace(old_path, new_path)
            
            # Write back the updated content
            with open(demo_file, 'w') as f:
                f.write(content)
            
            print(f"Updated {demo_file} to use new model path")
        else:
            print(f"Could not find model path in {demo_file}")

def main():
    """Main function"""
    try:
        success = retrain_face_model()
        if success:
            print("\n🎉 Face model retraining completed successfully!")
        else:
            print("\n❌ Face model retraining failed.")
    except Exception as e:
        print(f"\n❌ Error during retraining: {e}")

if __name__ == "__main__":
    main()
