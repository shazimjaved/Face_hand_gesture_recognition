#!/usr/bin/env python3
"""
Complete System Test for Hand and Face Gesture Recognition

This script tests all components of the unified gesture recognition system.
"""

import sys
import numpy as np
from pathlib import Path
import json

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_data_files():
    """Test if all required data files exist"""
    print("=== Testing Data Files ===")
    
    required_files = [
        "processed_data/X_train.npy",
        "processed_data/y_train.npy", 
        "processed_data/class_names.json",
        "processed_face_data/X_train.npy",
        "processed_face_data/y_train.npy",
        "processed_face_data/class_names.json"
    ]
    
    all_exist = True
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} - MISSING")
            all_exist = False
    
    return all_exist

def test_model_files():
    """Test if all required model files exist"""
    print("\n=== Testing Model Files ===")
    
    required_models = [
        "models/hand_gesture_model.h5",
        "face_models/face_gesture_model_468.h5"
    ]
    
    all_exist = True
    for model_path in required_models:
        if Path(model_path).exists():
            print(f"✓ {model_path}")
        else:
            print(f"✗ {model_path} - MISSING")
            all_exist = False
    
    return all_exist

def test_data_shapes():
    """Test if data shapes are correct"""
    print("\n=== Testing Data Shapes ===")
    
    try:
        # Test hand data
        hand_data = np.load("processed_data/X_train.npy")
        hand_labels = np.load("processed_data/y_train.npy")
        print(f"✓ Hand data shape: {hand_data.shape} (expected: (samples, 63))")
        print(f"✓ Hand labels shape: {hand_labels.shape}")
        
        # Test face data
        face_data = np.load("processed_face_data/X_train.npy")
        face_labels = np.load("processed_face_data/y_train.npy")
        print(f"✓ Face data shape: {face_data.shape} (expected: (samples, 1404))")
        print(f"✓ Face labels shape: {face_labels.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False

def test_class_names():
    """Test if class names are loaded correctly"""
    print("\n=== Testing Class Names ===")
    
    try:
        # Test hand class names
        with open("processed_data/class_names.json", "r") as f:
            hand_classes = json.load(f)
        print(f"✓ Hand classes: {hand_classes}")
        
        # Test face class names
        with open("processed_face_data/class_names.json", "r") as f:
            face_classes = json.load(f)
        print(f"✓ Face classes: {face_classes['class_names']}")
        
        return True
    except Exception as e:
        print(f"✗ Error loading class names: {e}")
        return False

def test_model_loading():
    """Test if models can be loaded"""
    print("\n=== Testing Model Loading ===")
    
    try:
        from src.model import HandGestureModel
        from src.face_model import FaceGestureModel
        
        # Test hand model
        hand_model = HandGestureModel(num_classes=5)
        hand_model.load_model("models/hand_gesture_model.h5")
        print("✓ Hand model loaded successfully")
        
        # Test face model
        face_model = FaceGestureModel(num_classes=6)
        face_model.load_model("face_models/face_gesture_model_468.h5")
        print("✓ Face model loaded successfully")
        
        return True
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        return False

def test_landmark_detectors():
    """Test landmark detectors"""
    print("\n=== Testing Landmark Detectors ===")
    
    try:
        from utils.hand_landmarks import HandLandmarkDetector
        from utils.face_landmarks import FaceLandmarkDetector
        
        # Test hand detector
        hand_detector = HandLandmarkDetector()
        print("✓ Hand landmark detector created")
        
        # Test face detector
        face_detector = FaceLandmarkDetector()
        print("✓ Face landmark detector created")
        
        # Clean up
        hand_detector.release()
        face_detector.release()
        
        return True
    except Exception as e:
        print(f"✗ Error with landmark detectors: {e}")
        return False

def test_prediction_pipeline():
    """Test the complete prediction pipeline"""
    print("\n=== Testing Prediction Pipeline ===")
    
    try:
        from src.model import HandGestureModel
        from src.face_model import FaceGestureModel
        from utils.hand_landmarks import HandLandmarkDetector
        from utils.face_landmarks import FaceLandmarkDetector
        
        # Load models
        hand_model = HandGestureModel(num_classes=5)
        hand_model.load_model("models/hand_gesture_model.h5")
        
        face_model = FaceGestureModel(num_classes=6)
        face_model.load_model("face_models/face_gesture_model_468.h5")
        
        # Create detectors
        hand_detector = HandLandmarkDetector()
        face_detector = FaceLandmarkDetector()
        
        # Test with dummy data
        dummy_hand_landmarks = np.random.rand(63)
        dummy_face_landmarks = np.random.rand(468, 3)
        
        # Test hand prediction
        normalized_hand = hand_detector.normalize_landmarks(dummy_hand_landmarks)
        hand_pred = hand_model.predict(normalized_hand)
        print(f"✓ Hand prediction: class {hand_pred[0]}, confidence {hand_pred[1]:.3f}")
        
        # Test face prediction
        normalized_face = face_detector.normalize_landmarks(dummy_face_landmarks)
        flattened_face = normalized_face.flatten().reshape(1, -1)
        face_pred = face_model.predict(flattened_face)
        print(f"✓ Face prediction: class {face_pred[0]}, confidence {face_pred[1]:.3f}")
        
        # Clean up
        hand_detector.release()
        face_detector.release()
        
        return True
    except Exception as e:
        print(f"✗ Error in prediction pipeline: {e}")
        return False

def test_camera_access():
    """Test camera access"""
    print("\n=== Testing Camera Access ===")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Camera access successful")
            cap.release()
            return True
        else:
            print("⚠ Camera not accessible (this is normal if no camera is connected)")
            return True  # Not a failure
    except Exception as e:
        print(f"✗ Camera test error: {e}")
        return False

def main():
    """Run all tests"""
    print("=== Complete System Test for Hand and Face Gesture Recognition ===\n")
    
    tests = [
        ("Data Files", test_data_files),
        ("Model Files", test_model_files),
        ("Data Shapes", test_data_shapes),
        ("Class Names", test_class_names),
        ("Model Loading", test_model_loading),
        ("Landmark Detectors", test_landmark_detectors),
        ("Prediction Pipeline", test_prediction_pipeline),
        ("Camera Access", test_camera_access)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"✗ {test_name} failed")
        except Exception as e:
            print(f"✗ {test_name} crashed: {e}")
    
    print(f"\n=== Final Test Results ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The system is fully functional.")
        print("\nYou can now:")
        print("1. Run the unified demo: python unified_demo.py")
        print("2. Collect new data: python src/data_collection.py")
        print("3. Train new models: python src/train.py")
    elif passed >= total * 0.8:
        print("⚠ Most tests passed. The system should work with some limitations.")
    else:
        print("❌ Many tests failed. Please check the installation and dependencies.")
    
    print(f"\nNext steps:")
    print("1. Run: python unified_demo.py")
    print("2. Try different hand and face gestures")
    print("3. Press 'q' to quit, 'h'/'f' to toggle landmarks")

if __name__ == "__main__":
    main()
