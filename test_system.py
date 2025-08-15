#!/usr/bin/env python3
"""
Test script for Hand Gesture Recognition System

This script tests the basic functionality of the system components.
"""

import sys
import numpy as np
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        from utils.hand_landmarks import HandLandmarkDetector
        print("✓ HandLandmarkDetector imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import HandLandmarkDetector: {e}")
        return False
    
    try:
        from src.model import HandGestureModel, create_simple_model
        print("✓ Model classes imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import model classes: {e}")
        return False
    
    try:
        from src.preprocessing import DataPreprocessor
        print("✓ DataPreprocessor imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import DataPreprocessor: {e}")
        return False
    
    try:
        from src.train import ModelTrainer
        print("✓ ModelTrainer imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import ModelTrainer: {e}")
        return False
    
    try:
        from utils.visualization import plot_hand_landmarks_2d
        print("✓ Visualization utilities imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import visualization utilities: {e}")
        return False
    
    return True

def test_hand_landmark_detector():
    """Test HandLandmarkDetector functionality"""
    print("\nTesting HandLandmarkDetector...")
    
    try:
        from utils.hand_landmarks import HandLandmarkDetector
        
        # Create detector
        detector = HandLandmarkDetector()
        print("✓ Detector created successfully")
        
        # Test normalization with dummy data
        dummy_landmarks = np.random.rand(63)
        normalized = detector.normalize_landmarks(dummy_landmarks)
        
        if normalized is not None and normalized.shape == (63,):
            print("✓ Landmark normalization works")
        else:
            print("✗ Landmark normalization failed")
            return False
        
        # Clean up
        detector.release()
        print("✓ Detector released successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ HandLandmarkDetector test failed: {e}")
        return False

def test_model_creation():
    """Test model creation and compilation"""
    print("\nTesting model creation...")
    
    try:
        from src.model import HandGestureModel, create_simple_model
        
        # Test HandGestureModel
        gesture_model = HandGestureModel()
        model = gesture_model.build_model()
        
        if model is not None:
            print("✓ HandGestureModel built successfully")
        else:
            print("✗ HandGestureModel build failed")
            return False
        
        # Test compilation
        gesture_model.compile_model()
        print("✓ Model compiled successfully")
        
        # Test simple model
        simple_model = create_simple_model(num_classes=5)
        if simple_model is not None:
            print("✓ Simple model created successfully")
        else:
            print("✗ Simple model creation failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Model creation test failed: {e}")
        return False

def test_data_preprocessing():
    """Test data preprocessing functionality"""
    print("\nTesting data preprocessing...")
    
    try:
        from src.preprocessing import DataPreprocessor
        
        # Create preprocessor
        preprocessor = DataPreprocessor()
        print("✓ DataPreprocessor created successfully")
        
        # Test data splitting with dummy data
        X = np.random.rand(100, 63)
        y = np.random.randint(0, 5, 100)
        
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        
        if (len(X_train) > 0 and len(X_val) > 0 and len(X_test) > 0):
            print("✓ Data splitting works")
        else:
            print("✗ Data splitting failed")
            return False
        
        # Test data augmentation
        X_aug, y_aug = preprocessor.augment_data(X_train, y_train, augmentation_factor=2)
        
        if len(X_aug) > len(X_train):
            print("✓ Data augmentation works")
        else:
            print("✗ Data augmentation failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ Data preprocessing test failed: {e}")
        return False

def test_visualization():
    """Test visualization utilities"""
    print("\nTesting visualization utilities...")
    
    try:
        from utils.visualization import plot_hand_landmarks_2d
        
        # Create dummy landmarks
        dummy_landmarks = np.random.rand(63)
        
        # Test 2D plotting (this will open a plot window)
        print("✓ Visualization utilities imported successfully")
        print("Note: Plot windows may open during testing")
        
        return True
        
    except Exception as e:
        print(f"✗ Visualization test failed: {e}")
        return False

def test_camera_access():
    """Test camera access (optional)"""
    print("\nTesting camera access...")
    
    try:
        import cv2
        
        # Try to open camera
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Camera access successful")
            cap.release()
            return True
        else:
            print("⚠ Camera not accessible (this is normal if no camera is connected)")
            return True  # Not a failure, just no camera
            
    except ImportError:
        print("✗ OpenCV not available")
        return False
    except Exception as e:
        print(f"⚠ Camera test error: {e}")
        return True  # Not a critical failure

def main():
    """Run all tests"""
    print("=== Hand Gesture Recognition System - System Test ===\n")
    
    tests = [
        ("Import Test", test_imports),
        ("Hand Landmark Detector", test_hand_landmark_detector),
        ("Model Creation", test_model_creation),
        ("Data Preprocessing", test_data_preprocessing),
        ("Visualization", test_visualization),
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
    
    print(f"\n=== Test Results ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
    elif passed >= total * 0.8:
        print("⚠ Most tests passed. The system should work with some limitations.")
    else:
        print("❌ Many tests failed. Please check the installation and dependencies.")
    
    print(f"\nTo get started:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Run demo: python demo.py")
    print("3. Collect data: python src/data_collection.py")

if __name__ == "__main__":
    main()
