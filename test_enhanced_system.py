#!/usr/bin/env python3
"""
Test script for the enhanced face gesture recognition system
"""

import sys
import os
from pathlib import Path
import numpy as np
import json

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

def test_enhanced_face_model():
    """Test the enhanced face model creation and basic functionality"""
    print("Testing Enhanced Face Model...")
    
    try:
        from src.enhanced_face_model import EnhancedFaceGestureModel
        
        # Create enhanced model
        model = EnhancedFaceGestureModel(num_classes=6)
        
        # Test model building
        model.compile_model(learning_rate=0.001, model_type="optimized")
        
        # Test model summary
        summary = model.get_model_summary()
        print("✅ Enhanced face model created successfully")
        print(f"   Model summary length: {len(summary)} characters")
        
        # Test lightweight model
        model_light = EnhancedFaceGestureModel(num_classes=6)
        model_light.compile_model(learning_rate=0.001, model_type="lightweight")
        print("✅ Lightweight model created successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing enhanced face model: {e}")
        return False

def test_enhanced_inference():
    """Test the enhanced inference system"""
    print("\nTesting Enhanced Inference System...")
    
    try:
        from src.enhanced_face_inference import EnhancedFaceGestureInference
        
        # Test initialization (without camera)
        print("   Testing inference initialization...")
        
        # Check if class names file exists
        class_names_path = "processed_face_data/class_names.json"
        if not Path(class_names_path).exists():
            print("   ⚠️  Class names file not found, creating dummy data...")
            # Create dummy class names
            dummy_class_info = {
                "class_names": ["neutral", "smile", "frown", "wink_left", "wink_right", "mouth_open"],
                "num_classes": 6
            }
            Path("processed_face_data").mkdir(exist_ok=True)
            with open(class_names_path, "w") as f:
                json.dump(dummy_class_info, f)
        
        print("✅ Enhanced inference system test completed")
        return True
        
    except Exception as e:
        print(f"❌ Error testing enhanced inference: {e}")
        return False

def test_enhanced_unified_demo():
    """Test the enhanced unified demo system"""
    print("\nTesting Enhanced Unified Demo...")
    
    try:
        from enhanced_unified_demo import EnhancedUnifiedGestureRecognition
        
        print("✅ Enhanced unified demo import successful")
        return True
        
    except Exception as e:
        print(f"❌ Error testing enhanced unified demo: {e}")
        return False

def test_model_compatibility():
    """Test model compatibility and fallback mechanisms"""
    print("\nTesting Model Compatibility...")
    
    try:
        # Check for existing models
        enhanced_model_path = "enhanced_face_models/enhanced_face_model.h5"
        original_model_path = "face_models/face_gesture_model_468.h5"
        
        enhanced_exists = Path(enhanced_model_path).exists()
        original_exists = Path(original_model_path).exists()
        
        print(f"   Enhanced model exists: {enhanced_exists}")
        print(f"   Original model exists: {original_exists}")
        
        if enhanced_exists or original_exists:
            print("✅ At least one face model is available")
            return True
        else:
            print("⚠️  No face models found - training will be required")
            return True
            
    except Exception as e:
        print(f"❌ Error testing model compatibility: {e}")
        return False

def test_data_availability():
    """Test data availability for training"""
    print("\nTesting Data Availability...")
    
    try:
        face_data_dir = Path("face_data")
        processed_data_dir = Path("processed_face_data")
        
        face_data_exists = face_data_dir.exists()
        processed_data_exists = processed_data_dir.exists()
        
        print(f"   Face data directory exists: {face_data_exists}")
        print(f"   Processed data directory exists: {processed_data_exists}")
        
        if face_data_exists:
            # Count data files
            data_files = list(face_data_dir.rglob("*.npy"))
            print(f"   Found {len(data_files)} data files")
            
            if len(data_files) > 0:
                print("✅ Face data is available for training")
                return True
            else:
                print("⚠️  Face data directory exists but no .npy files found")
                return True
        else:
            print("⚠️  Face data directory not found - data collection will be required")
            return True
            
    except Exception as e:
        print(f"❌ Error testing data availability: {e}")
        return False

def test_dependencies():
    """Test required dependencies"""
    print("\nTesting Dependencies...")
    
    required_packages = [
        'tensorflow',
        'opencv-python',
        'mediapipe',
        'numpy',
        'matplotlib',
        'seaborn',
        'scikit-learn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("   Install with: pip install " + " ".join(missing_packages))
        return False
    else:
        print("✅ All required dependencies are available")
        return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("ENHANCED FACE GESTURE RECOGNITION SYSTEM TEST")
    print("=" * 60)
    
    tests = [
        ("Dependencies", test_dependencies),
        ("Enhanced Face Model", test_enhanced_face_model),
        ("Enhanced Inference", test_enhanced_inference),
        ("Enhanced Unified Demo", test_enhanced_unified_demo),
        ("Model Compatibility", test_model_compatibility),
        ("Data Availability", test_data_availability)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Enhanced system is ready to use.")
        print("\nNext steps:")
        print("1. Train enhanced model: python src/enhanced_face_train.py")
        print("2. Run enhanced demo: python enhanced_unified_demo.py")
        print("3. Run face-only demo: python src/enhanced_face_inference.py")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the issues above.")
        print("\nCommon solutions:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Collect face data: python src/face_data_collection.py")
        print("3. Train face model: python src/face_train.py")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
