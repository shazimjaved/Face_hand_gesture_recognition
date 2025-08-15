#!/usr/bin/env python3
"""
Installation script for Enhanced Unified Hand and Face Gesture Recognition System
"""

import os
import sys
import subprocess
import platform

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Error: Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def check_webcam():
    """Check if webcam is available"""
    print("📹 Checking webcam availability...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✅ Webcam is available")
            cap.release()
            return True
        else:
            print("⚠️  Warning: Webcam not detected")
            return False
    except ImportError:
        print("⚠️  Warning: OpenCV not installed, cannot check webcam")
        return False

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        "models",
        "face_models", 
        "enhanced_face_models",
        "improved_face_models",
        "processed_data",
        "processed_face_data"
    ]
    
    print("📁 Creating directories...")
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created directory: {directory}")
        else:
            print(f"✅ Directory exists: {directory}")

def check_models():
    """Check if model files exist"""
    print("🤖 Checking model files...")
    
    model_files = [
        "models/hand_gesture_model.h5",
        "face_models/face_gesture_model_468.h5"
    ]
    
    missing_models = []
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"✅ Found: {model_file}")
        else:
            print(f"⚠️  Missing: {model_file}")
            missing_models.append(model_file)
    
    if missing_models:
        print("\n📝 Note: Some model files are missing.")
        print("You may need to train the models or download pre-trained models.")
        print("Run the training scripts to create these files.")
    
    return len(missing_models) == 0

def main():
    """Main installation function"""
    print("🚀 Enhanced Unified Hand and Face Gesture Recognition System")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install requirements
    if not install_requirements():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Check webcam
    check_webcam()
    
    # Check models
    models_ready = check_models()
    
    print("\n" + "=" * 60)
    print("🎉 Installation completed!")
    
    if models_ready:
        print("✅ System is ready to use!")
        print("Run: python enhanced_unified_demo.py")
    else:
        print("⚠️  System installed but models need to be trained/downloaded")
        print("Run training scripts or download pre-trained models")
    
    print("\n📚 For more information, see README.md")
    print("🔗 Repository: https://github.com/Asadrammy/Face_hand_gesture_recognition.git")

if __name__ == "__main__":
    main()
