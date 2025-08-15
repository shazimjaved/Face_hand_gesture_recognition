#!/usr/bin/env python3
"""
Hand Gesture Recognition System - Demo Script

This script demonstrates the complete pipeline of the hand gesture recognition system.
"""

import sys
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

def main():
    """Main demo function"""
    print("=== Hand Gesture Recognition System Demo ===\n")
    
    print("This system can recognize 5 different hand gestures:")
    print("1. Fist")
    print("2. Open Palm") 
    print("3. Thumbs Up")
    print("4. Peace Sign")
    print("5. Pointing Finger\n")
    
    print("To get started:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Collect training data: python src/data_collection.py")
    print("3. Preprocess data: python src/preprocessing.py")
    print("4. Train model: python src/train.py")
    print("5. Run recognition: python src/inference.py\n")
    
    print("The system uses:")
    print("- MediaPipe for hand landmark detection")
    print("- CNN for gesture classification")
    print("- Real-time processing with webcam")
    print("- Data augmentation for better performance\n")
    
    print("For more information, see README.md")
    
    # Check if required directories exist
    data_dir = Path("data")
    models_dir = Path("models")
    
    print("\n=== System Status ===")
    print(f"Data directory: {'✓' if data_dir.exists() else '✗'} {data_dir}")
    print(f"Models directory: {'✓' if models_dir.exists() else '✗'} {models_dir}")
    
    if data_dir.exists():
        data_files = list(data_dir.rglob("*.npy"))
        print(f"Training samples: {len(data_files)}")
    
    if models_dir.exists():
        model_files = list(models_dir.glob("*.h5"))
        print(f"Trained models: {len(model_files)}")

if __name__ == "__main__":
    main()
