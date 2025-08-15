# Face Gesture Recognition Quick Start Guide

This guide will help you quickly set up and use the face gesture recognition system.

## Prerequisites

- Python 3.8 or higher
- Webcam
- Good lighting conditions
- MediaPipe dependencies

## Quick Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Collect Face Gesture Data**
   ```bash
   python src/face_data_collection.py
   ```
   
   This will guide you through collecting data for 6 face gestures:
   - Neutral face
   - Smile
   - Frown
   - Left eye wink
   - Right eye wink
   - Mouth open

3. **Preprocess the Data**
   ```bash
   python src/face_preprocessing.py
   ```

4. **Train the Model**
   ```bash
   python src/face_train.py
   ```

5. **Run Real-time Recognition**
   ```bash
   python src/face_inference.py
   ```

## Data Collection Tips

### Best Practices
- **Good Lighting**: Ensure your face is well-lit
- **Clear Background**: Use a plain background
- **Consistent Distance**: Maintain similar distance from camera
- **Natural Expressions**: Make natural facial expressions
- **Variety**: Collect data with different head angles

### Gesture Instructions
- **Neutral**: Relaxed, natural face
- **Smile**: Natural smile with teeth showing
- **Frown**: Slight frown or sad expression
- **Left Wink**: Close left eye while keeping right open
- **Right Wink**: Close right eye while keeping left open
- **Mouth Open**: Open mouth naturally (like saying "ah")

### Collection Process
1. Run the data collection script
2. Follow on-screen instructions
3. Make the requested gesture
4. Press SPACE to capture when ready
5. Collect 100 samples per gesture (recommended)
6. Move to next gesture with 'n' key

## Model Training

### Training Options
- **CNN Model**: More complex, better accuracy
- **Simple Model**: Faster training, good for testing

### Training Parameters
- **Epochs**: 50 (adjust based on convergence)
- **Batch Size**: 32
- **Learning Rate**: 0.001
- **Early Stopping**: Prevents overfitting

### Expected Performance
- **Training Time**: 10-30 minutes (depending on data size)
- **Accuracy**: 90%+ on test data
- **Processing Speed**: 25+ FPS

## Real-time Recognition

### Controls
- **'q'**: Quit the application
- **Landmarks**: Automatically displayed
- **Confidence**: Shown as percentage and bar

### Recognition Tips
- **Face Visibility**: Ensure your face is clearly visible
- **Stable Position**: Minimize rapid movements
- **Good Lighting**: Maintain consistent lighting
- **Confidence Threshold**: Adjust in code if needed

## Troubleshooting

### Common Issues

**No Face Detected**
- Check lighting conditions
- Ensure face is in camera view
- Clean camera lens
- Check MediaPipe installation

**Low Accuracy**
- Collect more training data
- Improve data quality
- Adjust model parameters
- Check for overfitting

**Slow Performance**
- Reduce camera resolution
- Use simple model
- Close other applications
- Check system resources

### Performance Optimization

**For Better Speed**
```python
# In config.py
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
```

**For Better Accuracy**
```python
# In face_inference.py
self.confidence_threshold = 0.8  # Increase threshold
self.history_size = 10  # Increase smoothing
```

## Advanced Usage

### Custom Gestures
1. Modify `gesture_names` in `face_data_collection.py`
2. Update `num_classes` parameter
3. Retrain the model

### Model Export
```python
# Export to TensorFlow Lite
from src.export_tflite import export_face_model
export_face_model("face_models/face_gesture_model.h5")
```

### Integration
```python
from src.face_inference import FaceGestureInference

# Initialize
inference = FaceGestureInference()

# Get prediction
landmarks = detector.detect_landmarks(frame)
prediction = inference.predict_gesture(landmarks)
```

## Unified System

### Combined Recognition
```bash
python unified_demo.py
```

This runs both hand and face gesture recognition simultaneously, providing:
- Individual gesture recognition
- Combined gesture interpretation
- Toggle landmark visualization
- Real-time analysis

### Gesture Combinations
The system intelligently interprets combinations:
- **Thumbs Up + Smile**: Positive feedback
- **Fist + Frown**: Disagreement
- **Peace Sign + Wink**: Playful peace

## Next Steps

1. **Expand Gesture Set**: Add more facial expressions
2. **Improve Accuracy**: Collect more diverse data
3. **Optimize Performance**: Fine-tune model parameters
4. **Add Applications**: Integrate with other systems
5. **Mobile Deployment**: Optimize for mobile devices

## Support

For issues and questions:
- Check the main README.md
- Review error messages carefully
- Ensure all dependencies are installed
- Verify camera permissions

Happy face gesture recognition! 🎭
