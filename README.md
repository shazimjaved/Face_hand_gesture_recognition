# Enhanced Unified Hand and Face Gesture Recognition System

A real-time, high-performance gesture recognition system that combines hand and face gesture detection using MediaPipe and TensorFlow. The system provides fast, accurate recognition with crystal clear visual feedback.

## 🚀 Features

- **Real-time Hand Gesture Recognition**: Detects 5 hand gestures (thumbs_up, fist, peace_sign, pointing, open_palm)
- **Real-time Face Gesture Recognition**: Detects 6 face expressions (smile, frown, neutral, wink_left, wink_right, mouth_open)
- **Combined Gesture Interpretation**: Intelligent combination of hand and face gestures
- **High Performance**: Optimized for speed with 15-25+ FPS
- **Crystal Clear Visualization**: Professional off-white landmark rendering
- **Adaptive Confidence Thresholds**: Dynamic confidence-based recognition
- **Smooth Prediction**: Advanced smoothing algorithms for stable recognition

## 📋 Prerequisites

- Python 3.8+
- Webcam
- Windows/Linux/macOS

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/shazimjaved/Face_hand_gesture_recognition.git
   cd Face_hand_gesture_recognition
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download pre-trained models** (if not included)
   - Place hand gesture models in `models/` directory
   - Place face gesture models in `face_models/` directory

## 🎮 Usage

### Quick Start
```bash
python enhanced_unified_demo.py
```

### Controls
- **'q'** - Quit the application
- **'h'** - Toggle hand landmarks display
- **'f'** - Toggle face landmarks display
- **'d'** - Toggle debug mode
- **'c'** - Toggle confidence bars
- **'s'** - Toggle FPS display

## 📁 Project Structure

```
Face_hand_gesture_recognition/
├── enhanced_unified_demo.py      # Main application
├── src/                          # Source code
│   ├── model.py                  # Hand gesture model
│   ├── face_model.py             # Face gesture model
│   ├── enhanced_face_model.py    # Enhanced face model
│   ├── train.py                  # Training scripts
│   └── inference.py              # Inference utilities
├── utils/                        # Utility functions
│   ├── hand_landmarks.py         # Hand landmark detection
│   ├── face_landmarks.py         # Face landmark detection
│   └── visualization.py          # Visualization utilities
├── models/                       # Hand gesture models
├── face_models/                  # Face gesture models
├── processed_data/               # Processed training data
├── processed_face_data/          # Processed face data
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🎯 Supported Gestures

### Hand Gestures
- **thumbs_up** 👍 - Positive feedback, approval
- **fist** ✊ - Determination, disagreement
- **peace_sign** ✌️ - Peace, victory
- **pointing** 👆 - Directing attention
- **open_palm** 🖐️ - Welcoming, open to discussion

### Face Expressions
- **smile** 😊 - Happiness, positive emotion
- **frown** 😞 - Disappointment, negative emotion
- **neutral** 😐 - Neutral expression
- **wink_left** 😉 - Playful, friendly
- **wink_right** 😉 - Playful, friendly
- **mouth_open** 😮 - Surprise, attention

### Combined Gestures
- **thumbs_up + smile** = "Positive Feedback"
- **fist + frown** = "Disagreement"
- **peace_sign + smile** = "Peace and Joy"
- **pointing + neutral** = "Directing Attention"
- And many more intelligent combinations...

## ⚡ Performance Optimizations

The system has been optimized for maximum speed and responsiveness:

- **Reduced resolution**: 640x480 for faster processing
- **Optimized confidence thresholds**: Faster detection
- **Simplified rendering**: Single-layer landmark drawing
- **Reduced prediction history**: Faster response times
- **Disabled face refinement**: Speed optimization
- **Consistent off-white landmarks**: Clean, professional appearance

## 🔧 Configuration

Key configuration options in `config.py`:
- Camera settings
- Model paths
- Confidence thresholds
- Performance parameters

## 📊 Model Information

- **Hand Model**: 5-class CNN trained on hand landmark data
- **Face Model**: 6-class CNN trained on face landmark data
- **Input**: Normalized landmark coordinates
- **Output**: Gesture classification with confidence scores

## 🎨 Visual Features

- **Off-white landmarks**: Consistent (240, 240, 240) color scheme
- **Real-time confidence bars**: Visual confidence indicators
- **Combined interpretation box**: Central display of gesture meaning
- **FPS counter**: Performance monitoring
- **Model status**: System information display

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [MediaPipe](https://mediapipe.dev/) for landmark detection
- [TensorFlow](https://tensorflow.org/) for machine learning
- [OpenCV](https://opencv.org/) for computer vision

## 📞 Contact

- **GitHub**: [@shazimjaved](https://github.com/shazimjaved)
- **Repository**: [Face_hand_gesture_recognition](https://github.com/shazimjaved/Face_hand_gesture_recognition.git)

## 📈 Performance Metrics

- **FPS**: 15-25+ (optimized)
- **Accuracy**: High confidence recognition
- **Latency**: <100ms response time
- **Memory**: Efficient resource usage

---

**Note**: This system is optimized for real-time performance while maintaining high accuracy. The off-white landmark colors provide a clean, professional appearance suitable for various applications.
