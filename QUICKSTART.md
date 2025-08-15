# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Test the System
```bash
python test_system.py
```

### 3. Run Demo
```bash
python demo.py
```

## 📱 Complete Workflow

### Step 1: Collect Training Data
```bash
python src/data_collection.py
```
- Show your hand to the camera
- Make the 5 gestures: fist, open palm, thumbs up, peace sign, pointing
- Collect 100 samples per gesture (press SPACE to capture)
- Press 'n' to move to next gesture class

### Step 2: Preprocess Data
```bash
python src/preprocessing.py
```
- Automatically splits data into train/validation/test sets
- Augments training data for better performance
- Saves processed data to `processed_data/` directory

### Step 3: Train the Model
```bash
python src/train.py
```
- Trains CNN model on your collected data
- Saves best model to `models/` directory
- Shows training progress and final accuracy

### Step 4: Real-time Recognition
```bash
python src/inference.py
```
- Loads trained model
- Real-time gesture recognition from webcam
- Shows confidence scores and FPS

## 🎯 Gesture Examples

| Gesture | Description | Class |
|---------|-------------|-------|
| Fist | Closed hand | 0 |
| Open Palm | Flat hand, fingers extended | 1 |
| Thumbs Up | Thumb pointing up | 2 |
| Peace Sign | Index and middle finger extended | 3 |
| Pointing | Index finger extended | 4 |

## 🔧 Troubleshooting

### Camera Issues
- Ensure webcam is connected and accessible
- Try different camera index (0, 1, 2) in the code
- Check camera permissions

### Model Training Issues
- Ensure you have enough training data (100+ samples per class)
- Try the simple model: `use_simple=True` in `train.py`
- Check GPU availability for faster training

### Performance Issues
- Reduce camera resolution in `config.py`
- Use simple model instead of CNN
- Close other applications using the camera

## 📊 Expected Results

- **Training Accuracy**: 90%+ after 50-100 epochs
- **Test Accuracy**: 85%+ on unseen data
- **Real-time Performance**: 25-30 FPS
- **Recognition Latency**: <100ms

## 🎨 Customization

- Add new gesture classes in `config.py`
- Modify model architecture in `src/model.py`
- Adjust training parameters in `src/train.py`
- Change visualization settings in `utils/visualization.py`

## 📚 Next Steps

- Collect more diverse training data
- Experiment with different model architectures
- Add gesture sequence recognition
- Integrate with other applications
- Deploy to mobile devices

## 🆘 Need Help?

1. Check the main `README.md` for detailed documentation
2. Run `python test_system.py` to diagnose issues
3. Ensure all dependencies are installed correctly
4. Check camera and webcam permissions

Happy gesture recognition! 🖐️✨
