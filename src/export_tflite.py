import sys
from pathlib import Path
import tensorflow as tf

DEFAULT_MODEL = Path('models/hand_gesture_model.h5')
OUTPUT_TFLITE = Path('models/hand_gesture_model.tflite')
OUTPUT_TFLITE_INT8 = Path('models/hand_gesture_model_int8.tflite')


def convert_to_tflite(model_path: Path, out_path: Path, quantize_int8: bool = False):
    model = tf.keras.models.load_model(str(model_path))
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize_int8:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)
    print(f"Saved TFLite model to: {out_path}")


def main():
    model_path = DEFAULT_MODEL
    if not model_path.exists():
        print(f"Model not found at {model_path}. Train a model first.")
        return
    OUTPUT_TFLITE.parent.mkdir(exist_ok=True)
    convert_to_tflite(model_path, OUTPUT_TFLITE, quantize_int8=False)
    try:
        convert_to_tflite(model_path, OUTPUT_TFLITE_INT8, quantize_int8=True)
    except Exception as e:
        print(f"INT8 quantization failed (skipping): {e}")


if __name__ == '__main__':
    main()
