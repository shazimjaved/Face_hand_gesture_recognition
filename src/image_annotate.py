import sys
from pathlib import Path
import cv2

# Ensure project root is on path
sys.path.append(str(Path(__file__).parent.parent))

# Local imports
from utils.face_landmarks import FaceLandmarkDetector
from utils.hand_landmarks import HandLandmarkDetector


def annotate_image(input_path: str, output_path: str | None = None):
    img_path = Path(input_path)
    if not img_path.exists():
        print(f"Input image not found: {img_path}")
        return

    image = cv2.imread(str(img_path))
    if image is None:
        print("Failed to read image")
        return

    # Initialize detectors
    face_det = FaceLandmarkDetector(static_image_mode=True)
    hand_det = HandLandmarkDetector()

    # Face
    face_results = face_det.detect(image)
    image = face_det.draw(image, face_results)

    # Hands (supports only first hand in this quick utility)
    hand_results = hand_det.process(image)
    hand_landmarks = hand_det.get_first_landmarks(hand_results)
    image = hand_det.draw_landmarks(image, hand_landmarks)

    # Save
    if output_path is None:
        output_path = str(img_path.with_name(img_path.stem + "_annotated" + img_path.suffix))
    cv2.imwrite(output_path, image)
    print(f"Annotated image saved to: {output_path}. Open it to see points on face and hand.")

    # Cleanup
    face_det.release()
    hand_det.release()


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/image_annotate.py <input_image> [output_image]")
        return
    input_img = sys.argv[1]
    output_img = sys.argv[2] if len(sys.argv) > 2 else None
    annotate_image(input_img, output_img)


if __name__ == "__main__":
    main()
