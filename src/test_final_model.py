
from pathlib import Path
import json

from src.detector import WasteDetector


ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = ROOT / "data" / "samples" / "test.jpg"

OUTPUT_PATH = (
    ROOT / "outputs" / "images" /
    "final_detection.jpg"
)


def main():

    detector = WasteDetector(
        confidence=0.25,
        image_size=960,
        device="cpu"
    )

    print("\n--- MODEL INFORMATION ---")

    print(json.dumps(
        detector.get_model_info(),
        indent=4
    ))

    result = detector.detect(IMAGE_PATH)

    print("\n--- DETECTION RESULTS ---")

    for detection in result["detections"]:

        print(
            detection["class_name"],
            f"{detection['confidence']:.2%}"
        )

    print("\n--- STATISTICS ---")

    print(json.dumps(
        result["statistics"],
        indent=4
    ))

    detector.save_result(
        result["annotated_image"],
        OUTPUT_PATH
    )

    print("\nImage saved:", OUTPUT_PATH)
    print("Final model test completed successfully.")


if __name__ == "__main__":
    main()
