
from pathlib import Path
import json

import cv2

from detector import WasteDetector


ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = ROOT / "data" / "samples" / "test.jpg"

OUTPUT_PATH = (
    ROOT / "outputs" / "images" / "engine_result.jpg"
)

REPORT_PATH = (
    ROOT / "outputs" / "reports" / "detection.json"
)


def main():

    # Initialize the engine
    detector = WasteDetector(
        confidence=0.20,
        iou=0.45,
        image_size=960,
        device="cpu"
    )

    # Model information
    print("\n--- MODEL INFORMATION ---")

    print(
        json.dumps(
            detector.get_model_info(),
            indent=4
        )
    )

    # Run detection
    result = detector.detect(IMAGE_PATH)

    # Display statistics
    print("\n--- STATISTICS ---")

    print(
        json.dumps(
            result["statistics"],
            indent=4
        )
    )

    # Save annotated image
    detector.save_result(
        result["annotated_image"],
        OUTPUT_PATH
    )

    # Export JSON report
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "model": detector.get_model_info(),
        "image": IMAGE_PATH.name,
        "detections": result["detections"],
        "statistics": result["statistics"]
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nImage saved:", OUTPUT_PATH)
    print("JSON report saved:", REPORT_PATH)

    # Display annotated image
    cv2.namedWindow(
        "YOLO11n Waste Detection Engine",
        cv2.WINDOW_NORMAL
    )

    cv2.imshow(
        "YOLO11n Waste Detection Engine",
        result["annotated_image"]
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
