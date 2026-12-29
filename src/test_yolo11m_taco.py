
from pathlib import Path
import json

from src.detector import WasteDetector


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "yolo11m_taco.pt"
IMAGE_PATH = ROOT / "data" / "samples" / "test.jpg"

OUTPUT_PATH = (
    ROOT / "outputs" / "images" /
    "yolo11m_taco_result.jpg"
)

REPORT_PATH = (
    ROOT / "outputs" / "reports" /
    "yolo11m_taco_result.json"
)

CONFIDENCE = 0.25
IMAGE_SIZE = 960
IOU = 0.45
DEVICE = "cpu"


def main():

    # ======================================
    # 2. Load YOLO11m TACO
    # ======================================

    detector = WasteDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE,
        iou=IOU,
        image_size=IMAGE_SIZE,
        device=DEVICE
    )

    print("\nYOLO11m TACO loaded successfully.")
    print("Number of classes:", len(detector.names))

    # ======================================
    # 3. Run inference
    # ======================================

    result = detector.detect(IMAGE_PATH)

    # ======================================
    # 4. Display detected objects
    # ======================================

    print("\n--- DETECTION RESULTS ---")

    for detection in result["detections"]:

        print(
            f"Object {detection['id']}: "
            f"{detection['class_name']} | "
            f"Confidence: "
            f"{detection['confidence']:.2%}"
        )

    # ======================================
    # 5. Statistics
    # ======================================

    print("\n--- STATISTICS ---")

    print(json.dumps(
        result["statistics"],
        indent=4,
        ensure_ascii=False
    ))

    # ======================================
    # 6. Save annotated image
    # ======================================

    detector.save_result(
        result["annotated_image"],
        OUTPUT_PATH
    )

    # ======================================
    # 7. Export JSON report
    # ======================================

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model_info = detector.get_model_info()
    model_info["model"] = "YOLO11m"

    report = {
        "model": model_info,
        "image": IMAGE_PATH.name,
        "statistics": result["statistics"],
        "detections": result["detections"]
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
    print("Report saved:", REPORT_PATH)

    print("\nYOLO11m TACO test completed successfully.")


if __name__ == "__main__":
    main()
