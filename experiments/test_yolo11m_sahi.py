
from pathlib import Path
from collections import Counter
import time
import json

from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "yolo11m_garbage.pt"
IMAGE_PATH = ROOT / "data" / "samples" / "test.jpg"

OUTPUT_DIR = ROOT / "outputs" / "images" / "sahi"

REPORT_PATH = (
    ROOT / "outputs" / "reports" /
    "yolo11m_sahi_result.json"
)

CONFIDENCE = 0.25
SLICE_SIZE = 640
IMAGE_SIZE = 960
OVERLAP = 0.25
DEVICE = "cpu"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(IMAGE_PATH)


# ==========================================
# 2. Load YOLO11m + SAHI
# ==========================================

print("Loading YOLO11m + SAHI...")

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(MODEL_PATH),
    confidence_threshold=CONFIDENCE,
    device=DEVICE,
    image_size=IMAGE_SIZE
)

print("Model loaded successfully.")


# ==========================================
# 3. SAHI inference
# ==========================================

start = time.perf_counter()

result = get_sliced_prediction(
    image=str(IMAGE_PATH),
    detection_model=model,

    slice_height=SLICE_SIZE,
    slice_width=SLICE_SIZE,

    overlap_height_ratio=OVERLAP,
    overlap_width_ratio=OVERLAP,

    perform_standard_pred=True,

    postprocess_type="NMS",
    postprocess_match_metric="IOU",
    postprocess_match_threshold=0.45,
    postprocess_class_agnostic=False,

    verbose=1
)

elapsed = time.perf_counter() - start


# ==========================================
# 4. Extract detections
# ==========================================

detections = []
class_counts = Counter()
confidences = []

print("\n--- DETECTION RESULTS ---")

for index, prediction in enumerate(
    result.object_prediction_list,
    start=1
):

    class_name = prediction.category.name
    confidence = float(prediction.score.value)

    x1, y1, x2, y2 = prediction.bbox.to_xyxy()

    class_counts[class_name] += 1
    confidences.append(confidence)

    detections.append({
        "id": index,
        "class_id": int(prediction.category.id),
        "class_name": class_name,
        "confidence": confidence,
        "bbox": {
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2)
        }
    })

    print(
        f"Object {index}: {class_name} "
        f"| Confidence: {confidence:.2%}"
    )


# ==========================================
# 5. Calculate statistics
# ==========================================

total = len(detections)
plastic = class_counts["PLASTIC"]

statistics = {
    "model": "YOLO11m + SAHI",
    "dataset": "Garbage Detection",
    "total_objects": total,
    "plastic_count": plastic,
    "other_waste_count": total - plastic,

    "plastic_percentage": round(
        plastic / total * 100, 2
    ) if total else 0.0,

    "average_confidence": round(
        sum(confidences) / total * 100, 2
    ) if total else 0.0,

    "processing_time": round(elapsed, 3),
    "class_distribution": dict(class_counts),

    "configuration": {
        "confidence": CONFIDENCE,
        "slice_size": SLICE_SIZE,
        "image_size": IMAGE_SIZE,
        "overlap": OVERLAP,
        "postprocess": "NMS",
        "match_threshold": 0.45,
        "device": DEVICE
    }
}

print("\n--- STATISTICS ---")
print(json.dumps(statistics, indent=4))


# ==========================================
# 6. Export annotated image
# ==========================================

result.export_visuals(
    export_dir=str(OUTPUT_DIR),
    file_name="yolo11m_sahi_result",
    rect_th=5,
    text_size=1.0,
    hide_labels=False,
    hide_conf=False
)

output_image = OUTPUT_DIR / "yolo11m_sahi_result.png"

print("\nImage saved:", output_image)


# ==========================================
# 7. Export JSON report
# ==========================================

report = {
    "image": IMAGE_PATH.name,
    "statistics": statistics,
    "detections": detections
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Report saved:", REPORT_PATH)


# ==========================================
# 8. Display result
# ==========================================

Image.open(output_image).show()

print("\nYOLO11m + SAHI completed successfully.")
