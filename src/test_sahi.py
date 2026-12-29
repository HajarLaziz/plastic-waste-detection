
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

MODEL_PATH = ROOT / "models" / "yolo11n_taco.pt"
IMAGE_PATH = ROOT / "data" / "samples" / "test.jpg"

OUTPUT_DIR = ROOT / "outputs" / "images" / "sahi"
REPORT_PATH = (
    ROOT / "outputs" / "reports" /
    "sahi_v3.json"
)

CONFIDENCE = 0.25
SLICE_SIZE = 1024
OVERLAP = 0.30

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(IMAGE_PATH)


# ==========================================
# 2. Load YOLO11n + SAHI
# ==========================================

print("Loading YOLO11n + SAHI...")

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(MODEL_PATH),
    confidence_threshold=CONFIDENCE,
    device="cpu",
    image_size=960
)
print("Model loaded successfully.")


# ==========================================
# 3. Run SAHI inference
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
    postprocess_match_threshold=0.50,
    postprocess_class_agnostic=False,

    verbose=1
)
elapsed = time.perf_counter() - start


# ==========================================
# 4. Extract predictions
# ==========================================

detections = []
class_counts = Counter()
confidences = []

print("\n--- SAHI DETECTION RESULTS ---")

for index, prediction in enumerate(
    result.object_prediction_list,
    start=1
):

    name = prediction.category.name
    confidence = float(prediction.score.value)

    bbox = [
        float(value)
        for value in prediction.bbox.to_xyxy()
    ]

    class_counts[name] += 1
    confidences.append(confidence)

    detections.append({
        "id": index,
        "class_name": name,
        "confidence": confidence,
        "bbox": bbox
    })

    print(
        f"Object {index}: {name} "
        f"| Confidence: {confidence:.2%}"
    )


# ==========================================
# 5. Statistics
# ==========================================

total = len(detections)

average_confidence = (
    sum(confidences) / total * 100
    if total else 0
)

statistics = {
    "model": "YOLO11n + SAHI",
    "total_objects": total,
    "average_confidence": round(
        average_confidence, 2
    ),
    "processing_time": round(elapsed, 3),
    "class_distribution": dict(class_counts),
    "slice_size": SLICE_SIZE,
    "overlap": OVERLAP
}

print("\n--- STATISTICS ---")
print(json.dumps(statistics, indent=4))


# ==========================================
# 6. Export annotated image
# ==========================================

result.export_visuals(
    export_dir=str(OUTPUT_DIR),
    file_name="sahi_v3",
    rect_th=5,
    text_size=1.0,
    hide_labels=False,
    hide_conf=False
)

output_image = OUTPUT_DIR / "sahi_v3.png"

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
    json.dump(report, file, indent=4)

print("Report saved:", REPORT_PATH)


# ==========================================
# 8. Display annotated image
# ==========================================

Image.open(output_image).show()

print("\nSAHI test completed successfully.")
