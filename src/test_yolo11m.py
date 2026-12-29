
from pathlib import Path
from collections import Counter
import time
import json

import cv2
from ultralytics import YOLO


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "yolo11m_garbage.pt"
IMAGE_PATH = ROOT / "data" / "samples" / "test.jpg"

OUTPUT_PATH = ROOT / "outputs" / "images" / "yolo11m_result.jpg"
REPORT_PATH = ROOT / "outputs" / "reports" / "yolo11m_result.json"

CONFIDENCE = 0.25
IMAGE_SIZE = 960
IOU = 0.45
DEVICE = "cpu"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(IMAGE_PATH)


# ==========================================
# 2. Load model
# ==========================================

print("Loading YOLO11m Garbage Detection...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")
print("Classes:", model.names)

if model.task != "detect" or len(model.names) != 6:
    raise ValueError("Unexpected model configuration.")


# ==========================================
# 3. Run inference
# ==========================================

start = time.perf_counter()

result = model.predict(
    source=str(IMAGE_PATH),
    imgsz=IMAGE_SIZE,
    conf=CONFIDENCE,
    iou=IOU,
    augment=False,
    agnostic_nms=False,
    device=DEVICE,
    verbose=True
)[0]

elapsed = time.perf_counter() - start


# ==========================================
# 4. Extract detections
# ==========================================

detections = []
counts = Counter()
confidences = []

print("\n--- DETECTION RESULTS ---")

for index, box in enumerate(result.boxes, start=1):

    class_id = int(box.cls.item())
    name = model.names[class_id]
    confidence = float(box.conf.item())

    counts[name] += 1
    confidences.append(confidence)

    detections.append({
        "id": index,
        "class_id": class_id,
        "class_name": name,
        "confidence": confidence,
        "bbox": box.xyxy[0].cpu().tolist()
    })

    print(
        f"Object {index}: {name} "
        f"| Confidence: {confidence:.2%}"
    )


# ==========================================
# 5. Statistics
# ==========================================

total = len(detections)
plastic = counts["PLASTIC"]

statistics = {
    "model": "YOLO11m",
    "dataset": "Garbage Detection",
    "total_objects": total,
    "plastic_count": plastic,
    "other_waste_count": total - plastic,

    "plastic_percentage": round(
        plastic / total * 100, 2
    ) if total else 0,

    "average_confidence": round(
        sum(confidences) / total * 100, 2
    ) if total else 0,

    "processing_time": round(elapsed, 3),
    "inference_ms": round(
        result.speed.get("inference", 0), 2
    ),

    "class_distribution": dict(counts)
}

print("\n--- STATISTICS ---")
print(json.dumps(statistics, indent=4))


# ==========================================
# 6. Annotated image
# ==========================================

annotated = result.plot(
    boxes=True,
    labels=True,
    conf=True,
    line_width=5
)

if not cv2.imwrite(str(OUTPUT_PATH), annotated):
    raise IOError("Cannot save annotated image.")


# ==========================================
# 7. Export JSON report
# ==========================================

with open(REPORT_PATH, "w", encoding="utf-8") as f:

    json.dump({
        "image": IMAGE_PATH.name,
        "statistics": statistics,
        "detections": detections
    }, f, indent=4)

print("\nImage saved:", OUTPUT_PATH)
print("Report saved:", REPORT_PATH)

print("\nYOLO11m test completed successfully.")
