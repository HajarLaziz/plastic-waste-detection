
from pathlib import Path
from collections import Counter
import time

import cv2
from ultralytics import YOLO


# ==========================================
# 1. Project configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "yolo11n_taco.pt"
IMAGE_PATH = ROOT / "data" / "samples" / "test.jpg"
OUTPUT_PATH = ROOT / "outputs" / "images" / "test_detected.jpg"

IMAGE_SIZE = 960
CONFIDENCE = 0.20
IOU_THRESHOLD = 0.45
DEVICE = "cpu"


# ==========================================
# 2. Check required files
# ==========================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )


# ==========================================
# 3. Load YOLO11n
# ==========================================

print("Loading YOLO11n TACO model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")
print(f"Task: {model.task}")
print(f"Number of classes: {len(model.names)}")
print(f"Device: {DEVICE}")

if model.task != "detect" or len(model.names) != 18:
    raise ValueError("Unexpected model configuration.")


# ==========================================
# 4. Run inference
# ==========================================

start_time = time.perf_counter()

results = model.predict(
    source=str(IMAGE_PATH),
    imgsz=IMAGE_SIZE,
    conf=CONFIDENCE,
    iou=IOU_THRESHOLD,
    augment=False,
    agnostic_nms=False,
    max_det=300,
    device=DEVICE,
    verbose=True
)

elapsed_time = time.perf_counter() - start_time

result = results[0]


# ==========================================
# 5. Extract detections
# ==========================================

class_counts = Counter()
confidences = []

print("\n--- DETECTION RESULTS ---")

for index, box in enumerate(result.boxes, start=1):

    class_id = int(box.cls.item())
    confidence = float(box.conf.item())
    class_name = model.names[class_id]

    class_counts[class_name] += 1
    confidences.append(confidence)

    print(
        f"Object {index}: {class_name} "
        f"| Confidence: {confidence:.2%}"
    )


# ==========================================
# 6. Waste classification
# ==========================================

plastic_classes = {
    "Other plastic",
    "Plastic bag - wrapper",
    "Plastic container",
    "Styrofoam piece"
}

ambiguous_classes = {
    "Bottle cap",
    "Bottle",
    "Cup",
    "Lid",
    "Straw",
    "Other litter",
    "Unlabeled litter"
}

plastic_count = sum(
    count for name, count in class_counts.items()
    if name in plastic_classes
)

ambiguous_count = sum(
    count for name, count in class_counts.items()
    if name in ambiguous_classes
)

other_count = (
    len(result.boxes)
    - plastic_count
    - ambiguous_count
)


# ==========================================
# 7. Display statistics
# ==========================================

print("\n--- WASTE STATISTICS ---")

print(f"Total detections: {len(result.boxes)}")
print(f"Plastic-labelled detections: {plastic_count}")
print(f"Ambiguous detections: {ambiguous_count}")
print(f"Other waste detections: {other_count}")

print("\n--- CLASS DISTRIBUTION ---")

for class_name, count in class_counts.most_common():
    print(f"{class_name}: {count}")

if confidences:
    avg_confidence = sum(confidences) / len(confidences)

    print(f"\nAverage confidence: {avg_confidence:.2%}")

else:
    print("No objects detected.")

print(f"Prediction duration: {elapsed_time:.3f} seconds")


# ==========================================
# 8. Generate and save annotated image
# ==========================================

annotated_image = result.plot(
    conf=True,
    labels=True,
    line_width=2
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

if not cv2.imwrite(str(OUTPUT_PATH), annotated_image):
    raise IOError("Could not save the output image.")

print(f"\nResult saved to: {OUTPUT_PATH}")


# ==========================================
# 9. Display detection result
# ==========================================

window_name = "Plastic Waste Detection - YOLO11n"

cv2.namedWindow(
    window_name,
    cv2.WINDOW_NORMAL
)

cv2.imshow(
    window_name,
    annotated_image
)

cv2.waitKey(0)
cv2.destroyAllWindows()
