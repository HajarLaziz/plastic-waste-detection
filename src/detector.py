
from pathlib import Path
from collections import Counter
import time

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL = ROOT / "models" / "yolo11m_garbage.pt"


class WasteDetector:

    EXPECTED_CLASSES = {
        0: "BIODEGRADABLE",
        1: "CARDBOARD",
        2: "GLASS",
        3: "METAL",
        4: "PAPER",
        5: "PLASTIC"
    }

    # OpenCV colors (BGR)
    CLASS_COLORS = {
        "BIODEGRADABLE": (60, 130, 60),
        "CARDBOARD": (40, 120, 200),
        "GLASS": (220, 200, 30),
        "METAL": (160, 160, 160),
        "PAPER": (255, 140, 40),
        "PLASTIC": (120, 200, 20)
    }

    # ======================================
    # 1. Model initialization
    # ======================================

    def __init__(
        self,
        model_path=DEFAULT_MODEL,
        confidence=0.30,
        iou=0.35,
        image_size=1280,
        device="cpu"
    ):

        self.model_path = Path(model_path)
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = device

        self.other_min_confidence = 0.40

        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        print("Loading optimized YOLO11m...")

        self.model = YOLO(str(self.model_path))
        self.names = self.model.names

        if self.model.task != "detect":
            raise ValueError("Expected a detection model.")

        if self.names != self.EXPECTED_CLASSES:
            raise ValueError("Unexpected model classes.")

        print("YOLO11m initialized successfully.")
        print("Number of classes:", len(self.names))

    # ======================================
    # 2. Waste category
    # ======================================

    def get_waste_category(self, class_name):

        if class_name.upper() == "PLASTIC":
            return "Plastic"

        return "Other waste"

    # ======================================
    # 3. Class-specific confidence
    # ======================================

    def get_class_threshold(self, class_name):

        if class_name == "PLASTIC":
            return self.confidence

        return max(
            self.confidence,
            self.other_min_confidence
        )

    # ======================================
    # 4. Image detection
    # ======================================

    def detect(self, source):

        if isinstance(source, (str, Path)):

            source = Path(source)

            if not source.is_file():
                raise FileNotFoundError(source)

            source = str(source)

        start = time.perf_counter()

        result = self.model.predict(
            source=source,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            augment=False,
            agnostic_nms=False,
            max_det=300,
            verbose=False
        )[0]

        detections = self.extract_detections(result)

        annotated_image = self.draw_detections(
            result.orig_img,
            detections
        )

        statistics = self.calculate_statistics(
            detections
        )

        statistics["processing_time"] = round(
            time.perf_counter() - start,
            4
        )

        statistics["inference_ms"] = float(
            result.speed.get("inference") or 0
        )

        return {
            "detections": detections,
            "statistics": statistics,
            "annotated_image": annotated_image
        }

    # ======================================
    # 5. Extract and filter detections
    # ======================================

    def extract_detections(self, result):

        detections = []

        if result.boxes is None:
            return detections

        for box in result.boxes:

            class_id = int(box.cls.item())
            class_name = self.names[class_id]
            confidence = float(box.conf.item())

            threshold = self.get_class_threshold(
                class_name
            )

            if confidence < threshold:
                continue

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().tolist()
            )

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "id": len(detections) + 1,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,

                "category": self.get_waste_category(
                    class_name
                ),

                "bbox": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2)
                }
            })

        return detections

    # ======================================
    # 6. Draw optimized bounding boxes
    # ======================================

    def draw_detections(self, image, detections):

        annotated = image.copy()

        height, width = annotated.shape[:2]

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = max(
            0.4,
            min(0.8, width / 2000)
        )

        thickness = 2
        text_thickness = 1

        for item in detections:

            bbox = item["bbox"]

            x1 = max(
                0, min(width - 1, int(bbox["x1"]))
            )

            y1 = max(
                0, min(height - 1, int(bbox["y1"]))
            )

            x2 = max(
                0, min(width - 1, int(bbox["x2"]))
            )

            y2 = max(
                0, min(height - 1, int(bbox["y2"]))
            )

            class_name = item["class_name"]
            confidence = item["confidence"]

            color = self.CLASS_COLORS.get(
                class_name,
                (0, 255, 0)
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                thickness
            )

            label = (
                f"{class_name} "
                f"{confidence:.0%}"
            )

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    text_thickness
                )
            )

            label_height = text_height + baseline + 8

            label_x = max(
                0,
                min(x1, width - text_width - 8)
            )

            label_y = max(
                0,
                min(y1 - label_height, height - label_height)
            )

            label_right = min(
                width - 1,
                label_x + text_width + 8
            )

            label_bottom = min(
                height - 1,
                label_y + label_height
            )

            cv2.rectangle(
                annotated,
                (label_x, label_y),
                (label_right, label_bottom),
                color,
                -1
            )

            cv2.putText(
                annotated,
                label,
                (label_x + 4, label_y + text_height + 4),
                font,
                font_scale,
                (0, 0, 0),
                text_thickness,
                cv2.LINE_AA
            )

        return annotated

    # ======================================
    # 7. Calculate statistics
    # ======================================

    def calculate_statistics(self, detections):

        class_counts = Counter(
            item["class_name"]
            for item in detections
        )

        category_counts = Counter(
            item["category"]
            for item in detections
        )

        total = len(detections)

        plastic_count = class_counts["PLASTIC"]

        average_confidence = (
            sum(
                item["confidence"]
                for item in detections
            ) / total * 100
            if total else 0.0
        )

        plastic_percentage = (
            plastic_count / total * 100
            if total else 0.0
        )

        return {
            "total_objects": total,
            "plastic_count": plastic_count,
            "ambiguous_count": 0,

            "other_waste_count": (
                total - plastic_count
            ),

            "plastic_percentage": round(
                plastic_percentage, 2
            ),

            "average_confidence": round(
                average_confidence, 2
            ),

            "class_distribution": dict(
                class_counts
            ),

            "category_distribution": dict(
                category_counts
            )
        }

    # ======================================
    # 8. Save annotated image
    # ======================================

    def save_result(self, image, output_path):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not cv2.imwrite(
            str(output_path),
            image
        ):

            raise IOError(
                f"Cannot save image: {output_path}"
            )

        return str(output_path)

    # ======================================
    # 9. Model information
    # ======================================

    def get_model_info(self):

        return {
            "model": "YOLO11m",
            "dataset": "Garbage Detection",
            "task": self.model.task,
            "number_of_classes": len(self.names),
            "classes": dict(self.names),
            "device": self.device,

            "confidence_threshold": self.confidence,

            "other_waste_confidence_threshold": max(
                self.confidence,
                self.other_min_confidence
            ),

            "iou_threshold": self.iou,
            "image_size": self.image_size,
            "training_epochs": 100
        }
