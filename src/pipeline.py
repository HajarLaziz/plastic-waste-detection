
from pathlib import Path
from uuid import uuid4
import json

from src.detector import WasteDetector
from src.database import WasteDatabase
from src.analytics import WasteAnalytics


ROOT = Path(__file__).resolve().parents[1]


class WasteDetectionPipeline:

    # ======================================
    # 1. Initialization
    # ======================================

    def __init__(
        self,
        confidence=0.30,
        image_size=1280
    ):

        self.detector = WasteDetector(
            confidence=confidence,
            iou=0.35,
            image_size=image_size,
            device="cpu"
        )

        self.database = WasteDatabase()

        self.analytics = WasteAnalytics(
            self.database
        )

    # ======================================
    # 2. Analyze an image
    # ======================================

    def analyze_image(self, image_path):

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        analysis_id = uuid4().hex

        # Run optimized YOLO11m
        result = self.detector.detect(image_path)

        # Output image
        output_path = (
            ROOT / "outputs" / "images" /
            f"{analysis_id}.jpg"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.detector.save_result(
            result["annotated_image"],
            output_path
        )

        # Save analysis to SQLite
        database_id = self.database.save_analysis(
            filename=image_path.name,
            result=result,
            output_path=str(output_path)
        )

        # JSON report
        report_path = (
            ROOT / "outputs" / "reports" /
            f"{analysis_id}.json"
        )

        report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        report = {
            "analysis_id": database_id,
            "filename": image_path.name,
            "model": self.detector.get_model_info(),
            "statistics": result["statistics"],
            "detections": result["detections"],
            "output_image": str(output_path),
            "report_path": str(report_path)
        }

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        return report

    # ======================================
    # 3. Analyze multiple images
    # ======================================

    def analyze_multiple_images(self, image_paths):

        reports = []

        for image_path in image_paths:

            report = self.analyze_image(image_path)

            reports.append(report)

        return reports

    # ======================================
    # 4. Dashboard statistics
    # ======================================

    def get_dashboard_data(self):

        return self.analytics.get_dashboard_data()

    # ======================================
    # 5. Analysis history
    # ======================================

    def get_history(self):

        return self.database.get_history()
