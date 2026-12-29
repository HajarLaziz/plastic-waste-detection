
from pathlib import Path
import json

from src.pipeline import WasteDetectionPipeline


ROOT = Path(__file__).resolve().parents[1]


def main():

    pipeline = WasteDetectionPipeline(
        confidence=0.20,
        image_size=960
    )

    image_path = (
        ROOT / "data" / "samples" / "test.jpg"
    )

    print("\n--- IMAGE ANALYSIS ---")

    report = pipeline.analyze_image(
        image_path
    )

    print(json.dumps(
        report["statistics"],
        indent=4
    ))

    print("\nAnalysis ID:", report["analysis_id"])
    print("Image saved:", report["output_image"])
    print("Report saved:", report["report_path"])

    print("\n--- DASHBOARD DATA ---")

    dashboard = pipeline.get_dashboard_data()

    print(json.dumps(
        dashboard,
        indent=4
    ))

    print("\n--- DATABASE HISTORY ---")

    history = pipeline.get_history()

    for analysis in history:

        print(
            "ID:", analysis["id"],
            "| Image:", analysis["filename"],
            "| Detections:", analysis["total_objects"]
        )

    print("\nPipeline test completed successfully.")


if __name__ == "__main__":
    main()
