
from collections import Counter
import json


class WasteAnalytics:

    def __init__(self, database):

        self.database = database

    # ======================================
    # 1. Global statistics
    # ======================================

    def get_global_statistics(self):

        summary = self.database.get_summary()
        history = self.database.get_history()

        total = summary["total_detections"]
        plastic = summary["total_plastic"]

        summary["plastic_percentage"] = round(
            plastic / total * 100, 2
        ) if total else 0.0

        # Weighted confidence across detections
        confidence_sum = 0.0
        confidence_count = 0

        for analysis in history:

            detections = json.loads(
                analysis["detections"] or "[]"
            )

            for detection in detections:

                confidence_sum += detection["confidence"]
                confidence_count += 1

        summary["average_confidence"] = round(
            confidence_sum / confidence_count * 100,
            2
        ) if confidence_count else 0.0

        times = [
            item["processing_time"]
            for item in history
            if item["processing_time"] is not None
        ]

        summary["average_processing_time"] = round(
            sum(times) / len(times), 3
        ) if times else 0.0

        return summary

    # ======================================
    # 2. Distribution by class
    # ======================================

    def get_class_distribution(self):

        history = self.database.get_history()

        distribution = Counter()

        for analysis in history:

            classes = json.loads(
                analysis["class_distribution"] or "{}"
            )

            distribution.update(classes)

        return dict(distribution.most_common())

    # ======================================
    # 3. Distribution by category
    # ======================================

    def get_category_distribution(self):

        summary = self.database.get_summary()

        return {
            "Plastic": summary["total_plastic"],
            "Ambiguous": summary["total_ambiguous"],
            "Other waste": summary["total_other_waste"]
        }

    # ======================================
    # 4. Daily detection activity
    # ======================================

    def get_daily_activity(self):

        history = self.database.get_history()

        activity = {}

        for analysis in history:

            date = analysis["analysis_date"][:10]

            if date not in activity:

                activity[date] = {
                    "images": 0,
                    "detections": 0,
                    "plastic": 0
                }

            activity[date]["images"] += 1

            activity[date]["detections"] += (
                analysis["total_objects"]
            )

            activity[date]["plastic"] += (
                analysis["plastic_count"]
            )

        return dict(sorted(activity.items()))

    # ======================================
    # 5. Most detected class
    # ======================================

    def get_top_waste_class(self):

        distribution = self.get_class_distribution()

        if not distribution:
            return None

        name = max(
            distribution,
            key=distribution.get
        )

        return {
            "class_name": name,
            "count": distribution[name]
        }

    # ======================================
    # 6. Complete dashboard data
    # ======================================

    def get_dashboard_data(self):

        return {
            "summary": self.get_global_statistics(),
            "class_distribution":
                self.get_class_distribution(),
            "category_distribution":
                self.get_category_distribution(),
            "daily_activity":
                self.get_daily_activity(),
            "top_waste_class":
                self.get_top_waste_class()
        }
