
from pathlib import Path
from datetime import datetime, timezone
import sqlite3
import json


ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "database" / "waste_detection_yolo11m.db"


class WasteDatabase:

    def __init__(self, db_path=DB_PATH):

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    def connect(self):

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row

        return connection

    # Create database table
    def initialize_database(self):

        connection = self.connect()

        try:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    analysis_date TEXT NOT NULL,
                    total_objects INTEGER NOT NULL,
                    plastic_count INTEGER NOT NULL,
                    ambiguous_count INTEGER NOT NULL,
                    other_waste_count INTEGER NOT NULL,
                    average_confidence REAL,
                    processing_time REAL,
                    class_distribution TEXT,
                    detections TEXT,
                    output_path TEXT
                )
            """)

            connection.commit()

        finally:
            connection.close()

    # Save an image analysis
    def save_analysis(
        self,
        filename,
        result,
        output_path=""
    ):

        stats = result["statistics"]

        connection = self.connect()

        try:

            cursor = connection.execute("""
                INSERT INTO analyses (
                    filename,
                    analysis_date,
                    total_objects,
                    plastic_count,
                    ambiguous_count,
                    other_waste_count,
                    average_confidence,
                    processing_time,
                    class_distribution,
                    detections,
                    output_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                filename,
                datetime.now(timezone.utc).isoformat(),
                stats["total_objects"],
                stats["plastic_count"],
                stats["ambiguous_count"],
                stats["other_waste_count"],
                stats["average_confidence"],
                stats["processing_time"],
                json.dumps(stats["class_distribution"]),
                json.dumps(result["detections"]),
                str(output_path)
            ))

            connection.commit()

            return cursor.lastrowid

        finally:
            connection.close()

    # Retrieve analysis history
    def get_history(self):

        connection = self.connect()

        try:

            rows = connection.execute("""
                SELECT * FROM analyses
                ORDER BY id DESC
            """).fetchall()

            return [dict(row) for row in rows]

        finally:
            connection.close()

    # Global dashboard statistics
    def get_summary(self):

        connection = self.connect()

        try:

            row = connection.execute("""
                SELECT
                    COUNT(*) AS total_images,
                    COALESCE(SUM(total_objects), 0)
                        AS total_detections,
                    COALESCE(SUM(plastic_count), 0)
                        AS total_plastic,
                    COALESCE(SUM(ambiguous_count), 0)
                        AS total_ambiguous,
                    COALESCE(SUM(other_waste_count), 0)
                        AS total_other_waste,
                    COALESCE(AVG(average_confidence), 0)
                        AS mean_image_confidence
                FROM analyses
            """).fetchone()

            return dict(row)

        finally:
            connection.close()


if __name__ == "__main__":

    database = WasteDatabase()

    print("Database initialized successfully.")
    print("Database path:", database.db_path)
    print("Summary:", database.get_summary())
