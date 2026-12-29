
# Plastic Waste Detection

An AI-powered computer vision system for detecting and
monitoring plastic waste in environmental images using
a fine-tuned YOLO11m object detection model.

The application combines deep learning, image processing,
persistent data storage and an interactive analytics dashboard.

## Objectives

- Automatically detect waste in environmental images.
- Identify plastic waste among six waste categories.
- Localize detected objects using bounding boxes.
- Generate detection statistics and confidence scores.
- Store analysis results in a SQLite database.
- Provide an interactive monitoring dashboard.

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| YOLO11m | Object detection |
| Ultralytics | Deep learning framework |
| PyTorch | Model inference |
| OpenCV | Image processing |
| Streamlit | Interactive dashboard |
| SQLite | Persistent data storage |
| Pandas | Data analysis |
| Git and GitHub | Version control |

## Dataset

The final model was fine-tuned on the Garbage Detection
dataset, which contains six waste categories.

Dataset source:

https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection

### Waste categories

| Class ID | Waste category |
|---|---|
| 0 | Biodegradable |
| 1 | Cardboard |
| 2 | Glass |
| 3 | Metal |
| 4 | Paper |
| 5 | Plastic |

## Model Development

Several configurations were explored during the project:

| Model | Dataset | Status |
|---|---|---|
| YOLO11n | TACO | Baseline |
| YOLO11s | TACO | Experimental |
| YOLO11m | TACO | Experimental |
| YOLO11n + SAHI | TACO | Experimental |
| YOLO11m | Garbage Detection | Selected model |

The final application uses YOLO11m fine-tuned on the
Garbage Detection dataset.

SAHI is not required by the final application.

The final model was selected based on practical detection
experiments and application requirements.

## System Architecture

```mermaid
flowchart TD
    A[Image Upload] --> B[Streamlit Dashboard]
    B --> C[Detection Pipeline]
    C --> D[YOLO11m Model]
    D --> E[Confidence Filtering and NMS]
    E --> F[Annotated Image]
    E --> G[Detection Statistics]
    F --> B
    G --> H[SQLite Database]
    H --> I[Analytics Engine]
    I --> B
    G --> J[JSON Report]
```

## Inference Configuration

| Parameter | Default value |
|---|---|
| Architecture | YOLO11m |
| Task | Object Detection |
| Number of classes | 6 |
| Input resolution | 1280 |
| Confidence threshold | 0.30 |
| Other waste minimum confidence | 0.40 |
| IoU threshold | 0.35 |
| Device | CPU |
| SAHI | Disabled |

Confidence and inference resolution can be adjusted
through the application interface.

These settings were selected through practical
experiments and may require additional validation.

## Application Features

### Overview

- Global monitoring indicators.
- Waste detection summary.
- Analysis activity overview.

### Image Detection

- Upload JPG, JPEG or PNG images.
- Automatic waste detection.
- Bounding box visualization.
- Original and annotated image comparison.
- Adjustable confidence threshold.
- Adjustable inference resolution.
- Image and JSON report export.

### Analytics

- Waste category distribution.
- Plastic-labelled detection percentage.
- Average confidence score.
- Analysis activity over time.
- Processing time statistics.

### History

- Persistent analysis records.
- Previous detection results.
- Detection statistics.
- CSV export.

### Model Information

- Model architecture.
- Dataset information.
- Supported waste categories.
- Training and inference configuration.

## Project Structure

```text
plastic-waste-detection/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   └── yolo11m_garbage.pt
├── src/
│   ├── __init__.py
│   ├── detector.py
│   ├── pipeline.py
│   ├── database.py
│   ├── analytics.py
│   ├── test_engine.py
│   ├── test_final_model.py
│   └── test_pipeline.py
├── experiments/
├── data/
│   └── samples/
└── utils/
```

Output images, reports and the SQLite database are
generated locally during application execution.

Experimental scripts are archived separately and may
require additional dependencies or path adjustments.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/HajarLaziz/plastic-waste-detection.git
cd plastic-waste-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Verify the final model

Ensure that the following file exists:

```text
models/yolo11m_garbage.pt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open the dashboard at:

http://localhost:8501

## Testing

Run the complete detection pipeline:

```bash
python -m src.test_pipeline
```

The integration test verifies:

- Model loading.
- Image inference.
- Detection statistics.
- Annotated image generation.
- JSON report generation.
- Database persistence.
- Dashboard data aggregation.

## Example Inference Results

Example results obtained during a local CPU integration
test:

| Indicator | Result |
|---|---|
| Detected objects | 7 |
| Plastic-labelled objects | 7 |
| Average detection confidence | 43.78% |
| Inference time | 765.03 ms |
| Total detection processing time | 3.80 s |

These values represent a single inference example,
not formal model evaluation metrics.

## Limitations

- Small or transparent objects may be missed.
- Background objects may cause false detections.
- Performance depends on image quality and lighting.
- Confidence scores do not represent measured accuracy.
- Plastic detection percentages represent the proportion
  of predicted objects labelled as plastic, not the
  physical pollution rate.
- The application currently supports images only.

## Future Improvements

- Expand the environmental waste dataset.
- Improve small-object detection.
- Perform additional model evaluations.
- Optimize inference speed.
- Explore segmentation-based pollution monitoring.
- Develop geographic waste monitoring capabilities.

## Authors

- Hajar Laziz
- Jihane Hamouchi

Master's Degree in Artificial Intelligence

Computer Vision Project

Academic Year 2026–2027

## Acknowledgements

- Ultralytics YOLO
- TACO Dataset
- Garbage Detection Dataset
- OpenCV
- Streamlit

Dataset and model redistribution remain subject to
their original licensing terms.
