# Wadai Detection

A Computer Vision project exploring how pretrained YOLO models detect traditional Banjarese cakes, modern cakes, and donuts under different experimental conditions.

Developed for the Computer Vision final examination at STMIK Banjarbaru, Case Study 20.

## Documentation

- [Experimental Journal](jurnal_310124023851.pdf)
- [Youtube Link](https://youtu.be/SdlcC3nFjg0)

## Experiment Workflow

| Step | File | Purpose |
|---|---|---|
| 1 | 00_data_acquisition.ipynb | Dataset acquisition and organization |
| 2 | 01_data_preparation.ipynb | Dataset validation and metadata preparation |
| 3 | 02_eda.ipynb | Exploratory data analysis |
| 4 | deteksi.py | Official batch detection and evidence generation |
| 5 | 03_image_detection.ipynb | Image detection and model comparison |
| 6 | 04_video_detection.ipynb | Frame-by-frame video detection |
| 7 | app.py | Interactive detection interface |

## Data Availability

The original dataset and generated detection outputs
are excluded from this repository.

The acquisition archive is included in the academic
submission package.

The Streamlit application can also be used independently
by uploading an image or video.

## Dataset

The dataset was collected independently using a smartphone camera. It consists of 54 primary test images and five primary test videos.

| Session | Experimental condition | Images |
|---|---|---:|
| A | Negative samples | 4 |
| B | Packaged food | 18 |
| C | Food on a plate | 18 |
| D | Multiple objects | 8 |
| E | Occlusion | 6 |
| Total | | 54 |

## Features

- Image and video object detection
- YOLO11n and YOLO11s comparison
- Batch image processing
- Adjustable confidence threshold
- Class filtering
- Detection statistics and visualization
- CSV export
- Interactive Streamlit interface

## Project Structure

```text
CV_detection/
├── .streamlit/
│   └── config.toml
├── data/
├── notebook/
│   ├── 00_data_acquisition.ipynb
│   ├── 01_data_preparation.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_image_detection.ipynb
│   └── 04_video_detection.ipynb
├── outputs/
├── tests/
├── app.py
├── deteksi.py
├── requirements.txt
└── README.md
```

## Installation

The project was developed using Python 3.13.7 on Windows with CPU inference.

```powershell
git clone https://github.com/RilSteel/CV_detection.git
cd CV_detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For access to the experiment dataset, use `data_acquisition.zip` from the submission package and place it in `data/incoming/`.

Run notebooks 00 and 01 to prepare the dataset before executing the main detection program. The pretrained model weights are downloaded automatically when first required.

## Usage

### Batch Detection

```powershell
python deteksi.py
```

### Single Image Detection

```powershell
python deteksi.py --foto C16
```

### Model and Confidence Configuration

```powershell
python deteksi.py --model yolo11s.pt --conf 0.35
```

### Streamlit Application

```powershell
python -m streamlit run app.py
```

### Dataset Validation

Run after data preparation.

```powershell
python -m pytest -q
```

## Image Detection Results

Both pretrained models were evaluated using 54 test images with a confidence threshold of 0.25 and an inference image size of 640.

| Metric | YOLO11n | YOLO11s |
|---|---:|---:|
| Total detections | 96 | 92 |
| Target detections | 41 | 42 |
| Mean target confidence | 0.6865 | 0.6788 |
| Average inference time | 71.49 ms | 129.76 ms |

YOLO11n was selected as the primary model because of its lower inference time.

## Video Detection Results

Five videos containing 3,185 frames were processed using YOLO11n. A total of 2,759 frames (86.62%) contained at least one target-class detection.

## Findings

- Wadai Cincin consistently produced donut predictions in sessions B and C.
- Amparan Tatak produced cake predictions when presented on a plate.
- Bingka Mini did not produce cake or donut predictions in sessions B and C.
- Target-class detections were present in 33.33% of packaged food images and 55.56% of plated food images.

## Limitations

The pretrained models use COCO classes and do not contain dedicated classes for traditional Banjarese cakes. Detection counts and confidence scores are descriptive results. They do not constitute accuracy or mAP measurements because ground-truth bounding box annotations were not provided.

## Author

Nazril Anbiya Rasyada

STMIK Banjarbaru — Informatics

Computer Vision Final Examination, 2026
