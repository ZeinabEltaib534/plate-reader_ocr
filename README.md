# 🚘 Number Plate Reader

A Streamlit web app that detects number plates in photos and videos and reads their text.

## Features

- Upload an image (JPG, PNG) or a video (MP4, AVI, MOV)
- Detects plates and reads the text with OCR
- Adjustable minimum OCR score to trade reliability for coverage
- Video mode: live preview, live plate counter, frame skipping for speed, optional detection zone
- Download the annotated image, or all plates as a CSV file

## Project structure

```
.
├── app_1.py                   # Streamlit user interface
├── plate_reader.py          # Detection and OCR (PlateReader class)
├── requirements.txt
├── config.toml                 # Starts the app with the light theme (Windows)
└── 
    └── config.toml          # Theme settings
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/plate-reader.git
cd plate-reader

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

## Run

```bash
streamlit run app_1.py
```

On Windows you can also double-click `run.bat`. It starts the app with the light theme even if your system is in dark mode.

Then open http://localhost:8501.

## How to use

1. Upload an image or a video.
2. Set the options in the sidebar.
3. Press **Start detection**.
4. Review the plates and download the results.

## Settings

| Setting | What it does |
| --- | --- |
| Minimum OCR score | Higher gives fewer but more reliable readings. |
| Process 1 of every N frames | Videos only. Higher is faster but may miss fast cars. |
| Only detect inside the zone | Videos only. The zone is set for the camera view of `nr.mp4`. |

## Output

- **Image:** annotated result image (PNG) and the list of plates.
- **Video:** table of Car ID and Plate, exported as `plates.csv`.

## Tech stack

Python, Streamlit, OpenCV, NumPy, pandas, PaddleOCR.

## License

Add a license of your choice (for example MIT).