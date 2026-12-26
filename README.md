# License Plate Reader (Web + Desktop)

Vehicle tracking and license plate recognition built with Ultralytics YOLO, OpenCV, and EasyOCR. Includes both a **FastAPI web application** (`web/`) and a **Tkinter desktop application** (`desktop/`).

## Folder Structure

```text
license-plate-reader-alpr/
├── web/
│   ├── app.py
│   ├── requirements.txt
│   └── static/
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── desktop/
│   ├── main.py
│   └── requirements.txt
├── .gitignore
└── README.md
```

## 1. Web Application (`web/`)

Features video upload (drag-and-drop or file picker), live annotated MJPEG streaming, Play/Pause and timeline frame scrubbing, high-resolution distant plate detection (`imgsz=1280` on HD/4K, enlarged vehicle/plate crops), GPU/CPU auto-detection, and live FPS readout.

```bash
cd web
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8000** in your browser. (`app.py` downloads `yolo11n.pt` via Ultralytics and `license_plate_detector.pt` from [`morsetechlab/yolov11-license-plate-detection`](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) automatically if missing.)

## 2. Desktop Tkinter Application (`desktop/`)

Minimal desktop UI with **Upload Video**, **Start Processing**, periodic OCR checks, and 5-frame reading confirmation (`plate_history`).

```bash
cd desktop
pip install -r requirements.txt
python main.py
```

Place `yolov8n.pt` ([Ultralytics release](https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt)) and `license_plate_detector.pt` inside `desktop/` before running.
