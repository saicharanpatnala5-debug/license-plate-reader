# License Plate Reader

Simple Indian license plate reader built with Streamlit, Ultralytics YOLO, OpenCV, and EasyOCR.

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

On first run, `yolo11s.pt` and `license_plate_detector.pt` are downloaded automatically if missing. Upload an `.mp4`, `.avi`, or `.mov` video and click **Start** to watch tracked vehicles and validated Indian number plates update live.
