# License Plate Reader

Simple Indian license plate reader built with Streamlit, Ultralytics YOLO (ByteTrack), OpenCV, `fast-plate-ocr`, and `EasyOCR`.

## Setup & Run

On an NVIDIA GPU machine, install the CUDA build of PyTorch **before** the other packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
streamlit run app.py
```

A plain `pip install torch` on Windows installs the CPU-only build, which is slow. CPU-only machines work too, just slower. `torch` and `torchvision` are intentionally **not** listed in `requirements.txt` so `pip install -r requirements.txt` does not replace a CUDA build with the CPU build.

Models (`yolo11s.pt`, `license_plate_detector.pt`, `cct-s-v2-global-model`, and EasyOCR English weights) download automatically on first run. No test video is included—upload your own `.mp4`, `.avi`, or `.mov` file and click **Start** (with **Pause** and **Resume** controls).
