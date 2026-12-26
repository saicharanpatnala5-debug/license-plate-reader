import os
import re
import tempfile
import urllib.request
import warnings
import cv2
import easyocr
import streamlit as st
from ultralytics import YOLO

warnings.filterwarnings("ignore", message=".*pin_memory.*")  # hide PyTorch CPU notice

# ---------- Settings (easy to change) ----------
VEHICLE_MODEL = "yolo11s.pt"                  # finds vehicles (downloads by itself)
PLATE_MODEL = "license_plate_detector.pt"     # finds number plates (downloads by itself)
PLATE_URL = "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1s.pt"
VEHICLE_CLASSES = [2, 3, 5, 7]                # car, motorcycle, bus, truck
VEHICLE_CONF = 0.25                           # low on purpose: auto-rickshaws are often missed otherwise
PLATE_CONF = 0.25
OCR_CONF = 0.35                               # skip blurry low-confidence guesses
TRACK_WIDTH = 960                             # big videos are shrunk to this width so tracking is fast
CHECK_EVERY = 3                               # try to read each vehicle's plate every 3rd frame

# Indian plate layout, for example MH12AB1234 or DL1CAB1234
PATTERN = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$")
STATES = "AN AP AR AS BR CH CG DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS UK UP WB".split()
TO_DIGIT = {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8"}   # letters that look like numbers
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}  # numbers that look like letters

@st.cache_resource
def load_models():
    # Load everything once, not on every click
    if not os.path.exists(PLATE_MODEL):
        urllib.request.urlretrieve(PLATE_URL, PLATE_MODEL)
    return YOLO(VEHICLE_MODEL), YOLO(PLATE_MODEL), easyocr.Reader(["en"], quantize=False, verbose=False)

def left_x(item):
    return item[0][0][0]                      # sort plate text fragments left to right

def fix_plate(text):
    # Clean OCR text and fix common mix-ups; return "" if invalid
    text = re.sub(r"[^A-Z0-9]", "", text.upper())
    if text.startswith("IND"):                  # tiny "IND" printed on new plates
        text = text[3:]
    if len(text) < 8 or len(text) > 10:
        return ""
    mid = text[3:-5] if len(text) < 10 else text[3] + TO_LETTER.get(text[4], text[4])
    start = "".join(TO_LETTER.get(c, c) for c in text[:2]) + TO_DIGIT.get(text[2], text[2])
    end = TO_LETTER.get(text[-5], text[-5]) + "".join(TO_DIGIT.get(c, c) for c in text[-4:])
    text = start + mid + end
    return text if PATTERN.match(text) and text[:2] in STATES else ""

def ocr_plate(grey_img):
    # Run EasyOCR left-to-right and check average confidence
    results = reader.readtext(grey_img, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1)
    if not results or sum(item[2] for item in results) / len(results) < OCR_CONF:
        return ""
    results.sort(key=left_x)
    return fix_plate("".join(item[1] for item in results))

def read_plate(plate_crop):
    # Enlarge small plates, make grey, and boost contrast if needed
    scale = 2 if plate_crop.shape[1] >= 120 else 3
    grey = cv2.cvtColor(cv2.resize(plate_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    return ocr_plate(grey) or ocr_plate(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grey))

def find_plate(vehicle_crop):
    # Look for a plate inside one vehicle picture (with small padding) and read it
    h, w = vehicle_crop.shape[:2]
    if h < 40 or w < 60:
        return ""
    for box in plate_model(vehicle_crop, conf=PLATE_CONF, verbose=False)[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        if x2 - x1 < 55 or y2 - y1 < 18:        # skip tiny unreadable plates
            continue
        px, py = max(4, (x2 - x1) // 16), max(3, (y2 - y1) // 16)
        text = read_plate(vehicle_crop[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)])
        if text:
            return text
    return ""

vehicle_model, plate_model, reader = load_models()
st.title("License Plate Reader")
video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if st.button("Start") and video:
    # Save upload to a temporary file so OpenCV can read frames
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp.write(video.read())
    temp.close()
    cap = cv2.VideoCapture(temp.name)
    vehicle_model.predictor = None              # forget vehicles from any previous video
    plates, widths, seen = {}, {}, {}           # best plate, width when read, and frames seen
    picture, table = st.empty(), st.empty()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Shrink frame to track vehicles fast, then read plates from the full-size frame
        scale = TRACK_WIDTH / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        result = vehicle_model.track(small, persist=True, classes=VEHICLE_CLASSES, conf=VEHICLE_CONF, verbose=False)[0]
        if result.boxes.id is not None:
            for box, vid in zip(result.boxes.xyxy, result.boxes.id):
                vid = int(vid)
                x1, y1, x2, y2 = box.int().tolist()
                bx1, by1, bx2, by2 = [int(v / scale) for v in (x1, y1, x2, y2)]
                seen[vid] = seen.get(vid, 0) + 1
                vw = bx2 - bx1
                # Re-check until read up close so edge overlap cannot overwrite a good plate
                if seen[vid] % CHECK_EVERY == 0 and (vid not in plates or (widths[vid] < 1200 and vw >= widths[vid] * 1.2)):
                    text = find_plate(frame[by1:by2, bx1:bx2])
                    if text:
                        plates[vid], widths[vid] = text, vw
                cv2.rectangle(small, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(small, f"{vid} {plates.get(vid, '')}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        picture.image(small, channels="BGR")
        if plates:
            table.table([{"Vehicle": v, "Plate": p} for v, p in plates.items()])
    cap.release()
    os.remove(temp.name)
    st.success("Done!")
