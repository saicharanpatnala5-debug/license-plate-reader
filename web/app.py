import os
import re
import threading
import time
import urllib.request
import cv2
import easyocr
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# Model paths, hardware acceleration, and thresholds
VEHICLE_MODEL_PATH = "yolo11n.pt"
PLATE_MODEL_PATH = "license_plate_detector.pt"
PLATE_MODEL_URL = "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1s.pt"
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
VEHICLE_NAMES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
VEHICLE_IMGSZ = 1280
PLATE_IMGSZ = 640
VEHICLE_CONF = 0.45
PLATE_CONF = 0.30
OCR_CONF = 0.45
OCR_INTERVAL = 2

# Use GPU automatically if CUDA is available, otherwise fall back to CPU
USE_GPU = torch.cuda.is_available()
DEVICE = "cuda" if USE_GPU else "cpu"

# Download license plate weights if missing, then load YOLO and EasyOCR once
if not os.path.exists(PLATE_MODEL_PATH):
    urllib.request.urlretrieve(PLATE_MODEL_URL, PLATE_MODEL_PATH)
vehicle_model = YOLO(VEHICLE_MODEL_PATH)
plate_model = YOLO(PLATE_MODEL_PATH)
ocr_reader = easyocr.Reader(["en"], gpu=USE_GPU)

os.makedirs("uploads", exist_ok=True)
os.makedirs("frames", exist_ok=True)
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
jobs = {}
active_thread = None


def read_plate(plate_crop):
    # Enlarge small plate crops and normalize contrast before EasyOCR
    scale = 2
    if plate_crop.shape[1] < 140:
        scale = 3
    enlarged = cv2.resize(plate_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.normalize(cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY), None, 0, 255, cv2.NORM_MINMAX)

    items = []
    max_height = 0
    for bbox, raw, conf in ocr_reader.readtext(gray, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
        cleaned = re.sub(r"[^A-Z0-9]", "", raw.upper())
        box_height = bbox[2][1] - bbox[0][1]
        if float(conf) >= OCR_CONF and cleaned:
            items.append((box_height, cleaned, float(conf)))
            if box_height > max_height:
                max_height = box_height

    # Keep only primary plate characters and ignore tiny frame/logo text
    text = ""
    scores = []
    for box_height, cleaned, conf in items:
        if box_height >= max_height * 0.65:
            text += cleaned
            scores.append(conf)
    if len(text) < 4 or len(text) > 12 or len(scores) == 0:
        return "", 0.0
    return text, sum(scores) / len(scores)


def process_video(job_id):
    # Open uploaded video at full resolution and prepare frame folder
    job = jobs[job_id]
    frame_dir = os.path.join("frames", job_id)
    os.makedirs(frame_dir, exist_ok=True)
    cap = cv2.VideoCapture(job["video_path"])
    job["total_frames"] = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps and 1 <= fps <= 60:
        job["fps"] = round(fps, 2)
    vehicle_model.predictor = None
    tracked = {}
    frame_num = 0
    active_time = 0.0

    while not job["stop"]:
        if job["paused"]:
            time.sleep(0.02)
            continue
        t_start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        frame_num += 1

        # Match inference resolution to video width so distant cars stay sharp
        veh_imgsz = 640
        if frame.shape[1] >= 1280:
            veh_imgsz = VEHICLE_IMGSZ

        # Track vehicles with fast ByteTrack (and GPU half precision if supported)
        tracks = vehicle_model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=VEHICLE_CLASSES,
            conf=VEHICLE_CONF, imgsz=veh_imgsz, device=DEVICE, half=USE_GPU, verbose=False
        )[0]

        if tracks.boxes is not None and tracks.boxes.id is not None:
            for box, track_id, cls_id in zip(tracks.boxes.xyxy, tracks.boxes.id, tracks.boxes.cls):
                vx1, vy1, vx2, vy2 = map(int, box)
                tid = int(track_id)
                vtype = VEHICLE_NAMES.get(int(cls_id), "Vehicle")
                if tid not in tracked:
                    tracked[tid] = {"track_id": tid, "vehicle": vtype, "plate": "", "confidence": 0.0, "first_frame": frame_num, "last_frame": frame_num}
                tracked[tid]["last_frame"] = frame_num

                # Run plate YOLO + EasyOCR periodically per vehicle (fast without missing cars)
                interval = OCR_INTERVAL
                if tracked[tid]["confidence"] >= 90.0:
                    interval = 15
                should_check = (frame_num - tracked[tid]["first_frame"]) % interval == 0

                vcrop = frame[vy1:vy2, vx1:vx2]
                if should_check and vcrop.shape[1] >= 80 and vcrop.shape[0] >= 50:
                    enlarged_v = vcrop
                    v_scale = 1.0
                    if vcrop.shape[1] < 640:
                        v_scale = min(3.0, 640 / vcrop.shape[1])
                        enlarged_v = cv2.resize(vcrop, None, fx=v_scale, fy=v_scale, interpolation=cv2.INTER_CUBIC)
                    for pbox in plate_model(enlarged_v, conf=PLATE_CONF, imgsz=PLATE_IMGSZ, device=DEVICE, half=USE_GPU, verbose=False)[0].boxes:
                        ex1, ey1, ex2, ey2 = map(float, pbox.xyxy[0])
                        px1, py1, px2, py2 = int(ex1 / v_scale), int(ey1 / v_scale), int(ex2 / v_scale), int(ey2 / v_scale)
                        if (px2 - px1) >= 24 and (py2 - py1) >= 10:
                            text, score = read_plate(vcrop[py1:py2, px1:px2])
                            pct = round(score * 100, 1)
                            if text and pct > tracked[tid]["confidence"]:
                                tracked[tid]["plate"] = text
                                tracked[tid]["confidence"] = pct
                            cv2.rectangle(frame, (vx1 + px1, vy1 + py1), (vx1 + px2, vy1 + py2), (245, 158, 11), 2)

                # Draw vehicle box, track ID, and recognized plate (leave blank if unclear)
                label = f"ID {tid} ({vtype})"
                if tracked[tid]["plate"]:
                    label = f"ID {tid} | {tracked[tid]['plate']}"
                cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (34, 197, 94), 2)
                cv2.putText(frame, label, (vx1, max(25, vy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(frame, label, (vx1, max(25, vy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (34, 197, 94), 2)

        # Avoid resizing unless over 1280px wide, encode once, and measure true FPS
        h, w = frame.shape[:2]
        preview = frame
        if w > 1280:
            preview = cv2.resize(frame, (1280, int(h * (1280 / w))))
        ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            jpeg_bytes = buf.tobytes()
            job["latest_jpeg"] = jpeg_bytes
            with open(os.path.join(frame_dir, f"{frame_num}.jpg"), "wb") as f:
                f.write(jpeg_bytes)

        active_time += time.perf_counter() - t_start
        job["actual_fps"] = round(frame_num / active_time, 1)
        job["processed_frames"] = frame_num
        job["detections"] = list(tracked.values())

    cap.release()
    if os.path.exists(job["video_path"]):
        os.remove(job["video_path"])
    job["paused"] = False
    if frame_num == 0 and not job["stop"]:
        job["status"] = "error"
        job["error"] = "Could not open or read frames from this video."
    elif job["stop"]:
        job["status"] = "stopped"
    else:
        job["status"] = "done"
    job["done"] = True


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/api/process")
async def start_job(video: UploadFile = File(...)):
    global active_thread
    for old in jobs.values():
        old["paused"] = False
        old["stop"] = True
    if active_thread is not None and active_thread.is_alive():
        active_thread.join(timeout=4)

    job_id = str(len(jobs) + 1)
    filename = os.path.basename(video.filename or "video.mp4")
    path = os.path.join("uploads", f"{job_id}_{filename}")
    with open(path, "wb") as f:
        f.write(await video.read())
    jobs[job_id] = {"video_path": path, "status": "processing", "error": "", "done": False, "paused": False, "stop": False, "fps": 30.0, "actual_fps": 0.0, "processed_frames": 0, "total_frames": 0, "latest_jpeg": None, "detections": []}
    active_thread = threading.Thread(target=process_video, args=(job_id,), daemon=True)
    active_thread.start()
    return {"job_id": job_id, "filename": filename}


@app.post("/api/control/{job_id}/{action}")
def control_job(job_id: str, action: str):
    job = jobs[job_id]
    if action == "pause" and not job["done"]:
        job["paused"] = True
        job["status"] = "paused"
    elif action == "resume" and not job["done"]:
        job["paused"] = False
        job["status"] = "processing"
    elif action == "stop":
        job["paused"] = False
        job["stop"] = True
    return {"paused": job["paused"]}


@app.get("/api/status/{job_id}")
def job_status(job_id: str):
    job = jobs[job_id]
    pct = 0
    if job["total_frames"] > 0:
        pct = min(100, round((job["processed_frames"] / job["total_frames"]) * 100))
    return {"status": job["status"], "error": job["error"], "done": job["done"], "paused": job["paused"], "fps": job["fps"], "actual_fps": job["actual_fps"], "device": DEVICE.upper(), "processed_frames": job["processed_frames"], "total_frames": job["total_frames"], "progress_percent": pct, "detections": job["detections"]}


@app.get("/api/frame/{job_id}")
def get_frame(job_id: str, index: int = 0):
    if index > 0:
        return FileResponse(os.path.join("frames", job_id, f"{index}.jpg"), media_type="image/jpeg")
    if jobs[job_id]["latest_jpeg"] is None:
        return Response(status_code=404)
    return Response(content=jobs[job_id]["latest_jpeg"], media_type="image/jpeg")


@app.get("/api/stream/{job_id}")
def stream_frames(job_id: str):
    def generate():
        last_frame = 0
        job = jobs[job_id]
        while True:
            if job["processed_frames"] != last_frame and job["latest_jpeg"] is not None:
                last_frame = job["processed_frames"]
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + job["latest_jpeg"] + b"\r\n"
            if job["done"] and job["processed_frames"] == last_frame:
                break
            time.sleep(0.005)
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
