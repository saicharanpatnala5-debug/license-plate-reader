
import re
import cv2
import easyocr
import tkinter as tk
import threading
import queue
import time
from tkinter import filedialog
from ultralytics import YOLO

# ---------------- SETTINGS ----------------

VEHICLE_MODEL = "yolov8n.pt"
PLATE_MODEL = "license_plate_detector.pt"

VEHICLE_CLASSES = [2, 3, 5, 7]

VEHICLE_CONF = 0.4
PLATE_CONF = 0.4
OCR_CONF = 0.4

PLATE_EVERY = 3
OCR_EVERY = 9
GOOD_CONF = 0.90

CROP_SCALE = 2
PLATE_SIZE = 960

MIN_WIDTH = 20
MIN_HEIGHT = 8

# ---------------- APP SETTINGS ----------------

video_path = ""
finished = True
error_message = ""

frame_queue = queue.Queue(maxsize=1)


# ---------------- READ NUMBER PLATE ----------------

def read_plate(crop, reader):

    # Add a little space around the plate
    crop = cv2.copyMakeBorder(
        crop, 6, 6, 10, 10, cv2.BORDER_REPLICATE
    )

    # Convert the plate to grayscale
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    )
    gray = clahe.apply(gray)

    # Enlarge the plate three times
    gray = cv2.resize(
        gray, None, fx=3, fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    # Read only letters and numbers
    results = reader.readtext(
        gray,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        contrast_ths=0.05,
        adjust_contrast=0.7
    )

    # Arrange detected text from left to right
    results.sort(key=lambda item: min(point[0] for point in item[0]))

    text = ""
    scores = []

    # Keep only characters with reasonable confidence
    for item in results:

        raw = item[1]
        confidence = item[2]

        cleaned = re.sub(r"[^A-Z0-9]", "", raw.upper())

        if confidence >= 0.4 and cleaned:
            text += cleaned
            scores.append(float(confidence))

    # Reject readings that are too short
    if len(text) >= 7 and scores:
        return text, sum(scores) / len(scores)

    return "", 0.0


# ---------------- SEND FRAME TO UI ----------------

def add_frame(frame):

    try:
        frame_queue.put_nowait(frame)

    except queue.Full:

        # Remove an old display frame so the UI shows recent footage
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass

        frame_queue.put_nowait(frame)


# ---------------- PROCESS VIDEO ----------------

def process_video(path):

    global finished, error_message

    cap = None

    try:
        # Load the models and OCR reader for this video
        vehicle_model = YOLO(VEHICLE_MODEL)
        plate_model = YOLO(PLATE_MODEL)
        reader = easyocr.Reader(["en"])

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise ValueError("Could not open the selected video.")

        best_plates = {}
        plate_history = {}
        last_ocr_frame = {}

        frame_count = 0
        start_time = time.time()

        while True:

            # Read the next video frame
            ok, frame = cap.read()

            if not ok:
                break

            frame_count += 1

            # Detect and track vehicles
            result = vehicle_model.track(
                frame,
                persist=True,
                classes=VEHICLE_CLASSES,
                conf=VEHICLE_CONF,
                imgsz=640,
                verbose=False
            )[0]

            if result.boxes is not None and result.boxes.id is not None:

                boxes = result.boxes.xyxy.cpu().tolist()
                ids = result.boxes.id.int().cpu().tolist()

            else:
                boxes = []
                ids = []

            # Check each tracked vehicle
            for box, track_id in zip(boxes, ids):

                vx1, vy1, vx2, vy2 = map(int, box)
                height, width = frame.shape[:2]

                # Keep vehicle coordinates inside the video
                vx1 = max(0, vx1)
                vy1 = max(0, vy1)
                vx2 = min(width, vx2)
                vy2 = min(height, vy2)

                if vx2 <= vx1 or vy2 <= vy1:
                    continue

                vehicle_crop = frame[vy1:vy2, vx1:vx2]

                old_text, old_score = best_plates.get(
                    track_id, ("", 0.0)
                )

                # Detect plates periodically if a good reading is not available
                if frame_count % PLATE_EVERY == 0 and old_score < GOOD_CONF:

                    # Enlarge the vehicle crop for small plate detection
                    large_crop = cv2.resize(
                        vehicle_crop,
                        None,
                        fx=CROP_SCALE,
                        fy=CROP_SCALE
                    )

                    # Detect plates inside the enlarged vehicle
                    plate_result = plate_model.predict(
                        large_crop,
                        conf=PLATE_CONF,
                        imgsz=PLATE_SIZE,
                        verbose=False
                    )[0]

                    if plate_result.boxes is not None:

                        for plate_box in plate_result.boxes.xyxy.cpu().tolist():

                            # Convert plate coordinates to original frame coordinates
                            px1 = vx1 + int(plate_box[0] / CROP_SCALE)
                            py1 = vy1 + int(plate_box[1] / CROP_SCALE)
                            px2 = vx1 + int(plate_box[2] / CROP_SCALE)
                            py2 = vy1 + int(plate_box[3] / CROP_SCALE)

                            px1 = max(vx1, px1)
                            py1 = max(vy1, py1)
                            px2 = min(vx2, px2)
                            py2 = min(vy2, py2)

                            # Ignore plates that are too small
                            if px2 - px1 < MIN_WIDTH:
                                continue

                            if py2 - py1 < MIN_HEIGHT:
                                continue

                            plate_crop = frame[py1:py2, px1:px2]

                            # Read OCR periodically instead of every frame
                            last_try = last_ocr_frame.get(
                                track_id, -OCR_EVERY
                            )

                            if frame_count - last_try >= OCR_EVERY:

                                last_ocr_frame[track_id] = frame_count

                                text, score = read_plate(
                                    plate_crop, reader
                                )

                                # Remember recent readings for this vehicle
                                if text:

                                    if track_id not in plate_history:
                                        plate_history[track_id] = []

                                    plate_history[track_id].append(text)

                                    if len(plate_history[track_id]) > 5:
                                        plate_history[track_id].pop(0)

                                    # Accept a reading only when it appears at least twice
                                    if plate_history[track_id].count(text) >= 2:
                                        best_plates[track_id] = (text, score)
                                        old_text, old_score = text, score

                            # Draw the detected plate
                            cv2.rectangle(
                                frame,
                                (px1, py1),
                                (px2, py2),
                                (255, 200, 0),
                                2
                            )

                # Draw vehicle box and its remembered plate
                label = "ID " + str(track_id)

                if track_id in best_plates:
                    label += " - " + best_plates[track_id][0]

                cv2.rectangle(
                    frame,
                    (vx1, vy1),
                    (vx2, vy2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (vx1, max(25, vy1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # Calculate and display actual average processing FPS
            elapsed = max(0.001, time.time() - start_time)
            fps = frame_count / elapsed

            cv2.putText(
                frame,
                f"Processing FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # Send the processed frame to the UI
            add_frame(frame)

    except Exception as error:
        error_message = str(error)

    finally:
        if cap is not None:
            cap.release()

        finished = True


# ---------------- UPLOAD VIDEO ----------------

def upload_video():

    global video_path

    selected = filedialog.askopenfilename(
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
    )

    if selected:
        video_path = selected
        status_label.config(text="Video selected successfully.")


# ---------------- START PROCESSING ----------------

def start_processing():

    global finished, error_message

    if not video_path:
        status_label.config(text="Please upload a video first.")
        return

    # Clear old frames
    while not frame_queue.empty():
        frame_queue.get_nowait()

    finished = False
    error_message = ""

    upload_button.config(state="disabled")
    start_button.config(state="disabled")

    status_label.config(text="Processing video...")

    # Run detection separately so the UI does not freeze
    thread = threading.Thread(
        target=process_video,
        args=(video_path,),
        daemon=True
    )

    thread.start()

    show_frame()


# ---------------- DISPLAY VIDEO ----------------

def show_frame():

    try:
        frame = frame_queue.get_nowait()

        height, width = frame.shape[:2]

        # Fit the video inside the UI
        scale = min(800 / width, 500 / height, 1.0)

        if scale < 1:
            frame = cv2.resize(
                frame,
                (int(width * scale), int(height * scale))
            )

        # Convert the frame for Tkinter
        ok, data = cv2.imencode(".png", frame)

        if ok:
            photo = tk.PhotoImage(data=data.tobytes())
            video_label.config(image=photo)
            video_label.image = photo

    except queue.Empty:
        pass

    # Check whether video processing has finished
    if finished and frame_queue.empty():

        upload_button.config(state="normal")
        start_button.config(state="normal")

        if error_message:
            status_label.config(text="Error: " + error_message)
        else:
            status_label.config(text="Video processing completed.")

        return

    # Refresh the display approximately every 15 milliseconds
    window.after(15, show_frame)


# ---------------- BASIC UI ----------------

window = tk.Tk()
window.title("License Plate Reader")
window.geometry("850x600")

controls = tk.Frame(window)
controls.pack(pady=10)

upload_button = tk.Button(
    controls,
    text="Upload Video",
    command=upload_video
)
upload_button.pack(side="left", padx=6)

start_button = tk.Button(
    controls,
    text="Start Processing",
    command=start_processing
)
start_button.pack(side="left", padx=6)

status_label = tk.Label(window, text="No video selected")
status_label.pack()

video_label = tk.Label(window)
video_label.pack(padx=10, pady=10)

window.mainloop()
