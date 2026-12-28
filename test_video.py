import logging
import os
import shutil
import subprocess
import sys
import time
import types
import cv2
import torch

logging.getLogger("streamlit").setLevel(logging.ERROR)
sys.modules["streamlit"] = types.SimpleNamespace(
    cache_resource=lambda fn: fn,
    title=lambda *a, **k: None,
    caption=lambda *a, **k: None,
    file_uploader=lambda *a, **k: None,
    columns=lambda spec: [types.SimpleNamespace(button=lambda *a, **k: False) for _ in (spec if isinstance(spec, list) else range(spec))],
    empty=lambda: types.SimpleNamespace(image=lambda *a, **k: None, caption=lambda *a, **k: None, table=lambda *a, **k: None),
    session_state=type("State", (dict,), {"__getattr__": dict.__getitem__, "__setattr__": dict.__setitem__})(),
    success=lambda *a, **k: None,
)
import app

VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\SAI CHARAN\.gemini\antigravity\scratch\license-plate-reader-web\uploads\06560d14b4b6.mp4"
SAVE_DIR = r"C:\Users\SAI CHARAN\.gemini\antigravity\brain\3a5d0641-6010-4ae5-bde0-139ea7bb4938\scratch\debug_crops_test_video"

MUST_READ = ["DL14CE5987", "DL1CO5334", "DL6SBE6415", "DL7CR3761", "DL11SD3385", "DL13CA2927", "UP14DM7400", "DL1LT1087", "HR26CC2083", "DL3CC?5712"]
EARLIER_READ = []
TARGET_WORN = ["DL5SAR5109", "DL5SAS6524"]
FORBIDDEN = ["DL1CQ5334", "UP14DK7400", "HR2GCC2083", "DL3CCN5712", "DL3CCM5712"]

cpu_name = subprocess.check_output(["powershell", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
print(f"torch: {torch.__version__} | torch.cuda.is_available(): {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
print(f"CPU: {cpu_name}")

shutil.rmtree(SAVE_DIR, ignore_errors=True)
os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
app.vehicle_model.predictor = None
state = types.SimpleNamespace(clusters=[], rows=[], easy_n={}, checks={}, seen={}, best_crops={}, best_w={}, conflicts={}, frame_idx=0, proc_idx=0)
proc = 0
timings = {"decode": 0.0, "resize": 0.0, "track": 0.0, "plate_det": 0.0, "ocr": 0.0, "st_image": 0.0}

orig_resize, orig_track, orig_plate, orig_fast, orig_easy = cv2.resize, app.vehicle_model.track, app.plate_model, app.fast_ocr.run, app.easy_ocr.readtext

def timed_resize(src, dsize, *a, **k):
    t = time.perf_counter()
    out = orig_resize(src, dsize, *a, **k)
    if src.shape[1] >= 3000:
        timings["resize"] += time.perf_counter() - t
    return out

def timed_call(key, fn):
    def wrapper(*a, **k):
        t = time.perf_counter()
        out = fn(*a, **k)
        timings[key] += time.perf_counter() - t
        return out
    return wrapper

cv2.resize = timed_resize
app.vehicle_model.track = timed_call("track", orig_track)
app.plate_model = timed_call("plate_det", orig_plate)
app.fast_ocr.run = timed_call("ocr", orig_fast)
app.easy_ocr.readtext = timed_call("ocr", orig_easy)

t0 = time.perf_counter()
while True:
    td = time.perf_counter()
    ok = cap.grab()
    if not ok:
        timings["decode"] += time.perf_counter() - td
        break
    state.frame_idx += 1
    if (state.frame_idx - 1) % app.FRAME_SKIP != 0:
        timings["decode"] += time.perf_counter() - td
        continue
    ok, frame = cap.retrieve()
    timings["decode"] += time.perf_counter() - td
    if not ok:
        break
    proc += 1
    state.proc_idx = proc
    small = app.process_frame(frame, state)
    if proc % app.DISPLAY_EVERY == 1:
        ti = time.perf_counter()
        dh = int(small.shape[0] * app.DISPLAY_WIDTH / small.shape[1])
        cv2.imencode(".jpg", orig_resize(small, (app.DISPLAY_WIDTH, dh)), [cv2.IMWRITE_JPEG_QUALITY, 70])
        timings["st_image"] += time.perf_counter() - ti

cap.release()
elapsed = time.perf_counter() - t0
video_fps = state.frame_idx / elapsed
print(f"\nTotal time: {elapsed:.2f}s | Frames: {state.frame_idx} (processed {proc}) | Video FPS: {video_fps:.2f} | Proc FPS: {proc / elapsed:.2f}")
print("Stage timings (avg ms per video frame | avg ms per processed frame):")
for name, secs in timings.items():
    print(f"  {name:10s}: {secs * 1000 / state.frame_idx:6.2f} ms/frame | {secs * 1000 / proc:6.2f} ms/proc-frame ({secs:.2f}s total)")
print(f"Distinct vehicles tracked: {len(state.seen)} | Max ID: {max(state.seen) if state.seen else 0}")

rows, vid_plate = app.get_plate_rows(state.clusters, state.frame_idx)
print(f"\nPlate Table ({len(rows)} rows):")
q_plates, oq_details = [], []
for r in rows:
    plate = r["Plate"]
    matching_vids = [v for v, p in vid_plate.items() if p == plate]
    votes = []
    for c in state.clusters:
        if any(v in c["vids"] for v in matching_vids) and app.vote_plate(c["readings"]) == plate:
            votes.extend((t, round(sum(p) / len(p), 2), round(sh, 1)) for _, t, p, sh in c["readings"])
            if plate.startswith("DL1C") and plate.endswith("5334"):
                ow = sum(p[4] * sh for _, t, p, sh in c["readings"] if len(t) == 9 and t[4] == "O")
                qw = sum(p[4] * sh for _, t, p, sh in c["readings"] if len(t) == 9 and t[4] == "Q")
                tot = max(1e-6, ow + qw)
                oq_details.append((ow, qw, ow / tot * 100, qw / tot * 100))
    if "?" in plate:
        q_plates.append(plate)
    best_crop, best_sc = None, -1.0
    for v in matching_vids:
        if state.best_crops.get(v) and state.best_crops[v][0][0] > best_sc:
            best_sc, best_crop = state.best_crops[v][0][0], state.best_crops[v][0][2]
    if best_crop is not None:
        big6 = orig_resize(best_crop, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
        safe = plate.replace("?", "_unsure_")
        cv2.imwrite(os.path.join(SAVE_DIR, f"no{r['No.']}_{safe}_6x.png"), big6)
    print(f"  {r['No.']:2d} | {plate:12s} | votes={votes}")
if oq_details:
    ow, qw, op, qp = oq_details[0]
    print(f"\nRed Duster O/Q weighted votes (sharpness x conf): O={ow:.1f} ({op:.1f}%) | Q={qw:.1f} ({qp:.1f}%)")

found = [r["Plate"] for r in rows]
found_set = set(found)
missing_must = [p for p in MUST_READ if p not in found_set]
forbidden_hits = [p for p in FORBIDDEN if p in found_set]
near_dupes = [(found[i], found[j]) for i in range(len(found)) for j in range(i + 1, len(found)) if len(found[i]) == len(found[j]) and sum(a != b for a, b in zip(found[i], found[j])) <= 1]
worn_hits = [p for p in TARGET_WORN if p in found_set]
cols_ok = all(list(r.keys()) == ["No.", "Plate"] for r in rows)
no_ok = [r["No."] for r in rows] == list(range(1, len(rows) + 1))
vid_to_plates = {}
for c in state.clusters:
    vp = app.vote_plate(c["readings"])
    if vp:
        for v in c["vids"]:
            if v in vid_plate and vid_plate[v][:4] == vp[:4] and len(vid_plate[v]) > len(vp):
                continue
            vid_to_plates.setdefault(v, set()).add(vp)
multi_plate_vids = {v: sorted(ps) for v, ps in vid_to_plates.items() if len(ps) > 1}
fps_ok = video_fps >= 9.0
passed = not missing_must and not forbidden_hits and not near_dupes and cols_ok and no_ok and not multi_plate_vids and fps_ok

print(f"\nChecks:")
print(f"  MUST_READ ({len(MUST_READ) - len(missing_must)}/{len(MUST_READ)}): missing={missing_must}")
print(f"  FORBIDDEN (0/{len(FORBIDDEN)} expected): found={forbidden_hits}")
print(f"  NEAR_DUPES (<=1 diff): {near_dupes}")
print(f"  COLUMNS_OK: {cols_ok} | NO_SEQ_OK: {no_ok} | QUESTION_MARK_PLATES: {q_plates}")
print(f"  MULTI_PLATE_VIDS: {multi_plate_vids} | FPS_OK (>=9): {fps_ok} ({video_fps:.2f})")
print(f"  TARGET_WORN ({len(worn_hits)}/{len(TARGET_WORN)}): found={worn_hits}, missing={[p for p in TARGET_WORN if p not in found_set]}")
print(f"REGRESSION: {'PASS' if passed else 'FAIL'}")
print(f"Saved 6x crops in: {SAVE_DIR}")
