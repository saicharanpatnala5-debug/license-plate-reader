import os, re, tempfile, time, urllib.request
import cv2, easyocr, streamlit as st, torch
from fast_plate_ocr import LicensePlateRecognizer
from ultralytics import YOLO

# ---------- Settings (easy to change) ----------
VEHICLE_MODEL, PLATE_MODEL = "yolo11s.pt", "license_plate_detector.pt"  # YOLO weights on GPU
PLATE_URL = "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1s.pt"
TRACKER_CFG, VEHICLE_CLASSES = "bytetrack.yaml", [2, 3, 5, 7]             # tracker + car/bike/bus/truck
CONF, PLATE_CONF, FRAME_SKIP, SHOW_UNSURE = 0.25, 0.15, 2, True                # confidence thresholds, skip, "?"
TRACK_WIDTH, DISPLAY_WIDTH, DISPLAY_EVERY = 960, 640, 2                   # track size and live JPEG rate
VEHICLE_IMG, PLATE_IMG, MIN_VEHICLE_W, BLUR_MIN = 640, 640, 150, 65.0     # YOLO imgsz and crop filters

PATTERN = re.compile(r"^[A-Z]{2}[\d?]{1,2}[A-Z?]{1,3}[\d?]{4}$")
STATES = set("AN AP AR AS BR CH CG DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS UK UP WB".split())
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
LOOKALIKES = ("KM", "MN", "OQD0", "8B", "5S", "1I", "6G", "2Z")
GPU = {"device": 0, "quantize": 16} if torch.cuda.is_available() else {"device": "cpu"}

@st.cache_resource
def load_models():
    if not os.path.exists(PLATE_MODEL):
        urllib.request.urlretrieve(PLATE_URL, PLATE_MODEL)
    has_gpu = torch.cuda.is_available()
    veh, plt = YOLO(VEHICLE_MODEL).to("cuda:0" if has_gpu else "cpu"), YOLO(PLATE_MODEL).to("cuda:0" if has_gpu else "cpu")
    easy = easyocr.Reader(["en"], gpu=has_gpu)
    info = f"Running on: {'cuda:0 ' + torch.cuda.get_device_name(0) if has_gpu else 'cpu'} | YOLO={veh.device}, {plt.device} | EasyOCR={next(easy.detector.parameters()).device} | fast-plate-ocr=CPU"
    print(info)
    return veh, plt, LicensePlateRecognizer("cct-s-v2-global-model"), easy

def fix_plate(chars, probs):
    # Enforce [2 state][1-2 district][1-3 series][4 digits] and keep "?" for worn low-conf chars
    pairs = [("?" if c == "_" else c.upper(), float(p)) for c, p in zip(chars, probs) if c.isalnum() or c == "_"]
    pairs = pairs[3:] if "".join(c for c, _ in pairs).startswith("IND") else pairs
    n = len(pairs)
    if not 8 <= n <= 10 or "?" in pairs[0][0] + pairs[1][0]:
        return "", []
    state = "".join(TO_LETTER.get(pairs[i][0], pairs[i][0]) for i in range(2))
    if state not in STATES or (n == 8 and state != "DL"):
        return "", []
    out, out_p, q_cnt = list(state), [pairs[0][1], pairs[1][1]], 0
    for i in range(2, n):
        c, p = pairs[i]
        if c == "?" or (n >= 9 and p < 0.40):
            ch, q_cnt = "?", q_cnt + 1
        elif 4 <= i < n - 4 or (state == "DL" and n == 8 and i == 3):
            ch = TO_LETTER.get(c, c)
        elif i == 2 or (i == 3 and state != "DL") or i >= n - 4:
            ch = TO_DIGIT.get(c, c)
        else:
            ch = c
        out.append(ch)
        out_p.append(p)
    res = "".join(out)
    known = [p for c, p in zip(out, out_p) if c != "?"]
    if q_cnt > 2 or (q_cnt > 0 and (n < 9 or not known or sum(known) / len(known) < 0.68 or out[-4:].count("?") > 1)):
        return "", []
    return (res, out_p) if PATTERN.match(res) else ("", [])

def raw_fast(crop, clahe=False):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    p = fast_ocr.run(cv2.cvtColor(cv2.copyMakeBorder(cv2.createCLAHE(2.0, (8, 8)).apply(g) if clahe else g, 6, 6, 12, 12, cv2.BORDER_REPLICATE), cv2.COLOR_GRAY2RGB), return_confidence=True)[0]
    return (list(p.plate), list(p.char_probs[:len(p.plate)])) if p.char_probs is not None else ([], [])
def read_fast(crop):
    # Split two-line scooter plates first, then fall back to single-line (plain, CLAHE)
    if crop.shape[1] / max(1, crop.shape[0]) < 2.2:
        h = crop.shape[0] // 2
        top, bot = raw_fast(crop[:h]), raw_fast(crop[h:])
        text, probs = fix_plate(top[0] + bot[0], top[1] + bot[1])
        if text:
            return text, probs
    c, p = raw_fast(crop)
    text, probs = fix_plate(c, p)
    if not text and crop.shape[1] >= 100 and sum(ch.isalnum() for ch in c) >= 6:
        text, probs = fix_plate(*raw_fast(crop, True))
    return text, probs

def same_group(a, b):
    return a == b or any(a in g and b in g for g in LOOKALIKES)
def vote_plate(readings):
    # Require 2+ agreeing reads; weight votes by sharpness x confidence; "?" if top char < 60%
    if len(readings) < 2 or max(sum(all(same_group(a, b) for a, b in zip(t0, t1)) for _, t1, _, _ in readings) for _, t0, _, _ in readings) < 2:
        return ""
    out = []
    for i in range(len(readings[0][1])):
        scores = {}
        for _, text, probs, sharp in readings:
            scores[text[i]] = scores.get(text[i], 0.0) + probs[i] * sharp
        total = max(1e-6, sum(scores.values()))
        ranked = sorted([(w, ch) for ch, w in scores.items()], reverse=True)
        mn_weak = ranked[0][1] in "MN" and sum(1 for _, t, _, sh in readings if t[i] == ranked[0][1] and sh >= 200) < 3
        unsure = SHOW_UNSURE and (mn_weak or (len(ranked) > 1 and ranked[0][0] / total < 0.60))
        out.append("?" if unsure else ranked[0][1])
    return "".join(out)

def _insert_reading(vid, text, probs, sharp, s):
    # Merge across all vehicle IDs if same length and <= 1 char different
    for c in s.clusters:
        if any(len(t) == len(text) and sum(a != b for a, b in zip(t, text)) <= 1 for _, t, _, _ in c["readings"]):
            c["readings"].append((vid, text, probs, sharp))
            if vid not in c["vids"]:
                c["vids"].append(vid)
            return c
    s.clusters.append({"vids": [vid], "readings": [(vid, text, probs, sharp)], "first_frame": None})
    return s.clusters[-1]

def add_to_cluster(vid, text, probs, sharp, s):
    # Reset this ID as a new vehicle if it already has a confirmed plate and gets 2+ readings differing by >= 3 chars
    _, vid_plate = get_plate_rows(s.clusters, s.frame_idx)
    cur = vid_plate.get(vid)
    if cur is not None:
        diff = sum(a != b for a, b in zip(cur, text)) + abs(len(cur) - len(text))
        if diff >= 3:
            buf = s.conflicts.setdefault(vid, [])
            buf.append((text, probs, sharp))
            if len(buf) < 2:
                return None
            for c in s.clusters:
                c["readings"] = [r for r in c["readings"] if r[0] != vid]
                c["vids"] = [v for v in c["vids"] if v != vid]
            s.clusters[:] = [c for c in s.clusters if c["readings"]]
            s.easy_n.pop(vid, None)
            s.best_crops.pop(vid, None)
            s.best_w.pop(vid, None)
            s.conflicts.pop(vid, None)
            last_c = None
            for bt, bp, bs in buf:
                last_c = _insert_reading(vid, bt, bp, bs, s)
            return last_c
        s.conflicts.pop(vid, None)
    return _insert_reading(vid, text, probs, sharp, s)

def get_plate_rows(clusters, frame_idx=0):
    # One table row per cluster, ordered by when each plate was first confirmed (no vehicle IDs shown)
    cand = []
    for c in clusters:
        p = vote_plate(c["readings"])
        if p:
            if c.get("first_frame") is None:
                c["first_frame"] = frame_idx
            cand.append((len(p), len(c["readings"]), list(c["vids"]), p, c["first_frame"]))
    cand.sort(reverse=True)
    merged, vid_plate = [], {}
    for _, _, vids, plate, first_f in cand:
        if any(v in vid_plate and vid_plate[v][:4] == plate[:4] and len(vid_plate[v]) > len(plate) for v in vids):
            continue
        hit = next((m for m in merged if len(m["Plate"]) == len(plate) and sum(a != b for a, b in zip(m["Plate"], plate)) <= 1), None)
        if hit:
            hit["vids"].extend(v for v in vids if v not in hit["vids"])
            hit["first_frame"] = min(hit["first_frame"], first_f)
        else:
            merged.append({"vids": vids, "Plate": plate, "first_frame": first_f})
        for v in vids:
            vid_plate.setdefault(v, plate)
    merged.sort(key=lambda m: (m["first_frame"], m["Plate"]))
    rows = [{"No.": idx, "Plate": m["Plate"]} for idx, m in enumerate(merged, 1)]
    return rows, vid_plate

def add_ocr_votes(vid, crop, pw, sharp, s):
    f_text, f_probs = read_fast(crop)
    f_mean = sum(p for c, p in zip(f_text, f_probs) if c != "?") / max(1, len(f_text) - f_text.count("?")) if f_text else 0.0
    cl = add_to_cluster(vid, f_text, f_probs, sharp, s) if f_text and f_mean >= 0.65 else None
    clean_cl = cl is not None and len(cl["readings"]) >= 3 and len({t for _, t, _, _ in cl["readings"]}) == 1
    need_easy = (not f_text and pw >= 105) or (f_text and (f_mean < 0.88 or len(f_text) == 8 or "Q" in f_text or "?" in f_text))
    if not clean_cl and s.easy_n.get(vid, 0) < 3 and need_easy:
        s.easy_n[vid] = s.easy_n.get(vid, 0) + 1
        big = cv2.resize(cv2.cvtColor(cv2.copyMakeBorder(crop, 6, 6, 10, 10, cv2.BORDER_REPLICATE), cv2.COLOR_BGR2GRAY), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        items = sorted([(min(pt[0] for pt in b), re.sub(r"[^A-Z0-9]", "", w.upper()), float(cf)) for b, w, cf in easy_ocr.readtext(big, detail=1, paragraph=False, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", contrast_ths=0.05, adjust_contrast=0.7)])
        e_text, e_probs = fix_plate([ch for _, w, _ in items for ch in w], [cf for _, w, cf in items for _ in w])
        if e_text and sum(e_probs) / len(e_probs) >= (0.72 if f_text else 0.58):
            add_to_cluster(vid, e_text, e_probs, sharp, s)

def process_frame(frame, s):
    # Resize 4K once, track without duplicate boxes, detect plates on close vehicles, and vote
    scale = TRACK_WIDTH / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    result = vehicle_model.track(small, persist=True, classes=VEHICLE_CLASSES, conf=CONF, imgsz=VEHICLE_IMG, agnostic_nms=True, iou=0.4, tracker=TRACKER_CFG, verbose=False, **GPU)[0]
    if result.boxes.id is None:
        return small
    _, vid_plate = get_plate_rows(s.clusters, s.frame_idx)
    cands, batch = [], []
    for box, vid in zip(result.boxes.xyxy, result.boxes.id):
        vid, (bx1, by1, bx2, by2) = int(vid), [int(v / scale) for v in box.int().tolist()]
        s.seen[vid] = s.seen.get(vid, 0) + 1
        vw, (chk, prev_w) = bx2 - bx1, s.checks.get(vid, (0, 0))
        if vw >= MIN_VEHICLE_W and not (chk >= 2 and vw <= prev_w * 1.06 and s.seen[vid] % 4 != 0) and not (vid in vid_plate and len(s.best_crops.get(vid, [])) >= 3):
            cands.append((vid in vid_plate, 0 if vw > prev_w * 1.06 else chk, -vw, vid, bx1, by1, bx2, by2))
    for _, _, _, vid, bx1, by1, bx2, by2 in sorted(cands)[:5]:
        oc, ow = s.checks.get(vid, (0, 0))
        s.checks[vid] = (oc + 1, max(ow, bx2 - bx1))
        pad = min(24, (bx2 - bx1) // 16)
        vcrop = frame[max(0, by1):by2, max(0, bx1 - pad):bx2 + pad]
        if vcrop.shape[0] >= 40 and vcrop.shape[1] >= 60:
            ps = min(1.0, PLATE_IMG / vcrop.shape[1])
            batch.append((vid, vcrop, ps, cv2.resize(vcrop, None, fx=ps, fy=ps) if ps < 1.0 else vcrop))
    for (vid, vcrop, ps, _), pres in zip(batch, plate_model([b[3] for b in batch], conf=PLATE_CONF, imgsz=PLATE_IMG, rect=False, verbose=False, **GPU) if batch else []):
        for pb in pres.boxes:
            x1, y1, x2, y2 = [int(v / ps) for v in pb.xyxy[0].int().tolist()]
            pw, ph = x2 - x1, y2 - y1
            if pw >= 60 and ph >= 18:
                pc = vcrop[max(0, y1 - max(3, ph // 16)):min(vcrop.shape[0], y2 + max(3, ph // 16)), max(0, x1 - max(4, pw // 16)):min(vcrop.shape[1], x2 + max(4, pw // 16))]
                lap = float(cv2.Laplacian(cv2.cvtColor(pc, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                if lap >= BLUR_MIN:
                    top, score = s.best_crops.setdefault(vid, []), pw * lap
                    if len(top) < 3 or score > top[-1][0] * 1.25 or pw > s.best_w.get(vid, 0) * 1.06:
                        top[:] = sorted(top + [(score, s.seen[vid], pc)], reverse=True)[:3]
                        s.best_w[vid] = max(s.best_w.get(vid, 0), pw)
                        add_ocr_votes(vid, pc, pw, lap, s)
                    break
    s.rows, vid_plate = get_plate_rows(s.clusters, s.frame_idx)
    fh, fw = small.shape[:2]
    for box, vid in zip(result.boxes.xyxy, result.boxes.id):
        vid, (x1, y1, x2, y2) = int(vid), box.int().tolist()
        cv2.rectangle(small, (x1, y1), (x2, y2), (0, 200, 0), 2)
        if vid in vid_plate:
            label = vid_plate[vid]
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            lx = max(2, min(x1 + 3, fw - tw - 5))
            ly = max(th + 4, min(y1 + th + 6, fh - base - 2))
            cv2.rectangle(small, (lx - 2, max(0, ly - th - 3)), (min(fw - 1, lx + tw + 4), min(fh - 1, ly + base + 2)), (0, 0, 0), -1)
            cv2.putText(small, label, (lx + 1, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    return small
def show_ui(picture, caption, table, s, last_shown=None, force=False):
    if s.last_frame is not None and (force or s.proc_idx % DISPLAY_EVERY == 1):
        dh = int(s.last_frame.shape[0] * DISPLAY_WIDTH / s.last_frame.shape[1])
        picture.image(cv2.imencode(".jpg", cv2.resize(s.last_frame, (DISPLAY_WIDTH, dh)), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes())
        caption.caption(f"FPS: {s.frame_idx / max(s.elapsed, 1e-6):.1f} | Frame {s.frame_idx} / {s.total_frames}")
    if s.rows and s.rows != last_shown:
        table.table(s.rows)
    return s.rows

vehicle_model, plate_model, fast_ocr, easy_ocr = load_models()
def run_app():
    # Putting UI code inside a function stops Streamlit magic from printing bare expressions as "None"
    st.title("License Plate Reader")
    video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    s = st.session_state
    if "tmp" not in s:
        s.update(cap=None, clusters=[], rows=[], easy_n={}, checks={}, seen={}, best_crops={}, best_w={}, conflicts={}, frame_idx=0, proc_idx=0, total_frames=0, elapsed=0.0, last_frame=None, running=False, done=False, tmp=os.path.join(tempfile.gettempdir(), f"alpr_{os.urandom(6).hex()}.mp4"))
    c1, c2, c3, _ = st.columns([1, 1, 1.35, 5.65])
    if c1.button("Start") and video:
        if s.cap is not None:
            s.cap.release()
        with open(s.tmp, "wb") as f:
            f.write(video.read())
        s.cap, vehicle_model.predictor = cv2.VideoCapture(s.tmp), None
        s.update(clusters=[], rows=[], easy_n={}, checks={}, seen={}, best_crops={}, best_w={}, conflicts={}, frame_idx=0, proc_idx=0, elapsed=0.0, last_frame=None, running=True, done=False, total_frames=int(s.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if c2.button("Pause"):
        s.running = False
    if c3.button("Resume") and s.cap is not None and s.cap.isOpened() and not s.done:
        s.running = True
    picture, caption, table = st.empty(), st.empty(), st.empty()
    last_shown, loop_t = None, time.perf_counter()
    while s.running and s.cap is not None and s.cap.isOpened():
        if not s.cap.grab():
            s.cap.release()
            s.update(cap=None, running=False, done=True)
            break
        s.frame_idx += 1
        if (s.frame_idx - 1) % FRAME_SKIP == 0:
            ok, frame = s.cap.retrieve()
            if ok:
                s.proc_idx += 1
                s.last_frame = process_frame(frame, s)
                s.elapsed += time.perf_counter() - loop_t
                loop_t = time.perf_counter()
                last_shown = show_ui(picture, caption, table, s, last_shown)
    if not s.running:
        show_ui(picture, caption, table, s, force=True)
        if s.done:
            st.success("Done!")

run_app()
