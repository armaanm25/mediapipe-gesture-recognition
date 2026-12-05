#!/usr/bin/env python3
"""
gesture_node.py -- MediaPipe gesture pipeline with auto-scored evaluation modes.

  python gesture_node.py                                   manual mode (keys 1-5 set expected)
  python gesture_node.py --guided --reps 30 --condition baseline
  python gesture_node.py --guided --reps 10 --condition low_light
  python gesture_node.py --soak 30 --condition soak        30-min false-positive run

Keep guided.py in the same folder. Every run writes NEW timestamped files to
evaluation/raw_results/ (frames CSV, trials CSV, session JSON); nothing is overwritten.
"""
import os, sys, time, math, json, csv, argparse, threading
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from guided import GuidedTest, wilson_lower

# ============================================================
# CONFIGURATION
# ============================================================
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(BASE, "models", "gesture_recognizer.task")
CAMERA_INDEX = 1                 # may be an iPhone (Continuity Camera) on macOS
HEARTBEAT_HZ = 20
SERIAL_PORT = None               # e.g. "/dev/cu.usbmodemXXXX" or "/dev/ttyACM0"
BAUD_RATE = 115200

MAP = {"Open_Palm": "STOP", "Pointing_Up": "GO", "Thumb_Up": "LIFT", "Thumb_Down": "LOWER"}

MIRRORED_INPUT = True            # frames are flipped before recognition
MIN_SCORE_BY_CMD = {"STOP": 0.50, "GO": 0.65, "LIFT": 0.65, "LOWER": 0.65}   # START thresholds
MIN_SCORE_HOLD = 0.50            # an already-active command is kept alive at this lower score
FRAME_THRESHOLDS = {"STOP": 2, "GO": 5, "LIFT": 8, "LOWER": 8}
HOLD_MS = {"STOP": 350, "GO": 200, "LIFT": 300, "LOWER": 300}
TRACKING_LOST_MS = 500
CAMERA_HFOV_DEG = 60             # placeholder: measure/calibrate for the real camera

COLORS = {"white": (255, 255, 255), "cyan": (255, 255, 0), "green": (0, 220, 0),
          "red": (0, 0, 255), "orange": (0, 165, 255), "yellow": (0, 255, 255),
          "grey": (180, 180, 180), "black": (0, 0, 0)}
COMMAND_COLORS = {"STOP": COLORS["red"], "GO": COLORS["green"], "LIFT": COLORS["cyan"],
                  "LOWER": COLORS["orange"], "NONE": COLORS["grey"]}

# ============================================================
# SHARED STATE
# ============================================================
state = {"accepted_cmd": "NONE", "label": "none", "score": 0.0, "top_label": "none",
         "top_score": 0.0, "raw_cmd": "NONE", "last_hand_seen": None, "bearing_deg": None,
         "n_hands": 0, "tracking": False, "status": "STARTING",
         "processing_fps": 0.0, "capture_fps": 0.0,
         "phase": "MANUAL", "target": "NONE", "trial_id": 0}
lock = threading.Lock()
shutdown_event = threading.Event()
callback_times, capture_times = deque(), deque()
submit_times = {}                # ts_ms -> monotonic time at recognize_async()

manual_expected = "NONE"
frames_file = frames_writer = None
frames_lock = threading.Lock()
last_flush = 0.0
SESSION = {"name": "", "condition": ""}
guide = None                     # GuidedTest when --guided
SHOW_NEXT = False                # --show-next reveals the next gesture during REST


# ============================================================
# DEBOUNCER + COMMAND STATE
# ============================================================
class Debouncer:
    def __init__(self):
        self.candidate, self.frame_count = "NONE", 0
        self.candidate_started_at, self.already_accepted = None, False

    def update(self, raw, now):
        if raw == "NONE":
            self.candidate, self.frame_count = "NONE", 0
            self.candidate_started_at, self.already_accepted = None, False
            return None
        if raw != self.candidate:
            self.candidate, self.frame_count = raw, 1
            self.candidate_started_at, self.already_accepted = now, False
        else:
            self.frame_count += 1
        if self.frame_count >= FRAME_THRESHOLDS.get(raw, 8) and not self.already_accepted:
            self.already_accepted = True
            return raw
        return None


class CommandState:
    """Expires active commands and cancels immediately on contrary evidence."""
    def __init__(self):
        self.active, self.t, self.lock = "NONE", 0.0, threading.Lock()

    def _expire(self, now):
        if self.active != "NONE" and (now - self.t) * 1000 > HOLD_MS[self.active]:
            self.active = "NONE"

    def effective(self, now):
        with self.lock:
            self._expire(now)
            return self.active

    def update(self, raw, accepted, now):
        with self.lock:
            self._expire(now)
            if raw != "NONE" and self.active != "NONE" and raw != self.active:
                self.active = "NONE"
            if accepted is not None:
                self.active, self.t = accepted, now
            elif raw != "NONE" and raw == self.active:
                self.t = now
            return self.active


deb = Debouncer()
command_state = CommandState()


# ============================================================
# PREDICTION EXTRACTION
# ============================================================
def _bearing(result, hand_index, hfov_deg):
    if hand_index >= len(result.hand_landmarks):
        return None
    x = result.hand_landmarks[hand_index][0].x
    if MIRRORED_INPUT:
        x = 1.0 - x                      # back to the TRUE camera frame
    return math.degrees(math.atan((x - 0.5) * 2 * math.tan(math.radians(hfov_deg) / 2)))


def extract_prediction(result, active_cmd="NONE", hfov_deg=CAMERA_HFOV_DEG):
    info = {"raw": "NONE", "label": "none", "score": 0.0, "top_label": "none",
            "top_score": 0.0, "bearing": None, "hand": False, "n_hands": 0}
    landmarks, gestures = result.hand_landmarks or [], result.gestures or []
    if not landmarks:
        return info
    info.update(hand=True, n_hands=len(landmarks), bearing=_bearing(result, 0, hfov_deg))
    cands = []
    for i, hg in enumerate(gestures):
        if not hg:
            continue
        label, score = hg[0].category_name, float(hg[0].score)
        if score > info["top_score"]:
            info.update(top_label=label, top_score=score)
        cmd = MAP.get(label)
        if cmd is not None:
            thr = MIN_SCORE_BY_CMD[cmd]
            if cmd == active_cmd:                      # hysteresis: start strict, hold permissive
                thr = min(thr, MIN_SCORE_HOLD)
            if score >= thr:
                cands.append((cmd, label, score, i))
    if not cands:
        info.update(label=info["top_label"], score=info["top_score"])
        return info
    pool = [c for c in cands if c[0] == "STOP"] or cands     # STOP always wins
    if len({c[0] for c in pool}) > 1:
        info.update(label="conflict", score=info["top_score"])
        return info
    cmd, label, score, hi = max(pool, key=lambda c: c[2])
    info.update(raw=cmd, label=label, score=score, bearing=_bearing(result, hi, hfov_deg))
    return info


# ============================================================
# SNAPSHOT
# ============================================================
def get_snapshot():
    now = time.monotonic()
    with lock:
        s = dict(state)
    s["cmd"] = command_state.effective(now)
    lh = s["last_hand_seen"]
    if lh is None:
        s["tracking"], s["status"] = False, "WAITING FOR HAND"
    elif (now - lh) * 1000 > TRACKING_LOST_MS:
        s["tracking"], s["status"] = False, "TRACKING LOST"
    else:
        s["tracking"], s["status"] = True, "TRACKING"
    return s


# ============================================================
# MEDIAPIPE CALLBACK
# ============================================================
FRAME_FIELDS = ["timestamp", "session", "condition", "trial_id", "phase", "expected_command",
                "raw_command", "gesture_label", "confidence", "top_label", "top_score",
                "hand_detected", "n_hands", "frame_count", "accepted_command", "accepted_event",
                "effective_command", "bearing_deg", "infer_ms", "processing_fps",
                "capture_fps", "latency_ms"]


def on_result(result, image, ts_ms):
    global last_flush
    now = time.monotonic()
    t_sub = submit_times.pop(ts_ms, None)
    infer_ms = (now - t_sub) * 1000 if t_sub is not None else None

    p = extract_prediction(result, command_state.effective(now))
    raw = p["raw"]

    callback_times.append(now)
    while callback_times and callback_times[0] < now - 1.0:
        callback_times.popleft()
    fps = ((len(callback_times) - 1) / (callback_times[-1] - callback_times[0])
           if len(callback_times) > 1 and callback_times[-1] > callback_times[0] else 0.0)

    accepted = deb.update(raw, now)
    command_state.update(raw, accepted, now)
    latency_ms = ((now - deb.candidate_started_at) * 1000
                  if accepted is not None and deb.candidate_started_at is not None else None)

    with lock:
        if p["hand"]:
            state["last_hand_seen"] = now
        state.update(raw_cmd=raw, label=p["label"], score=p["score"], top_label=p["top_label"],
                     top_score=p["top_score"], bearing_deg=p["bearing"], n_hands=p["n_hands"],
                     processing_fps=fps)
        if accepted is not None:
            state["accepted_cmd"] = accepted
        cap_fps, last_acc = state["capture_fps"], state["accepted_cmd"]
        phase, target, trial = state["phase"], state["target"], state["trial_id"]

    eff = command_state.effective(now)
    if phase in ("MANUAL", "SOAK"):
        expected = manual_expected if phase == "MANUAL" else "NONE"
    else:
        expected = target if phase == "HOLD" else "NONE"

    with frames_lock:
        if frames_writer is not None:
            frames_writer.writerow({
                "timestamp": now, "session": SESSION["name"], "condition": SESSION["condition"],
                "trial_id": trial, "phase": phase, "expected_command": expected,
                "raw_command": raw, "gesture_label": p["label"], "confidence": p["score"],
                "top_label": p["top_label"], "top_score": p["top_score"],
                "hand_detected": p["hand"], "n_hands": p["n_hands"],
                "frame_count": deb.frame_count, "accepted_command": last_acc,
                "accepted_event": accepted if accepted is not None else "NONE",
                "effective_command": eff, "bearing_deg": p["bearing"], "infer_ms": infer_ms,
                "processing_fps": fps, "capture_fps": cap_fps,
                "latency_ms": latency_ms if accepted == expected else None})
            if now - last_flush > 1.0:                 # flush ~1x/s, not per frame
                frames_file.flush()
                last_flush = now


# ============================================================
# HEARTBEAT
# ============================================================
def heartbeat(ser=None):
    seq, last_printed = 0, None
    interval = 1.0 / HEARTBEAT_HZ
    while not shutdown_event.is_set():
        command = command_state.effective(time.monotonic())
        line = f"$GST,{seq},{command}\n"
        try:
            if ser is not None:
                ser.write(line.encode("utf-8"))
            elif command != last_printed:
                print(line, end="", flush=True)
                last_printed = command
        except Exception as exc:
            print(f"Communication error: {exc}", flush=True)
            shutdown_event.set()
            break
        seq += 1
        shutdown_event.wait(interval)
    try:
        if ser is not None:
            ser.write(f"$GST,{seq},NONE\n".encode("utf-8"))
        else:
            print(f"$GST,{seq},NONE", flush=True)
    except Exception:
        pass


# ============================================================
# SOAK (false-positive) COUNTER
# ============================================================
class SoakCounter:
    def __init__(self, minutes):
        self.minutes, self.t0, self.prev, self.events = minutes, None, "NONE", []

    def tick(self, now, eff):
        if self.t0 is None:
            self.t0 = now
        if eff != "NONE" and self.prev == "NONE":
            self.events.append((now - self.t0, eff))
            print(f"[soak] false command event: {eff} at {now - self.t0:.0f} s", flush=True)
        self.prev = eff
        return self.minutes * 60 - (now - self.t0)

    def summary(self, now):
        dur = max(now - (self.t0 or now), 1e-9)
        hrs = dur / 3600
        s = f"Soak {dur/60:.1f} min: {len(self.events)} false command event(s) ({len(self.events)/hrs:.1f}/h)"
        if not self.events:
            s += f"; 95% upper bound ~{3/hrs:.1f} per hour (rule of three)"
        return s


# ============================================================
# OVERLAY
# ============================================================
def draw_label(frame, text, pos, color, scale=0.65):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, COLORS["black"], 4, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_overlay(frame, s, mode_text="MANUAL", prompt=None):
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (10, 10), (min(w - 10, 570), 270), (25, 25, 25), -1)
    cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)
    cmd = s["cmd"]
    draw_label(frame, f"GESTURE: {s['label']}", (25, 42), COLORS["cyan"])
    draw_label(frame, f"CONFIDENCE: {s['score'] * 100:.1f}%", (25, 78), COLORS["yellow"])
    draw_label(frame, f"COMMAND: {cmd}", (25, 115), COMMAND_COLORS.get(cmd, COLORS["grey"]), 0.75)
    draw_label(frame, f"STATUS: {s['status']}", (25, 150),
               COLORS["green"] if s["tracking"] else COLORS["orange"], 0.55)
    thr = (f"MIN: S {MIN_SCORE_BY_CMD['STOP']:.2f} | G {MIN_SCORE_BY_CMD['GO']:.2f} | "
           f"L {MIN_SCORE_BY_CMD['LIFT']:.2f} | D {MIN_SCORE_BY_CMD['LOWER']:.2f} | hold {MIN_SCORE_HOLD:.2f}")
    draw_label(frame, thr, (25, 180), COLORS["white"], 0.42)
    if s["bearing_deg"] is not None:
        draw_label(frame, f"BEARING: {s['bearing_deg']:.1f} deg", (25, 215), COLORS["white"], 0.45)
    draw_label(frame, f"PROCESSING FPS: {s['processing_fps']:.1f}", (300, 215), COLORS["yellow"], 0.42)
    draw_label(frame, f"CAPTURE FPS: {s['capture_fps']:.1f}", (300, 245), COLORS["white"], 0.42)
    draw_label(frame, mode_text, (max(10, w - 330), 35), COLORS["white"], 0.55)
    if prompt:
        phase, target, left, idx, total = prompt
        ov = frame.copy()
        cv2.rectangle(ov, (0, h - 100), (w, h), (25, 25, 25), -1)
        cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
        name = GuidedTest.PRETTY.get(target, target)
        col = COMMAND_COLORS.get(target, COLORS["white"])
        if phase == "REST":
            msg = "HANDS DOWN - GET READY" + (f" - NEXT: {name}" if SHOW_NEXT else "")
            draw_label(frame, msg, (20, h - 55), COLORS["yellow"], 0.9)
        elif phase == "HOLD":
            draw_label(frame, f"NOW: {name}  ({left:.1f}s)", (20, h - 55), col, 1.0)
        else:
            draw_label(frame, "HANDS DOWN", (20, h - 55), COLORS["yellow"], 1.0)
        draw_label(frame, f"trial {idx}/{total}", (20, h - 20), COLORS["white"], 0.5)
    return frame


# ============================================================
# MAIN
# ============================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=CAMERA_INDEX)
    ap.add_argument("--serial", default=SERIAL_PORT)
    ap.add_argument("--guided", action="store_true")
    ap.add_argument("--reps", type=int, default=10, help="guided trials per gesture")
    ap.add_argument("--soak", type=float, default=0.0, help="false-positive run, minutes")
    ap.add_argument("--condition", default="baseline")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--show-next", action="store_true", help="reveal the next gesture during REST")
    return ap.parse_args(argv)


def main(argv=None):
    global frames_file, frames_writer, guide, manual_expected, SHOW_NEXT
    args = parse_args(argv)
    SHOW_NEXT = args.show_next
    if not os.path.exists(MODEL):
        raise SystemExit(f"Model not found: {MODEL}")

    SESSION["name"] = time.strftime("%Y%m%d_%H%M%S")
    SESSION["condition"] = args.condition
    outdir = os.path.join(BASE, "evaluation", "raw_results")
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.join(outdir, f"{SESSION['name']}_{args.condition}")

    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.LIVE_STREAM, num_hands=2,
        result_callback=on_result)

    ser = None
    if args.serial:
        import serial
        try:
            ser = serial.Serial(args.serial, BAUD_RATE, timeout=0.1)
        except Exception as exc:
            raise SystemExit(f"Could not initialize serial: {exc}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Camera could not be opened.")
    meta = {"session": SESSION["name"], "condition": args.condition, "args": vars(args),
            "camera_index": args.camera,
            "width": cap.get(cv2.CAP_PROP_FRAME_WIDTH), "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            "camera_fps_prop": cap.get(cv2.CAP_PROP_FPS), "model": MODEL,
            "min_score_by_cmd": MIN_SCORE_BY_CMD, "min_score_hold": MIN_SCORE_HOLD,
            "frame_thresholds": FRAME_THRESHOLDS, "hold_ms": HOLD_MS,
            "hfov_deg_placeholder": CAMERA_HFOV_DEG, "opencv": cv2.__version__,
            "mediapipe": getattr(mp, "__version__", "unknown")}
    with open(stem + "_session.json", "w") as f:
        json.dump(meta, f, indent=2)

    frames_file = open(stem + "_frames.csv", "w", newline="", encoding="utf-8")
    frames_writer = csv.DictWriter(frames_file, fieldnames=FRAME_FIELDS)
    frames_writer.writeheader()

    soak = SoakCounter(args.soak) if args.soak > 0 else None
    if args.guided:
        guide = GuidedTest(reps=args.reps, condition=args.condition, seed=args.seed)
        total = len(guide.queue)
        with lock:
            state["phase"] = "REST"
    elif soak:
        with lock:
            state["phase"] = "SOAK"

    hb = threading.Thread(target=heartbeat, args=(ser,), daemon=True)
    hb.start()
    last_ts, final_text = 0, ""
    try:
        with vision.GestureRecognizer.create_from_options(options) as rec:
            while not shutdown_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    print("Camera returned no frame.")
                    break
                now = time.monotonic()
                capture_times.append(now)
                while capture_times and capture_times[0] < now - 1.0:
                    capture_times.popleft()
                with lock:
                    state["capture_fps"] = ((len(capture_times) - 1) / (capture_times[-1] - capture_times[0])
                                            if len(capture_times) > 1 and capture_times[-1] > capture_times[0] else 0.0)

                frame = cv2.flip(frame, 1)                       # mirror BEFORE recognition
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = max(int(now * 1000), last_ts + 1)           # strictly increasing
                last_ts = ts
                submit_times[ts] = now
                if len(submit_times) > 300:
                    for k in sorted(submit_times)[:150]:
                        submit_times.pop(k, None)
                rec.recognize_async(img, ts)

                eff = command_state.effective(now)
                prompt, mode_text = None, "MANUAL (keys 1-5 set expected)"
                if guide is not None:
                    phase, target, left = guide.tick(now, eff)
                    if guide.done:
                        final_text = guide.summary()
                        break
                    with lock:
                        state.update(phase=phase, target=target, trial_id=guide.trial_id)
                    prompt = (phase, target, left, guide.trial_id, total)
                    mode_text = f"GUIDED [{args.condition}]"
                elif soak is not None:
                    left = soak.tick(now, eff)
                    mode_text = f"SOAK {max(left, 0) / 60:.1f} min left, events {len(soak.events)}"
                    if left <= 0:
                        final_text = soak.summary(now)
                        break

                frame = draw_overlay(frame, get_snapshot(), mode_text, prompt)
                cv2.imshow("MediaPipe Gesture Recognition | Press Q to quit", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    if soak is not None:
                        final_text = soak.summary(now)
                    break
                if guide is None and soak is None and key in map(ord, "12345"):
                    manual_expected = {"1": "STOP", "2": "GO", "3": "LIFT", "4": "LOWER", "5": "NONE"}[chr(key)]
                    print(f"Evaluation target: {manual_expected}")
    finally:
        shutdown_event.set()
        with frames_lock:
            frames_writer = None
            frames_file.close()
        cap.release()
        cv2.destroyAllWindows()
        hb.join(timeout=1)
        if ser is not None and ser.is_open:
            ser.close()
        if guide is not None and guide.rows:
            with open(stem + "_trials.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(guide.rows[0].keys()))
                w.writeheader()
                w.writerows(guide.rows)
            final_text = final_text or guide.summary()
        if final_text:
            print("\n" + final_text)
            with open(stem + "_summary.txt", "w") as f:
                f.write(final_text + "\n")
        print("Gesture recognition stopped.")


if __name__ == "__main__":
    main()