import cv2
import os
import sys
import time
import threading
import numpy as np

# ── path setup ───────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from config import (
    CAMERAS, FEED_WIDTH, FEED_HEIGHT, SIDEBAR_WIDTH,
    HEADER_HEIGHT, FOOTER_HEIGHT, CANVAS_WIDTH, CANVAS_HEIGHT,
    GREEN, RED, YELLOW, WHITE, GRAY, DARK, BG, ORANGE
)
from cameras.stream         import CamStream
from detection.pose_detector  import PoseDetector
from detection.violation_engine import ViolationEngine
from storage.logger         import log_violation, get_all
from storage.screenshot     import save_screenshot
from ui.sidebar             import draw_sidebar


# ── init ─────────────────────────────────────────────────────────────
print("=" * 55)
print("  AI CCTV — SOP Monitoring System")
print("=" * 55)

print("[INIT] Loading MediaPipe Pose model...")
detector = PoseDetector()
print("[INIT] Pose model ready.")

# one stream + engine per camera
streams  = []
engines  = []
for i, cam in enumerate(CAMERAS):
    s = CamStream(i, cam)
    s.start()
    streams.append(s)
    engines.append(ViolationEngine(cam["id"], cam["name"]))

print(f"[INIT] {len(streams)} camera streams started.")
print("[INIT] Waiting 4 seconds for streams to connect...")
time.sleep(4)


# ── AI processing thread ─────────────────────────────────────────────
# Runs in background; processes current camera frame
_ai_results = {}   # cam_index → {frame, phone_call, confidence, person_box, duration}
_ai_lock    = threading.Lock()
_current_cam = [0]


def ai_worker():
    while True:
        idx    = _current_cam[0]
        stream = streams[idx]
        engine = engines[idx]

        frame = stream.get_frame()
        if frame is None:
            time.sleep(0.1)
            continue

        # run pose detection
        annotated, phone_call, confidence, person_box = detector.detect(frame)

        # run violation engine
        triggered, duration = engine.update(phone_call, confidence)

        if triggered:
            # save screenshot
            shot_path = save_screenshot(
                annotated, stream.id, "Phone Call", person_box
            )
            # log
            log_violation(
                stream.id, stream.name,
                "Phone Call",
                duration,
                shot_path,
                confidence
            )

        with _ai_lock:
            _ai_results[idx] = {
                "frame":       annotated,
                "phone_call":  phone_call,
                "confidence":  confidence,
                "person_box":  person_box,
                "duration":    duration,
            }

        time.sleep(0.05)


ai_thread = threading.Thread(target=ai_worker, daemon=True)
ai_thread.start()
print("[INIT] AI detection thread started.")


# ── mouse handler ─────────────────────────────────────────────────────
_clicked = [None]

def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    h = param["h"]
    fw = param["fw"]
    # PREV
    if 20 <= x <= 150 and h - FOOTER_HEIGHT + 6 <= y <= h - 10:
        _clicked[0] = "prev"
    # NEXT
    elif fw - 150 <= x <= fw - 20 and h - FOOTER_HEIGHT + 6 <= y <= h - 10:
        _clicked[0] = "next"


# ── drawing helpers ───────────────────────────────────────────────────
def draw_header(canvas, stream):
    cv2.rectangle(canvas, (0, 0), (FEED_WIDTH, HEADER_HEIGHT), DARK, -1)

    label = f"CAM {stream.index+1:02d}/{len(streams):02d}   {stream.name}"
    cv2.putText(canvas, label,
                (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.82, GREEN, 2, cv2.LINE_AA)

    ts = time.strftime("%d %b %Y    %H:%M:%S")
    cv2.putText(canvas, ts,
                (FEED_WIDTH - 270, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GRAY, 1, cv2.LINE_AA)

    # live badge
    badge_color = GREEN if stream.status == "LIVE" else RED
    cv2.rectangle(canvas, (FEED_WIDTH - 360, 10), (FEED_WIDTH - 280, 38), (0,0,0), -1)
    cv2.rectangle(canvas, (FEED_WIDTH - 360, 10), (FEED_WIDTH - 280, 38), badge_color, 1)
    cv2.putText(canvas, stream.status,
                (FEED_WIDTH - 354, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, badge_color, 1, cv2.LINE_AA)


def draw_footer(canvas, current_index, total):
    fy = CANVAS_HEIGHT - FOOTER_HEIGHT
    cv2.rectangle(canvas, (0, fy), (FEED_WIDTH, CANVAS_HEIGHT), DARK, -1)

    # PREV
    cv2.rectangle(canvas, (20, fy+6), (150, fy+38), (40,40,55), -1)
    cv2.rectangle(canvas, (20, fy+6), (150, fy+38), GREEN, 1)
    cv2.putText(canvas, "<  PREV", (32, fy+27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 1, cv2.LINE_AA)

    # NEXT
    cv2.rectangle(canvas, (FEED_WIDTH-150, fy+6), (FEED_WIDTH-20, fy+38), (40,40,55), -1)
    cv2.rectangle(canvas, (FEED_WIDTH-150, fy+6), (FEED_WIDTH-20, fy+38), GREEN, 1)
    cv2.putText(canvas, "NEXT  >", (FEED_WIDTH-138, fy+27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 1, cv2.LINE_AA)

    # dots
    dot_y   = fy + 44
    start_x = FEED_WIDTH // 2 - total * 9
    for i in range(total):
        color = GREEN if i == current_index else (60, 60, 80)
        cv2.circle(canvas, (start_x + i * 18, dot_y), 4, color, -1)

    hint = "Arrow keys / Click  |  Q to Quit"
    hsz  = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
    cv2.putText(canvas, hint,
                (FEED_WIDTH//2 - hsz[0]//2, fy+27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1, cv2.LINE_AA)


def draw_phone_warning(canvas, ai_res):
    if not ai_res:
        return
    duration   = ai_res.get("duration", 0)
    phone_call = ai_res.get("phone_call", False)
    confidence = ai_res.get("confidence", 0)

    if not phone_call and duration < 1:
        return

    # warning bar on feed
    bar_y = HEADER_HEIGHT + 5
    if phone_call:
        bar_color = RED
        label = f"⚠  PHONE CALL DETECTED  —  {duration:.1f}s  —  Conf {int(confidence*100)}%"
    else:
        return

    overlay = canvas.copy()
    cv2.rectangle(overlay, (5, bar_y), (FEED_WIDTH-5, bar_y+38), bar_color, -1)
    cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)
    cv2.putText(canvas, label,
                (14, bar_y+26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2, cv2.LINE_AA)


# ── main loop ─────────────────────────────────────────────────────────
def main():
    current_index = 0
    total         = len(streams)

    win = "AI CCTV — SOP Monitor"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, CANVAS_WIDTH, CANVAS_HEIGHT)

    mouse_param = {"h": CANVAS_HEIGHT, "fw": FEED_WIDTH}
    cv2.setMouseCallback(win, on_mouse, mouse_param)

    print("[MAIN] Dashboard running. Press Q to quit.")

    while True:
        _current_cam[0] = current_index

        canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), BG, dtype=np.uint8)
        stream = streams[current_index]

        # get latest AI result for this cam
        with _ai_lock:
            ai_res = _ai_results.get(current_index, None)

        # feed frame
        if ai_res and ai_res["frame"] is not None:
            feed = cv2.resize(ai_res["frame"], (FEED_WIDTH, FEED_HEIGHT))
        else:
            feed = np.full((FEED_HEIGHT, FEED_WIDTH, 3), BG, dtype=np.uint8)
            msg = stream.status if stream.status != "LIVE" else "Waiting for AI..."
            tsz = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            cv2.putText(feed, msg,
                        (FEED_WIDTH//2 - tsz[0]//2, FEED_HEIGHT//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, GRAY, 2)

        canvas[HEADER_HEIGHT:HEADER_HEIGHT+FEED_HEIGHT, 0:FEED_WIDTH] = feed

        draw_header(canvas, stream)
        draw_phone_warning(canvas, ai_res)
        draw_footer(canvas, current_index, total)
        draw_sidebar(canvas, FEED_WIDTH, get_all())

        cv2.imshow(win, canvas)

        key = cv2.waitKey(30) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == 83 or key == ord('d'):   # RIGHT
            current_index = (current_index + 1) % total
        elif key == 81 or key == ord('a'):   # LEFT
            current_index = (current_index - 1) % total

        if _clicked[0] == "next":
            current_index = (current_index + 1) % total
            _clicked[0] = None
        elif _clicked[0] == "prev":
            current_index = (current_index - 1) % total
            _clicked[0] = None

    for s in streams:
        s.stop()
    cv2.destroyAllWindows()
    print("[MAIN] System stopped.")


if __name__ == "__main__":
    main()