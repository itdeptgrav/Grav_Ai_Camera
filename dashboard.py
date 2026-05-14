import cv2
import os
import time
import threading
import numpy as np

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# ─── ADD YOUR CAMERAS HERE ───────────────────────────────────────────
CAMERAS = [
    
    {"name": "Floor 9 - Storage",    "url": "rtsp://ai_live:LiveStreaming%40123@192.168.1.49:554/cam/realmonitor?channel=14&subtype=1"},
    {"name": "Floor 9 - Cabin",      "url": "rtsp://ai_live:LiveStreaming%40123@192.168.1.49:554/cam/realmonitor?channel=18&subtype=1"},
    {"name": "Floor 10 - Reception", "url": "rtsp://ai_live:LiveStreaming%40123@192.168.1.49:554/cam/realmonitor?channel=19&subtype=1"},
    {"name": "Floor 10 - Exit",      "url": "rtsp://ai_live:LiveStreaming%40123@192.168.1.49:554/cam/realmonitor?channel=20&subtype=1"},
]
# ─────────────────────────────────────────────────────────────────────

# colours (BGR)
BG_COLOR = (15, 15, 20)
GREEN    = (0, 200, 80)
RED      = (60, 60, 200)
WHITE    = (220, 220, 220)
GRAY     = (80, 80, 100)
DARK     = (25, 25, 35)


class CamStream:
    def __init__(self, index, info):
        self.index    = index
        self.name     = info["name"]
        self.url      = info["url"]
        self.frame    = None
        self.status   = "Connecting..."
        self.fps      = 0
        self._running = False
        self._lock    = threading.Lock()
        self._fc      = 0
        self._t0      = time.time()

    def start(self):
        self._running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self._running:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                self.status = "OFFLINE"
                time.sleep(5)
                continue
            self.status = "LIVE"
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    self.status = "Reconnecting..."
                    break
                with self._lock:
                    self.frame = frame
                self._fc += 1
                elapsed = time.time() - self._t0
                if elapsed >= 2:
                    self.fps = self._fc / elapsed
                    self._fc = 0
                    self._t0 = time.time()
            cap.release()

    def get_frame(self):
        with self._lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self._running = False


def draw_ui(frame, stream, current_index, total):
    h, w = frame.shape[:2]

    # ── top header ───────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 55), DARK, -1)

    cv2.putText(frame, f"CAM {current_index+1:02d} / {total:02d}",
                (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2, cv2.LINE_AA)

    name_size = cv2.getTextSize(stream.name, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 1)[0]
    cv2.putText(frame, stream.name,
                (w//2 - name_size[0]//2, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 1, cv2.LINE_AA)

    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, ts, (w - 110, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GRAY, 1, cv2.LINE_AA)

    # ── status + fps ─────────────────────────────────────────────────
    badge_color = GREEN if stream.status == "LIVE" else RED
    cv2.rectangle(frame, (16, 65), (85, 88), (0,0,0), -1)
    cv2.rectangle(frame, (16, 65), (85, 88), badge_color, 1)
    cv2.putText(frame, stream.status, (20, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, badge_color, 1, cv2.LINE_AA)

    cv2.putText(frame, f"{stream.fps:.1f} FPS",
                (w - 100, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1, cv2.LINE_AA)

    # ── bottom nav bar ───────────────────────────────────────────────
    cv2.rectangle(frame, (0, h-55), (w, h), DARK, -1)

    # PREV button
    cv2.rectangle(frame, (20, h-44), (150, h-12), (40,40,55), -1)
    cv2.rectangle(frame, (20, h-44), (150, h-12), GREEN, 1)
    cv2.putText(frame, "<  PREV", (32, h-22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 1, cv2.LINE_AA)

    # NEXT button
    cv2.rectangle(frame, (w-150, h-44), (w-20, h-12), (40,40,55), -1)
    cv2.rectangle(frame, (w-150, h-44), (w-20, h-12), GREEN, 1)
    cv2.putText(frame, "NEXT  >", (w-138, h-22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 1, cv2.LINE_AA)

    # center hint
    hint = "Arrow Keys or Click Buttons  |  Q to Quit"
    hint_size = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
    cv2.putText(frame, hint,
                (w//2 - hint_size[0]//2, h-22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GRAY, 1, cv2.LINE_AA)

    # ── dot indicators ───────────────────────────────────────────────
    dot_y     = h - 6
    dot_gap   = 18
    total_w   = total * dot_gap
    start_x   = w//2 - total_w//2
    for i in range(total):
        color = GREEN if i == current_index else (60, 60, 80)
        cv2.circle(frame, (start_x + i * dot_gap, dot_y), 4, color, -1)

    return frame


def make_offline_screen(w, h, name, status):
    screen = np.full((h, w, 3), BG_COLOR, dtype=np.uint8)
    cx, cy = w//2, h//2
    cv2.rectangle(screen, (cx-60, cy-40), (cx+60, cy+40), (40,40,50), -1)
    cv2.rectangle(screen, (cx-60, cy-40), (cx+60, cy+40), (70,70,80), 1)
    cv2.circle(screen, (cx, cy), 20, (60,60,70), -1)
    cv2.putText(screen, status,
                (cx - len(status)*7, cy+70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80,80,100), 1, cv2.LINE_AA)
    cv2.putText(screen, name,
                (cx - len(name)*5, cy+100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1, cv2.LINE_AA)
    return screen


# ── mouse handler ────────────────────────────────────────────────────
clicked = None

def on_mouse(event, x, y, flags, param):
    global clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        w = param["w"]
        h = param["h"]
        if 20 <= x <= 150 and h-44 <= y <= h-12:
            clicked = "prev"
        elif w-150 <= x <= w-20 and h-44 <= y <= h-12:
            clicked = "next"


def main():
    global clicked

    print("Starting AI CCTV Viewer...")
    streams = []
    for i, cam in enumerate(CAMERAS):
        s = CamStream(i, cam)
        s.start()
        streams.append(s)

    print(f"Connecting to {len(streams)} cameras... please wait 3 seconds")
    time.sleep(3)

    current_index = 0
    total = len(streams)

    win = "AI CCTV Viewer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    mouse_param = {"w": 1280, "h": 720}
    cv2.setMouseCallback(win, on_mouse, mouse_param)

    while True:
        stream = streams[current_index]
        frame  = stream.get_frame()

        if frame is None:
            frame = make_offline_screen(1280, 720, stream.name, stream.status)
        else:
            frame = cv2.resize(frame, (1280, 720))

        h, w = frame.shape[:2]
        mouse_param["w"] = w
        mouse_param["h"] = h

        frame = draw_ui(frame, stream, current_index, total)
        cv2.imshow(win, frame)

        key = cv2.waitKey(30) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key == 83 or key == ord('d'):    # RIGHT / D
            current_index = (current_index + 1) % total
        elif key == 81 or key == ord('a'):    # LEFT / A
            current_index = (current_index - 1) % total

        if clicked == "next":
            current_index = (current_index + 1) % total
            clicked = None
        elif clicked == "prev":
            current_index = (current_index - 1) % total
            clicked = None

    for s in streams:
        s.stop()
    cv2.destroyAllWindows()
    print("Viewer closed.")


if __name__ == "__main__":
    main()