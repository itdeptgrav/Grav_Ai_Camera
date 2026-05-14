import cv2
import os
import time
import threading

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


class CamStream:
    """
    Reads RTSP stream continuously in background thread.
    Main thread just calls get_frame() anytime.
    """

    def __init__(self, index, cam_info):
        self.index   = index
        self.id      = cam_info["id"]
        self.name    = cam_info["name"]
        self.url     = cam_info["url"]

        self.frame   = None
        self.status  = "Connecting..."
        self.fps     = 0.0

        self._running = False
        self._lock    = threading.Lock()
        self._fc      = 0
        self._t0      = time.time()

    def start(self):
        self._running = True
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def _run(self):
        while self._running:
            print(f"[CAM {self.id}] Connecting...")
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                self.status = "OFFLINE"
                print(f"[CAM {self.id}] Cannot connect. Retrying in 5s...")
                time.sleep(5)
                continue

            self.status = "LIVE"
            print(f"[CAM {self.id}] Connected.")

            while self._running:
                ret, frame = cap.read()
                if not ret:
                    self.status = "Reconnecting..."
                    print(f"[CAM {self.id}] Stream lost. Reconnecting...")
                    break

                with self._lock:
                    self.frame = frame

                # FPS counter
                self._fc += 1
                elapsed = time.time() - self._t0
                if elapsed >= 2.0:
                    self.fps = self._fc / elapsed
                    self._fc = 0
                    self._t0 = time.time()

            cap.release()

    def get_frame(self):
        with self._lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self._running = False
        print(f"[CAM {self.id}] Stopped.")