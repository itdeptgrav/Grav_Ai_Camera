import os

# ─── CAMERAS ─────────────────────────────────────────────────────────
CAMERAS = [
    {"id": "CAM01", "name": "Floor 1 - Entry",  "url": "rtsp://ai_live:LiveStreaming%40123@192.168.1.49:554/cam/realmonitor?channel=8&subtype=1"},
    {"id": "CAM02", "name": "Floor 1 - Hall",   "url": "rtsp://ai_live:LiveStreaming%40123@192.168.1.49:554/cam/realmonitor?channel=5&subtype=1"},
    {"id": "CAM03", "name": "Floor 2 - Desk",   "url": "rtsp://ai_live:LiveStreaming%40123@192.168.1.49:554/cam/realmonitor?channel=6&subtype=1"},
]

# ─── PATHS ───────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
VIOLATIONS_DIR  = os.path.join(BASE_DIR, "violations")
LOGS_DIR        = os.path.join(BASE_DIR, "logs")
LOG_FILE        = os.path.join(LOGS_DIR, "violations.json")

# ─── DETECTION SETTINGS ──────────────────────────────────────────────
# How many seconds of continuous phone-to-ear before violation triggers
PHONE_CALL_DURATION_THRESHOLD = 8   # seconds

# Process AI every N seconds (lower = more accurate but heavier)
AI_PROCESS_INTERVAL = 0.8           # seconds

# MediaPipe pose confidence
POSE_DETECTION_CONFIDENCE   = 0.5
POSE_TRACKING_CONFIDENCE    = 0.5

# Wrist-to-ear distance threshold
# (fraction of person bounding box height)
WRIST_EAR_THRESHOLD = 0.28

# ─── DISPLAY SETTINGS ────────────────────────────────────────────────
FEED_WIDTH   = 1100
FEED_HEIGHT  = 680
SIDEBAR_WIDTH = 300
HEADER_HEIGHT = 50
FOOTER_HEIGHT = 50

CANVAS_WIDTH  = FEED_WIDTH + SIDEBAR_WIDTH
CANVAS_HEIGHT = FEED_HEIGHT + HEADER_HEIGHT + FOOTER_HEIGHT

# ─── COLOURS (BGR) ───────────────────────────────────────────────────
GREEN   = (0, 200, 80)
RED     = (0, 0, 220)
YELLOW  = (0, 200, 255)
ORANGE  = (0, 140, 255)
WHITE   = (220, 220, 220)
GRAY    = (80, 80, 100)
DARK    = (25, 25, 35)
BG      = (15, 15, 20)
SIDEBAR_BG = (18, 18, 25)