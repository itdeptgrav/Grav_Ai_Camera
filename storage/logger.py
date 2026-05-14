import json
import os
import threading
from datetime import datetime
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LOG_FILE, LOGS_DIR

os.makedirs(LOGS_DIR, exist_ok=True)

_lock = threading.Lock()

# in-memory list
_violations = []

# load existing log on startup
if os.path.exists(LOG_FILE):
    try:
        with open(LOG_FILE, "r") as f:
            _violations = json.load(f)
    except:
        _violations = []


def log_violation(cam_id, cam_name, violation_type, duration_sec, screenshot_path, confidence):
    """
    Add a violation record.
    Returns the created entry dict.
    """
    with _lock:
        entry = {
            "id":             f"VIO_{len(_violations)+1:04d}",
            "cam_id":         cam_id,
            "camera":         cam_name,
            "type":           violation_type,
            "sop_breach":     _get_sop_text(violation_type),
            "timestamp":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec":   round(duration_sec, 1),
            "confidence_pct": int(confidence * 100),
            "screenshot":     screenshot_path,
        }
        _violations.append(entry)
        _save()
        print(f"[VIOLATION LOGGED] {entry['id']} | {cam_name} | {violation_type} | {round(duration_sec,1)}s")
        return entry


def get_all():
    with _lock:
        return list(_violations)


def _get_sop_text(vtype):
    texts = {
        "Phone Call": "Employee engaged in personal phone call during work hours. Violates SOP-HR-007: Mobile device usage policy.",
    }
    return texts.get(vtype, "SOP violation detected.")


def _save():
    try:
        with open(LOG_FILE, "w") as f:
            json.dump(_violations, f, indent=2)
    except Exception as e:
        print(f"[LOGGER] Failed to save: {e}")