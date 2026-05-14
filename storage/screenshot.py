import cv2
import os
from datetime import datetime
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import VIOLATIONS_DIR, RED, WHITE

os.makedirs(VIOLATIONS_DIR, exist_ok=True)


def save_screenshot(frame, cam_id, violation_type, person_box=None):
    """
    Save annotated screenshot as evidence.
    Returns saved file path.
    """
    snap = frame.copy()
    h, w = snap.shape[:2]

    # draw red banner at top
    cv2.rectangle(snap, (0, 0), (w, 55), RED, -1)
    cv2.putText(snap, f"SOP BREACH DETECTED — {violation_type.upper()}",
                (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, WHITE, 2, cv2.LINE_AA)

    # timestamp
    ts_display = datetime.now().strftime("%d %b %Y  %H:%M:%S")
    cv2.putText(snap, ts_display,
                (w - 260, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)

    # red box around person
    if person_box:
        x1, y1, x2, y2 = person_box
        cv2.rectangle(snap, (x1, y1), (x2, y2), RED, 3)
        cv2.putText(snap, "VIOLATION",
                    (x1, max(y1-10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2, cv2.LINE_AA)

    # filename
    ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{cam_id}_{violation_type.replace(' ','_')}_{ts_file}.jpg"
    filepath = os.path.join(VIOLATIONS_DIR, filename)

    cv2.imwrite(filepath, snap)
    print(f"[SCREENSHOT] Saved: {filepath}")
    return filepath