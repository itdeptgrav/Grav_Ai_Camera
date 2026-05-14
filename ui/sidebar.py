import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    SIDEBAR_WIDTH, RED, YELLOW, WHITE, GRAY,
    DARK, SIDEBAR_BG, GREEN, CANVAS_HEIGHT
)


def draw_sidebar(canvas, sidebar_x, violations):
    h = canvas.shape[0]
    w = canvas.shape[1]

    # background
    cv2.rectangle(canvas, (sidebar_x, 0), (w, h), SIDEBAR_BG, -1)

    # header
    cv2.rectangle(canvas, (sidebar_x, 0), (w, 48), DARK, -1)
    cv2.putText(canvas, "SOP BREACHES",
                (sidebar_x + 10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, RED, 2, cv2.LINE_AA)

    count = len(violations)
    count_color = RED if count > 0 else GRAY
    cv2.putText(canvas, f"{count} alerts",
                (w - 80, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, count_color, 1, cv2.LINE_AA)

    # divider
    cv2.line(canvas, (sidebar_x, 48), (w, 48), (50, 50, 60), 1)

    if count == 0:
        cv2.putText(canvas, "No violations yet",
                    (sidebar_x + 20, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1, cv2.LINE_AA)
        cv2.putText(canvas, "System monitoring...",
                    (sidebar_x + 20, h // 2 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50, 50, 65), 1, cv2.LINE_AA)
        return

    # show latest violations (newest first)
    y = 58
    card_w = w - sidebar_x - 8
    shown  = list(reversed(violations))[:5]   # last 5

    for v in shown:
        if y + 125 > h:
            break

        # card
        cv2.rectangle(canvas, (sidebar_x + 4, y),
                      (sidebar_x + 4 + card_w, y + 122), (28, 28, 40), -1)
        cv2.rectangle(canvas, (sidebar_x + 4, y),
                      (sidebar_x + 4 + card_w, y + 122), RED, 1)

        # top strip
        cv2.rectangle(canvas, (sidebar_x + 4, y),
                      (sidebar_x + 4 + card_w, y + 24), RED, -1)

        id_txt = v.get("id", "VIO")
        cv2.putText(canvas, f"{id_txt}  —  {v['type'].upper()}",
                    (sidebar_x + 10, y + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)

        # camera
        cv2.putText(canvas, f"Cam: {v['camera']}",
                    (sidebar_x + 10, y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, WHITE, 1, cv2.LINE_AA)

        # time
        cv2.putText(canvas, f"Time: {v['timestamp']}",
                    (sidebar_x + 10, y + 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, YELLOW, 1, cv2.LINE_AA)

        # duration
        cv2.putText(canvas, f"Duration: {v['duration_sec']}s  |  Conf: {v.get('confidence_pct',0)}%",
                    (sidebar_x + 10, y + 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, GRAY, 1, cv2.LINE_AA)

        # SOP text (wrapped)
        sop = v.get("sop_breach", "")[:55]
        cv2.putText(canvas, sop,
                    (sidebar_x + 10, y + 93),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (120, 120, 180), 1, cv2.LINE_AA)

        # thumbnail
        try:
            if v.get("screenshot") and os.path.exists(v["screenshot"]):
                thumb = cv2.imread(v["screenshot"])
                if thumb is not None:
                    thumb = cv2.resize(thumb, (65, 42))
                    tx = sidebar_x + card_w - 60
                    canvas[y + 36:y + 78, tx:tx + 65] = thumb
        except Exception:
            pass

        y += 128

    # total count footer
    cv2.rectangle(canvas, (sidebar_x, h - 30), (w, h), DARK, -1)
    cv2.putText(canvas, f"Total violations recorded: {count}",
                (sidebar_x + 10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, GRAY, 1, cv2.LINE_AA)


import os