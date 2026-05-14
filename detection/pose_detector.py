import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    WRIST_EAR_THRESHOLD,
    GREEN, RED, YELLOW, ORANGE, WHITE, GRAY
)
from ultralytics import YOLO

# Pose model
_pose_model = YOLO("yolov8n-pose.pt")

# Object detection model — used to CONFIRM a real person exists
_obj_model  = YOLO("yolov8n.pt")

# ── TUNING CONSTANTS ─────────────────────────────────────────────────
# Minimum fraction of frame area a person box must occupy
# Prevents tiny false detections like boxes, bags, objects
MIN_PERSON_AREA_RATIO = 0.04   # person must be at least 4% of frame

# Minimum pose keypoint confidence to trust
MIN_KP_CONF = 0.45

# Minimum YOLO person detection confidence
MIN_PERSON_CONF = 0.55

# Minimum number of valid body keypoints required
MIN_VALID_KPS = 4

# Keypoint indices (YOLOv8-pose COCO format)
KP_NOSE           = 0
KP_LEFT_EAR       = 3
KP_RIGHT_EAR      = 4
KP_LEFT_SHOULDER  = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW     = 7
KP_RIGHT_ELBOW    = 8
KP_LEFT_WRIST     = 9
KP_RIGHT_WRIST    = 10
KP_LEFT_HIP       = 11
KP_RIGHT_HIP      = 12


def _dist(p1, p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5


def _angle(a, b, c):
    ba = np.array([a[0]-b[0], a[1]-b[1]], dtype=float)
    bc = np.array([c[0]-b[0], c[1]-b[1]], dtype=float)
    n  = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc)/n, -1.0, 1.0))))


class PoseDetector:
    """
    Phone-call posture detector for top-down CCTV cameras.

    False positive prevention:
    1. Object detection confirms real person exists first
    2. Person bounding box must be large enough (real human size)
    3. Minimum keypoint confidence threshold
    4. Minimum number of visible keypoints required
    5. Combined signal scoring — needs multiple signals
    """

    def _get_confirmed_persons(self, frame):
        """
        Use YOLOv8 object detection to find confirmed person boxes.
        Returns list of (x1,y1,x2,y2) for real people only.
        """
        h, w = frame.shape[:2]
        frame_area = h * w

        results = _obj_model(frame, verbose=False, classes=[0])  # class 0 = person
        confirmed = []

        if not results or results[0].boxes is None:
            return confirmed

        for box in results[0].boxes:
            conf = float(box.conf[0])
            if conf < MIN_PERSON_CONF:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_area = (x2-x1) * (y2-y1)

            # must be large enough to be a real person
            if box_area / frame_area < MIN_PERSON_AREA_RATIO:
                continue

            confirmed.append((x1, y1, x2, y2, conf))

        return confirmed

    def detect(self, frame):
        """
        Process frame and detect phone-call posture.

        Returns:
            annotated_frame : frame with drawings
            phone_call      : bool
            confidence      : 0.0 - 1.0
            person_box      : (x1,y1,x2,y2) or None
        """
        h, w = frame.shape[:2]
        frame_area = h * w

        # ── STEP 1: confirm real persons exist ────────────────────────
        confirmed_persons = self._get_confirmed_persons(frame)

        if not confirmed_persons:
            # no real person detected — skip pose entirely
            cv2.putText(frame, "No person detected",
                        (10, h-12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, GRAY, 1, cv2.LINE_AA)
            return frame, False, 0.0, None

        # draw confirmed person boxes in green
        for (x1, y1, x2, y2, conf) in confirmed_persons:
            cv2.rectangle(frame, (x1,y1), (x2,y2), GREEN, 1)

        # ── STEP 2: run pose model ────────────────────────────────────
        pose_results = _pose_model(frame, verbose=False)

        if not pose_results or pose_results[0].keypoints is None:
            return frame, False, 0.0, None

        kp_data = pose_results[0].keypoints.data
        if kp_data is None or len(kp_data) == 0:
            return frame, False, 0.0, None

        best_conf  = 0.0
        best_box   = None
        phone_call = False

        for person_idx in range(len(kp_data)):
            kps = kp_data[person_idx].cpu().numpy()   # [17, 3]

            def get(idx):
                if idx >= len(kps):
                    return (0.0, 0.0, 0.0)
                return (float(kps[idx][0]), float(kps[idx][1]), float(kps[idx][2]))

            # ── STEP 3: count valid keypoints ─────────────────────────
            valid_kps = sum(1 for i in range(len(kps)) if kps[i][2] >= MIN_KP_CONF)
            if valid_kps < MIN_VALID_KPS:
                # not enough keypoints — probably not a real person
                continue

            # get keypoints
            nose      = get(KP_NOSE)
            l_ear     = get(KP_LEFT_EAR)
            r_ear     = get(KP_RIGHT_EAR)
            l_shoulder= get(KP_LEFT_SHOULDER)
            r_shoulder= get(KP_RIGHT_SHOULDER)
            l_elbow   = get(KP_LEFT_ELBOW)
            r_elbow   = get(KP_RIGHT_ELBOW)
            l_wrist   = get(KP_LEFT_WRIST)
            r_wrist   = get(KP_RIGHT_WRIST)
            l_hip     = get(KP_LEFT_HIP)
            r_hip     = get(KP_RIGHT_HIP)

            # ── STEP 4: compute person bounding box ───────────────────
            all_pts = [l_shoulder, r_shoulder, l_hip, r_hip]
            xs = [p[0] for p in all_pts if p[2] >= MIN_KP_CONF and p[0] > 0]
            ys = [p[1] for p in all_pts if p[2] >= MIN_KP_CONF and p[1] > 0]

            if not xs or not ys:
                continue

            pad  = 40
            bx1  = max(0, int(min(xs)) - pad)
            by1  = max(0, int(min(ys)) - pad)
            bx2  = min(w, int(max(xs)) + pad)
            by2  = min(h, int(max(ys)) + pad)
            body_h = max(by2 - by1, 1)
            box_area = (bx2-bx1) * (by2-by1)

            # ── STEP 5: size check ────────────────────────────────────
            if box_area / frame_area < MIN_PERSON_AREA_RATIO:
                continue

            # ── STEP 6: cross-check with confirmed person boxes ───────
            # pose skeleton must overlap with a confirmed object-detected person
            pose_center = ((bx1+bx2)//2, (by1+by2)//2)
            overlaps = False
            for (cx1, cy1, cx2, cy2, _) in confirmed_persons:
                if cx1 <= pose_center[0] <= cx2 and cy1 <= pose_center[1] <= cy2:
                    overlaps = True
                    break
            if not overlaps:
                continue

            # ── STEP 7: phone-call signal analysis ────────────────────
            signals = []

            for wrist, elbow, shoulder, ear in [
                (l_wrist, l_elbow, l_shoulder, l_ear),
                (r_wrist, r_elbow, r_shoulder, r_ear),
            ]:
                if wrist[2] < MIN_KP_CONF:
                    continue

                # Signal 1: wrist near ear (primary signal)
                if ear[2] >= MIN_KP_CONF:
                    d = _dist(wrist[:2], ear[:2])
                    norm_d = d / body_h
                    if norm_d < WRIST_EAR_THRESHOLD:
                        signals.append(0.65)

                # Signal 2: wrist near nose (top-down cameras)
                if nose[2] >= MIN_KP_CONF:
                    d2 = _dist(wrist[:2], nose[:2])
                    norm_d2 = d2 / body_h
                    if norm_d2 < WRIST_EAR_THRESHOLD * 1.3:
                        signals.append(0.50)

                # Signal 3: elbow bent at phone-call angle
                if elbow[2] >= MIN_KP_CONF and shoulder[2] >= MIN_KP_CONF:
                    ang = _angle(shoulder[:2], elbow[:2], wrist[:2])
                    if 35 < ang < 130:
                        signals.append(0.30)

                # Signal 4: wrist raised above/near shoulder
                if shoulder[2] >= MIN_KP_CONF:
                    if wrist[1] <= shoulder[1] + body_h * 0.12:
                        signals.append(0.25)

            # ── STEP 8: combined confidence ───────────────────────────
            if signals:
                combined = min(sum(signals), 1.0)
                if combined > best_conf:
                    best_conf = combined
                    best_box  = (bx1, by1, bx2, by2)

        confidence = best_conf
        phone_call = confidence >= 0.65
        person_box = best_box

        # ── draw skeleton ─────────────────────────────────────────────
        ann = pose_results[0].plot(
            conf=False, labels=False, boxes=False,
            kpt_radius=4, kpt_line=True,
            img=frame.copy()
        )
        frame[:] = ann

        # person box
        if person_box:
            box_color = RED if phone_call else GREEN
            x1, y1, x2, y2 = person_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # confidence label
        if confidence > 0.1:
            label  = f"Phone posture: {int(confidence*100)}%"
            lcolor = RED if phone_call else YELLOW
            cv2.putText(frame, label, (10, h-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, lcolor, 2, cv2.LINE_AA)

        return frame, phone_call, confidence, person_box