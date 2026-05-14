import time
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PHONE_CALL_DURATION_THRESHOLD, AI_PROCESS_INTERVAL


class ViolationEngine:
    """
    Tracks duration of suspicious posture per camera.
    Triggers violation only after sustained detection.

    Anti-false-positive logic:
    - Requires continuous detection for PHONE_CALL_DURATION_THRESHOLD seconds
    - Resets timer if posture breaks even once
    - Cooldown after violation so same event is not double-logged
    """

    COOLDOWN_SECONDS = 30   # don't re-trigger same violation for 30s

    def __init__(self, cam_id, cam_name):
        self.cam_id   = cam_id
        self.cam_name = cam_name

        self._phone_start     = None   # time when phone posture started
        self._duration        = 0.0
        self._last_check      = 0.0
        self._last_violation  = 0.0    # timestamp of last triggered violation
        self._violation_active = False

    def update(self, phone_detected, confidence):
        """
        Call this every AI frame.

        Returns:
            should_trigger : bool — True if violation should be recorded now
            duration       : float — how long posture has been held
        """
        now = time.time()

        # enforce AI process interval
        if now - self._last_check < AI_PROCESS_INTERVAL:
            return False, self._duration

        self._last_check = now

        if phone_detected and confidence >= 0.6:
            if self._phone_start is None:
                self._phone_start = now

            self._duration = now - self._phone_start

            # check if threshold crossed and cooldown passed
            cooldown_ok  = (now - self._last_violation) > self.COOLDOWN_SECONDS
            threshold_ok = self._duration >= PHONE_CALL_DURATION_THRESHOLD

            if threshold_ok and cooldown_ok and not self._violation_active:
                self._violation_active = True
                self._last_violation   = now
                return True, self._duration

        else:
            # posture broken — reset
            self._phone_start      = None
            self._duration         = 0.0
            self._violation_active = False

        return False, self._duration

    def get_duration(self):
        return self._duration

    def reset(self):
        self._phone_start      = None
        self._duration         = 0.0
        self._violation_active = False