"""Resilient RTSP reader.

Runs in a background thread and always keeps only the *latest* frame, so a
slow consumer (inference) never falls behind the live feed. Reconnects
automatically with backoff if the stream drops.
"""

import logging
import os
import threading
import time

import cv2

log = logging.getLogger(__name__)

# Force TCP transport: much more reliable than UDP for Reolink cameras.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class RtspReader(threading.Thread):
    def __init__(self, url: str):
        super().__init__(daemon=True, name="rtsp-reader")
        self._url = url
        self._lock = threading.Condition()
        self._frame = None
        self._frame_id = 0
        self._stop = threading.Event()
        self.connected = False
        self.last_frame_time = 0.0

    def run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                log.warning("RTSP connect failed, retrying in %.0fs", backoff)
                self.connected = False
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            log.info("RTSP connected")
            self.connected = True
            backoff = 1.0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    log.warning("RTSP read failed, reconnecting")
                    break
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                    self.last_frame_time = time.time()
                    self._lock.notify_all()
            cap.release()
            self.connected = False

    def get_frame(self, last_id: int, timeout: float = 5.0):
        """Block until a frame newer than last_id arrives.

        Returns (frame, frame_id) or (None, last_id) on timeout.
        """
        with self._lock:
            if self._frame_id == last_id:
                self._lock.wait(timeout)
            if self._frame_id == last_id or self._frame is None:
                return None, last_id
            return self._frame, self._frame_id

    def peek(self):
        """Return a copy of the latest frame, or None if not ready."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def stop(self) -> None:
        self._stop.set()
