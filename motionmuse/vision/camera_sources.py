"""Platform camera adapters. Importing on Linux never imports Windows enumeration."""
import sys
import threading
import time
from pathlib import Path
import cv2 as cv
from motionmuse.timing import monotonic_s


def cameras(backend=None):
    if sys.platform == 'win32':
        from cv2_enumerate_cameras import enumerate_cameras
        backend = cv.CAP_DSHOW if backend is None else backend
        return [{'index': c.index, 'name': c.name, 'backend': c.backend} for c in enumerate_cameras(backend)]
    return [{'index': int(p.name[5:]), 'name': str(p), 'backend': cv.CAP_V4L2}
            for p in sorted(Path('/dev').glob('video[0-9]*')) if p.name[5:].isdigit()]


def open_camera(index, name, backend='auto', width=640, height=480, gstreamer=None, video=None):
    if video:
        choices = [(str(video), cv.CAP_ANY)]
    elif backend == 'gstreamer':
        if not gstreamer:
            raise ValueError('--gstreamer pipeline is required')
        choices = [(gstreamer, cv.CAP_GSTREAMER)]
    else:
        backends = {'auto': [cv.CAP_DSHOW, cv.CAP_MSMF] if sys.platform == 'win32' else [cv.CAP_V4L2],
                    'dshow': [cv.CAP_DSHOW], 'msmf': [cv.CAP_MSMF], 'v4l2': [cv.CAP_V4L2]}
        choices = []
        for api in backends[backend]:
            device = next((d for d in cameras(api) if d['name'] == name), None)
            choices.append((device['index'] if device else index, api))
    for source, api in choices:
        cap = cv.VideoCapture(source, api)
        if cap.isOpened():
            if not video:
                cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv.CAP_PROP_FPS, 30)
                cap.set(cv.CAP_PROP_BUFFERSIZE, 1)  # Best effort; support depends on driver.
            ok, first = cap.read()
            if ok and first is not None:
                return cap, first
        cap.release()  # Release before trying the next backend.
    raise RuntimeError(f'Cannot open camera/source {name}; check connection, backend and device ownership.')


class LatestFrameGrabber:
    """Drain live camera buffers on a daemon thread so perception always processes the newest frame."""
    def __init__(self, cap, initial_frame=None, initial_unix_s=None, initial_mono_s=None):
        self.cap = cap
        self._cond = threading.Condition()
        self._stop = False
        self._seq = 0
        self._read_seq = 0
        self._latest = None
        if initial_frame is not None:
            self._seq = 1
            self._latest = (True, initial_frame,
                            time.time() if initial_unix_s is None else initial_unix_s,
                            monotonic_s() if initial_mono_s is None else initial_mono_s)
        self._thread = threading.Thread(target=self._loop, name='camera-grabber', daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop:
            ok, frame = self.cap.read()
            captured, mono = time.time(), monotonic_s()
            with self._cond:
                if self._stop:
                    break
                self._seq += 1
                self._latest = (bool(ok and frame is not None), frame if ok else None, captured, mono)
                self._cond.notify_all()
            if not ok or frame is None:
                time.sleep(.05)

    def read(self, timeout=.5):
        with self._cond:
            if self._seq == self._read_seq and not self._stop:
                self._cond.wait(timeout=timeout)
            if self._latest is None or self._seq == self._read_seq:
                return False, None, time.time(), monotonic_s()
            self._read_seq = self._seq
            return self._latest

    def getBackendName(self):
        return self.cap.getBackendName()

    def release(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.cap.release()
