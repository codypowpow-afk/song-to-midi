"""Simple stereo playback of numpy buffers through sounddevice (PortAudio)."""
import threading

import numpy as np


class Player:
    def __init__(self, sr=44100):
        self.sr = sr
        self._buf = None  # (n, 2) float32
        self._pos = 0
        self._stream = None
        self._lock = threading.Lock()
        self.playing = False

    def load(self, buf, keep_position=True):
        with self._lock:
            pos = self._pos if keep_position else 0
            self._buf = np.ascontiguousarray(buf, dtype=np.float32)
            self._pos = min(pos, len(self._buf))

    @property
    def duration(self):
        return 0.0 if self._buf is None else len(self._buf) / self.sr

    @property
    def position(self):
        return self._pos / self.sr

    def seek(self, seconds):
        with self._lock:
            if self._buf is not None:
                self._pos = int(np.clip(seconds * self.sr, 0, len(self._buf)))

    def _callback(self, outdata, frames, time, status):
        with self._lock:
            if self._buf is None:
                outdata[:] = 0
                return
            end = min(self._pos + frames, len(self._buf))
            n = end - self._pos
            outdata[:n] = self._buf[self._pos:end]
            outdata[n:] = 0
            self._pos = end
            if n < frames:
                self.playing = False

    def play(self):
        import sounddevice as sd
        if self._buf is None:
            return
        if self._pos >= len(self._buf):
            self._pos = 0
        if self._stream is None:
            self._stream = sd.OutputStream(samplerate=self.sr, channels=2, dtype="float32",
                                           callback=self._callback, blocksize=1024)
        self.playing = True
        if not self._stream.active:
            self._stream.start()

    def pause(self):
        self.playing = False
        if self._stream is not None and self._stream.active:
            self._stream.stop()

    def stop(self):
        self.pause()
        self._pos = 0

    def close(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
