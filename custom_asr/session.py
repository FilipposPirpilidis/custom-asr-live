"""Bounded utterance buffer. Partials replace, finals append, endpoint ends a turn."""
import math
import numpy as np

class Session:
    FRAME_BYTES = 640  # 20ms, signed little-endian 16-bit, 16kHz mono
    MAX_SECONDS = 20

    def __init__(self, mode="auto", silence_ms=800, *, short_segments=False, finalize_on_pause=False):
        if mode not in ("auto", "manual"):
            raise ValueError("mode must be auto or manual")
        if type(silence_ms) is not int or not 300 <= silence_ms <= 3000:
            raise ValueError("silence_ms must be 300..3000")
        self.mode = mode
        self.silence_ms = silence_ms
        self.short_segments = short_segments
        self.finalize_on_pause = finalize_on_pause and mode == "manual"
        self.segment_limit_bytes = (12 if short_segments else self.MAX_SECONDS) * 32000
        self.awaiting_endpoint = False
        self.buffer = bytearray()
        self.pre_roll = bytearray()
        self.silence = 0
        self.samples = 0
        self.last_decode = 0
        self.decode_interval_samples = 8000
        self.segment_id = 0
        self.revision = 0
        self.previous = ""

    def feed(self, frame):
        if len(frame) != self.FRAME_BYTES:
            raise ValueError("audio frames must be 640 bytes (20ms PCM16, 16kHz mono)")
        self.samples += 320
        values = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768
        # Prototype energy endpointing, deliberately exposed for real-microphone calibration.
        voiced = math.sqrt(float(np.mean(values * values))) >= 0.008
        if not self.buffer and not voiced:
            self.pre_roll.extend(frame)
            self.pre_roll = self.pre_roll[-6400:]
            if self.awaiting_endpoint:
                self.silence += 20
                if self.silence >= self.silence_ms:
                    self.awaiting_endpoint = False
                    self.silence = 0
                    return "endpoint"
            return None
        if not self.buffer:
            self.buffer.extend(self.pre_roll)
            self.pre_roll.clear()
            self.awaiting_endpoint = False
        self.buffer.extend(frame)
        self.silence = 0 if voiced else self.silence + 20
        if self.mode == "auto" and self.silence >= self.silence_ms:
            return "silence"
        if len(self.buffer) >= self.segment_limit_bytes:
            return "segment_limit"
        # Try once per pause. An empty decode keeps the segment open.
        if self.finalize_on_pause and len(self.buffer) >= 4 * 32000 and self.silence == 360:
            return "speech_pause"
        if self.short_segments and len(self.buffer) >= 8 * 32000 and self.silence >= 240:
            return "segment_limit"
        if len(self.buffer) >= 16000 and self.samples - self.last_decode >= self.decode_interval_samples:
            return "partial"
        return None

    def snapshot(self):
        self.last_decode = self.samples
        return bytes(self.buffer)

    def event(self, text, final, reason):
        self.revision += 1
        event = dict(type="final" if final else "partial", segment_id=self.segment_id,
                     revision=self.revision, text=text, reason=reason,
                     audio_received_ms=self.samples // 16)
        self.previous = text
        if final:
            self.buffer.clear()
            self.pre_roll.clear()
            # A shorter display segment can end inside a pause. Still wait for
            # the full configured silence before ending an automatic turn.
            self.awaiting_endpoint = self.short_segments and self.mode == "auto" and reason == "segment_limit"
            if not self.awaiting_endpoint:
                self.silence = 0
            self.segment_id += 1
            self.previous = ""
        return event
