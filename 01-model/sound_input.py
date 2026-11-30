"""Record one utterance from the default microphone using Silero VAD."""

from collections import deque
import queue
import time

import numpy as np
import sounddevice as sd
import torch
from silero_vad import load_silero_vad


SAMPLE_RATE = 16_000
# Silero accepts 512-sample frames at 16 kHz (32 ms).
FRAME_SIZE = 512
VAD_THRESHOLD = 0.5
SILENCE_DURATION = 0.8
PRE_SPEECH_DURATION = 0.3

_vad_model = load_silero_vad()


def listening(
    silence_duration: float = SILENCE_DURATION,
    threshold: float = VAD_THRESHOLD,
    pre_speech_duration: float = PRE_SPEECH_DURATION,
    start_timeout: float | None = None,
) -> np.ndarray:
    """Listen until speech ends and return mono float32 audio at 16 kHz.

    ``start_timeout`` optionally limits how long to wait for the first speech
    frame; ``None`` keeps listening until speech starts. The returned array is
    one-dimensional and suitable for passing directly to Faster Whisper.
    """
    if silence_duration <= 0 or pre_speech_duration < 0:
        raise ValueError("silence_duration must be positive and pre_speech_duration non-negative")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    audio_queue: queue.Queue[np.ndarray] = queue.Queue()
    pre_speech_frames = deque(maxlen=max(1, round(pre_speech_duration * SAMPLE_RATE / FRAME_SIZE)))

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"Audio input status: {status}")
        # Copy out of PortAudio's reusable callback buffer.
        audio_queue.put(indata[:, 0].copy())

    recorded_frames: list[np.ndarray] = []
    speech_started = False
    silent_frames = 0
    wait_started = time.monotonic()

    print("Listening for speech...")
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SIZE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
    ):
        while True:
            if start_timeout is None:
                frame = audio_queue.get()
            else:
                remaining = start_timeout - (time.monotonic() - wait_started)
                if remaining <= 0:
                    break
                try:
                    frame = audio_queue.get(timeout=remaining)
                except queue.Empty:
                    break

            # Silero expects a 1-D float tensor containing exactly 512 samples.
            frame = np.asarray(frame, dtype=np.float32).reshape(-1)
            probability = _vad_model(torch.from_numpy(frame), SAMPLE_RATE).item()
            is_speech = probability >= threshold

            if not speech_started:
                pre_speech_frames.append(frame)
                if is_speech:
                    speech_started = True
                    recorded_frames.extend(pre_speech_frames)
                    print("Speech detected.")
            else:
                recorded_frames.append(frame)
                silent_frames = 0 if is_speech else silent_frames + 1
                if silent_frames * FRAME_SIZE / SAMPLE_RATE >= silence_duration:
                    break


    if not recorded_frames:
        return np.empty(0, dtype=np.float32)

    # Frames have already been copied from the input stream and are mono.
    return np.concatenate(recorded_frames).astype(np.float32, copy=False)


if __name__ == "__main__":
    audio = listening()
    print(f"Captured {audio.size / SAMPLE_RATE:.2f}s of audio ({audio.shape}, {audio.dtype}).")
