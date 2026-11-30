import torch
import sounddevice as sd
from silero_vad import load_silero_vad
import queue
from collections import deque
import numpy as np

print("Loading silero vad...")
vad_model = load_silero_vad(onnx=True)

#Audio Configs
SAMPLE_RATE = 16000
VAD_THRESHOLD = 0.5
SILENCE_DURATION = 2.0
FRAME_SIZE = 512
PRE_BUFFER_CHUNK = 10

#Listening Function
def listening()-> np.ndarray:

    audio_queue = queue.Queue()
    pre_buffer = deque(maxlen=PRE_BUFFER_CHUNK)
    recorded_chunks = []
    is_speaking = False
    silent_chunks = 0
    max_silent_chunks = int((SAMPLE_RATE*SILENCE_DURATION)/FRAME_SIZE)

    def callback(indata, frames, time, status):
        audio_queue.put(indata.copy())

    vad_model.reset_states()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=FRAME_SIZE,
        callback=callback
    ):
        while True:
            chunk = audio_queue.get()
            speech_probability = vad_model(torch.from_numpy(chunk.flatten()), SAMPLE_RATE).item()

            if speech_probability > VAD_THRESHOLD:
                if not is_speaking:
                    print("LISTENING TO SPEECH.............")
                    is_speaking = True
                    recorded_chunks.extend(pre_buffer)
                    pre_buffer.clear()

                silent_chunks = 0
                recorded_chunks.append(chunk)

            elif is_speaking:
                recorded_chunks.append(chunk)
                silent_chunks += 1
                if silent_chunks >= max_silent_chunks:
                    print("SPEECH ENDED..........")
                    break
            else:
                pre_buffer.append(chunk)

    return np.concatenate(recorded_chunks, axis=0).flatten()

if __name__ == "__main__":
    audio = listening()
