from faster_whisper import WhisperModel
from pathlib import Path
import numpy as np
root_dir = Path(__file__).resolve().parent.parent

#Load the model  
stt_model = WhisperModel(str(root_dir / "models" / "faster-whisper-small"), device="cpu", compute_type="int8")

def transcribe(audio: np.ndarray, sample_rate: int = 16000) -> str:
    """
    Transcribes the given audio data using the Faster Whisper model.
    
    Args:
        audio (np.ndarray): The audio data to transcribe.
        sample_rate (int): The sample rate of the audio data. Default is 16000.
        
    Returns:
        str: The transcribed text.
    """
    segments, info = stt_model.transcribe(audio, beam_size=5)
    transcription = " ".join(segment.text for segment in segments)
    return transcription

