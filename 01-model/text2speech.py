from chatterbox.tts_turbo import ChatterboxTurboTTS
from pathlib import Path
import sounddevice as sd
import warnings

warnings.filterwarnings("ignore")

root_dir = Path(__file__).resolve().parent.parent


#Load Model
tts_model = ChatterboxTurboTTS.from_local(str(root_dir/"models"/"chatterbot-turbo"), device="cpu")

def speak(text:str):

    wav_tensor = tts_model.generate(text)

    audio = wav_tensor.squeeze().cpu().numpy()

    sd.play(audio, tts_model.sr)
    sd.wait()


# dummy_text = (
#     "[sigh] Honestly, getting local voice models running takes some patience... "
#     "[chuckle] but hearing it finally speak makes it totally worth it!"
# )
# speak(dummy_text)


