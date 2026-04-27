from faster_whisper import WhisperModel
import torch

class WhisperLargeV3:
    def __init__(self):
        self.model_size = "large-v3"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Run on GPU with FP16
        self.model = WhisperModel(self.model_size, device=self.device, compute_type="float16")

    def transcribe(self, audio_path):
        segments, info = self.model.transcribe(audio_path, beam_size=5, language="ar")
        text = " ".join([segment.text for segment in segments])
        return text.strip()
