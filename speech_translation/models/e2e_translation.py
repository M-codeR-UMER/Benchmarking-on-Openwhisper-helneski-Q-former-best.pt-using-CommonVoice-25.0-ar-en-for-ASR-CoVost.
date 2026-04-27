from faster_whisper import WhisperModel
import torch

class E2ETranslation:
    """Direct Speech -> English Translation using Whisper's translate mode."""
    def __init__(self, model_size="large-v3"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = WhisperModel(model_size, device=self.device, compute_type="float16")

    def translate(self, audio_path):
        # task="translate" tells Whisper to output English translation
        segments, info = self.model.transcribe(audio_path, task="translate", language="ar")
        text = " ".join([segment.text for segment in segments])
        return text.strip()
