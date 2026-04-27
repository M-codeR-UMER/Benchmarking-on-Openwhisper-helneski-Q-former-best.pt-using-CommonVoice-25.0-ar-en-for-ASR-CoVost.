import os
import sys
import torch
import numpy as np

# Use local copies of adapter files
from adapter_config import Stage2Config
from arabic_qformer import ArabicQFormerStage2

class AdapterModel:
    def __init__(self, checkpoint_path="best.pt"):
        self.config = Stage2Config()
        self.model = ArabicQFormerStage2(self.config)
        self.model.load_checkpoint(checkpoint_path)
        self.model.eval()
        self.device = self.model.device

    def transcribe(self, audio_path):
        import torchaudio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import torchaudio.transforms as T
            resampler = T.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        # Ensure mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # [1, T]
        with torch.no_grad():
            transcripts = self.model.generate(waveform.to(self.device), max_new_tokens=128)
            
        return transcripts[0].strip()
