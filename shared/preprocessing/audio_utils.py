import torchaudio
import torchaudio.transforms as T
import torch

def load_and_resample(audio_path, target_sr=16000):
    waveform, sample_rate = torchaudio.load(audio_path)
    
    # Convert to mono if multi-channel
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # Resample if necessary
    if sample_rate != target_sr:
        resampler = T.Resample(sample_rate, target_sr)
        waveform = resampler(waveform)
        
    return waveform, target_sr

def get_duration(audio_path):
    info = torchaudio.info(audio_path)
    return info.num_frames / info.sample_rate
