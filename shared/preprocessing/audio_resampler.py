import os
import subprocess
from pathlib import Path

class AudioResampler:
    """Standardizes audio to 16kHz mono float32 wav for benchmarking consistency."""
    
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr

    def resample(self, input_path, output_path):
        """Uses ffmpeg to resample and convert audio."""
        command = [
            'ffmpeg', '-y', '-i', str(input_path),
            '-ar', str(self.target_sr),
            '-ac', '1',
            '-f', 'wav',
            str(output_path)
        ]
        try:
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error resampling {input_path}: {e}")
            return False
