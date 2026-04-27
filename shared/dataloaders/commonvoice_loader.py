import pandas as pd
import os
from pathlib import Path

class CommonVoiceLoader:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.ar_path = self.base_path / "ar"
        self.clips_dir = self.ar_path / "clips"
        
    def load_test_split(self):
        test_tsv = self.ar_path / "test.tsv"
        df = pd.read_csv(test_tsv, sep='\t')
        # Sort to ensure deterministic head() across models
        df = df.sort_values('path')
        # Add full path column
        df['full_path'] = df['path'].apply(lambda x: str(self.clips_dir / x))
        return df

    def load_validated_split(self):
        tsv = self.ar_path / "validated.tsv"
        df = pd.read_csv(tsv, sep='\t')
        df['full_path'] = df['path'].apply(lambda x: str(self.clips_dir / x))
        return df
