import pandas as pd
import os
from pathlib import Path
from shared.preprocessing.dataset_merge_utils import merge_cv_covost

class CoVoSTLoader:
    def __init__(self, cv_base_path, covost_tsv_path):
        self.cv_base_path = Path(cv_base_path)
        self.ar_path = self.cv_base_path / "ar"
        self.clips_dir = self.ar_path / "clips"
        self.covost_tsv_path = covost_tsv_path
        self.clip_durations_path = self.ar_path / "clip_durations.tsv"
        
    def load_merged_test_data(self):
        # The merge_cv_covost merges all. We then filter for test split.
        cv_validated_path = self.ar_path / "validated.tsv"
        df = merge_cv_covost(cv_validated_path, self.covost_tsv_path, self.clip_durations_path)
        
        # Merge Integrity Check
        print(f"Merge Validation: Found {len(df)} overlapping samples between Common Voice and CoVoST2.")
        
        # Filter for test split as per CoVoST2
        df_test = df[df['split'] == 'test'].copy()
        
        # Sort for determinism
        df_test = df_test.sort_values('path')
        
        # Add full path
        df_test['full_path'] = df_test['path'].apply(lambda x: str(self.clips_dir / x))
        
        return df_test
