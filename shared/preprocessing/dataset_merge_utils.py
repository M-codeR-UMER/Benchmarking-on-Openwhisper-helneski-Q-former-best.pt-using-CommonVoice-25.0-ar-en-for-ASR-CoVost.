import pandas as pd
import os

def merge_cv_covost(cv_path, covost_path, clip_durations_path):
    # Load CoVoST2 (Ar-En)
    df_covost = pd.read_csv(covost_path, sep='\t')
    
    # Load Common Voice validated
    # Use low_memory=False to avoid DtypeWarning
    df_cv = pd.read_csv(cv_path, sep='\t', low_memory=False)
    
    # Load clip durations
    # The file has a header: clip    duration[ms]
    df_durations = pd.read_csv(clip_durations_path, sep='\t')
    df_durations.columns = ['path', 'duration_ms']
    
    # Ensure duration_ms is numeric
    df_durations['duration_ms'] = pd.to_numeric(df_durations['duration_ms'], errors='coerce')
    
    # Merge
    merged = pd.merge(df_covost, df_cv[['path', 'sentence']], on='path', how='inner')
    merged = pd.merge(merged, df_durations, on='path', how='left')
    
    # Convert duration to seconds
    merged['duration_sec'] = merged['duration_ms'] / 1000.0
    
    return merged
