import os
import argparse
import time
import pandas as pd
from tqdm import tqdm
from asr.models.whisper_large import WhisperLargeV3
from asr.models.whisper_small import WhisperSmall
from asr.models.adapter_model import AdapterModel
from shared.dataloaders.commonvoice_loader import CommonVoiceLoader
from shared.metrics.wer import WERMetric
from shared.metrics.cer import CERMetric
from shared.metrics.semantic_similarity import SemanticSimilarityMetric
from shared.logging_utils import StructuredLogger, get_timestamp_id
from shared.gpu_utils import get_gpu_usage, clear_cuda_cache

def main():
    parser = argparse.ArgumentParser(description="Arabic ASR Benchmarking")
    parser.add_argument("--models", nargs="+", default=["whisper-large", "whisper-small", "adapter"], help="Models to evaluate")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples for testing")
    parser.add_argument("--start", type=int, default=0, help="Start index for slicing")
    parser.add_argument("--end", type=int, default=None, help="End index for slicing")
    parser.add_argument("--log_dir", type=str, default="/workspace/benchmarking_plan/project/asr/logs", help="Directory to save logs")
    args = parser.parse_args()

    # Paths
    cv_base = "/workspace/benchmarking_plan/project/datasets/extracted_data/cv-corpus-25.0-2026-03-09"
    timestamp = get_timestamp_id()
    
    # Init metrics
    wer_metric = WERMetric()
    cer_metric = CERMetric()
    sim_metric = SemanticSimilarityMetric()

    # Load Data
    loader = CommonVoiceLoader(cv_base)
    df_test = loader.load_test_split()
    
    # Slice Data
    if args.limit:
        df_test = df_test.head(args.limit)
    elif args.end is not None:
        df_test = df_test.iloc[args.start:args.end]
    elif args.start > 0:
        df_test = df_test.iloc[args.start:]

    print(f"Starting ASR evaluation on {len(df_test)} samples (indices {args.start}:{args.end})...")

    for model_name in args.models:
        print(f"\nEvaluating model: {model_name}")
        
        # Load Model
        if model_name == "whisper-large":
            model = WhisperLargeV3()
        elif model_name == "whisper-small":
            model = WhisperSmall()
        elif model_name == "adapter":
            model = AdapterModel()
        else:
            continue
            
        log_path = os.path.join(args.log_dir, f"{timestamp}_{model_name}.jsonl")
        logger = StructuredLogger(log_path)
        
        results = []
        
        for _, row in tqdm(df_test.iterrows(), total=len(df_test)):
            audio_path = row['full_path']
            reference = row['sentence']
            
            try:
                start_time = time.time()
                prediction = model.transcribe(audio_path)
                latency = (time.time() - start_time) * 1000 # ms
                
                wer = wer_metric.compute(reference, prediction)
                cer = cer_metric.compute(reference, prediction)
                sim = sim_metric.compute(reference, prediction)
                
                gpu_info = get_gpu_usage()
                
                log_data = {
                    "sample_id": row.get('path', 'unknown'),
                    "audio_path": audio_path,
                    "model_name": model_name,
                    "reference": reference,
                    "prediction": prediction,
                    "wer": wer,
                    "cer": cer,
                    "semantic_similarity": sim,
                    "latency_ms": latency,
                    "gpu_memory_mb": gpu_info["gpu_memory_mb"],
                    "status": "success"
                }
                logger.log_sample(log_data)
                results.append(log_data)
                
            except Exception as e:
                print(f"Error on {audio_path}: {e}")
                logger.log_sample({"audio_path": audio_path, "status": "failed", "error": str(e)})

        # Summary
        if results:
            res_df = pd.DataFrame(results)
            avg_wer = res_df['wer'].mean()
            avg_cer = res_df['cer'].mean()
            avg_sim = res_df['semantic_similarity'].mean()
            avg_lat = res_df['latency_ms'].mean()
            print(f"Results for {model_name}: WER={avg_wer:.4f}, CER={avg_cer:.4f}, Sim={avg_sim:.4f}, Latency={avg_lat:.2f}ms")

        # Cleanup
        del model
        clear_cuda_cache()

if __name__ == "__main__":
    main()
