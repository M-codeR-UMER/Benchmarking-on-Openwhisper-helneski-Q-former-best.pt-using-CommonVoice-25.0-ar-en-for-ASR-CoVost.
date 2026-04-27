import os
import argparse
import time
import pandas as pd
from tqdm import tqdm
from speech_translation.models.oracle_translation import OracleTranslation
from speech_translation.models.e2e_translation import E2ETranslation
from speech_translation.models.adapter_translation import AdapterTranslation
from shared.dataloaders.covost_loader import CoVoSTLoader
from shared.metrics.bleu import BLEUMetric
from shared.metrics.semantic_similarity import SemanticSimilarityMetric
from shared.logging_utils import StructuredLogger, get_timestamp_id
from shared.gpu_utils import get_gpu_usage, clear_cuda_cache

def main():
    parser = argparse.ArgumentParser(description="Arabic AST Benchmarking")
    parser.add_argument("--modes", nargs="+", default=["oracle", "e2e", "adapter"], help="Evaluation tiers to run")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples for testing")
    parser.add_argument("--start", type=int, default=0, help="Start index for slicing")
    parser.add_argument("--end", type=int, default=None, help="End index for slicing")
    parser.add_argument("--log_dir", type=str, default="/workspace/benchmarking_plan/project/speech_translation/logs", help="Directory to save logs")
    args = parser.parse_args()

    # Paths
    cv_base = "/workspace/benchmarking_plan/project/datasets/extracted_data/cv-corpus-25.0-2026-03-09"
    covost_tsv = "/workspace/benchmarking_plan/project/dataset/covost_v2.ar_en.tsv"
    timestamp = get_timestamp_id()
    
    # Metrics
    bleu_metric = BLEUMetric()
    sim_metric = SemanticSimilarityMetric()

    # Load Data
    loader = CoVoSTLoader(cv_base, covost_tsv)
    df_test = loader.load_merged_test_data()
    
    # Slice Data
    if args.limit:
        df_test = df_test.head(args.limit)
    elif args.end is not None:
        df_test = df_test.iloc[args.start:args.end]
    elif args.start > 0:
        df_test = df_test.iloc[args.start:]

    print(f"Starting AST evaluation on {len(df_test)} samples (indices {args.start}:{args.end})...")

    for mode in args.modes:
        print(f"\nEvaluating mode: {mode}")
        
        if mode == "oracle":
            model = OracleTranslation()
        elif mode == "e2e":
            model = E2ETranslation()
        elif mode == "adapter":
            model = AdapterTranslation()
        else:
            continue
            
        log_path = os.path.join(args.log_dir, f"{timestamp}_{mode}.jsonl")
        logger = StructuredLogger(log_path)
        
        results = []
        
        for _, row in tqdm(df_test.iterrows(), total=len(df_test)):
            audio_path = row['full_path']
            reference_ar = row['sentence']
            reference_en = row['translation']
            
            try:
                start_time = time.time()
                
                if mode == "oracle":
                    prediction = model.translate(reference_ar)
                else:
                    prediction = model.translate(audio_path)
                    
                latency = (time.time() - start_time) * 1000 # ms
                
                bleu = bleu_metric.compute(reference_en, prediction)
                sim = sim_metric.compute(reference_en, prediction)
                
                gpu_info = get_gpu_usage()
                
                log_data = {
                    "sample_id": row.get('path', 'unknown'),
                    "audio_path": audio_path,
                    "mode": mode,
                    "reference_ar": reference_ar,
                    "reference_en": reference_en,
                    "prediction": prediction,
                    "bleu": bleu,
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
            avg_bleu = res_df['bleu'].mean()
            avg_sim = res_df['semantic_similarity'].mean()
            avg_lat = res_df['latency_ms'].mean()
            print(f"Results for {mode}: BLEU={avg_bleu:.4f}, Sim={avg_sim:.4f}, Latency={avg_lat:.2f}ms")

        # Cleanup
        del model
        clear_cuda_cache()

if __name__ == "__main__":
    main()
