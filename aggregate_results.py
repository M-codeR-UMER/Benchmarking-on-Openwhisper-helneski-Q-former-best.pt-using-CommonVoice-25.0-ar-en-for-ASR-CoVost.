import os
import json
import glob
import pandas as pd
from shared.reporting.summary_generator import generate_markdown_report
from shared.plotting_utils import plot_benchmark_results

def aggregate_weighted(summaries):
    final_summary = {"asr": {}, "ast": {}}
    
    # Process ASR
    models = set()
    for s in summaries:
        models.update(s["asr"].keys())
        
    for model in models:
        total_samples = 0
        weighted_wer = 0
        weighted_cer = 0
        weighted_sim = 0
        weighted_lat = 0
        total_empty = 0
        
        for s in summaries:
            if model in s["asr"]:
                data = s["asr"][model]
                n = data["samples"]
                total_samples += n
                weighted_wer += data["wer"] * n
                weighted_cer += data["cer"] * n
                weighted_sim += data["semantic_similarity"] * n
                weighted_lat += data["latency_ms"] * n
                total_empty += data["empty_preds"]
        
        if total_samples > 0:
            final_summary["asr"][model] = {
                "model": model,
                "samples": total_samples,
                "wer": weighted_wer / total_samples,
                "wer_sd": 0.0, # Approximate or recompute if needed
                "cer": weighted_cer / total_samples,
                "semantic_similarity": weighted_sim / total_samples,
                "latency_ms": weighted_lat / total_samples,
                "empty_preds": total_empty
            }

    # Process AST
    modes = set()
    for s in summaries:
        modes.update(s["ast"].keys())
        
    for mode in modes:
        total_samples = 0
        weighted_bleu = 0
        weighted_sim = 0
        weighted_lat = 0
        total_empty = 0
        
        for s in summaries:
            if mode in s["ast"]:
                data = s["ast"][mode]
                n = data["samples"]
                total_samples += n
                weighted_bleu += data["bleu"] * n
                weighted_sim += data["semantic_similarity"] * n
                weighted_lat += data["latency_ms"] * n
                total_empty += data["empty_preds"]
                
        if total_samples > 0:
            final_summary["ast"][mode] = {
                "mode": mode,
                "samples": total_samples,
                "bleu": weighted_bleu / total_samples,
                "bleu_sd": 0.0,
                "semantic_similarity": weighted_sim / total_samples,
                "latency_ms": weighted_lat / total_samples,
                "empty_preds": total_empty
            }
            
    return final_summary

def main():
    run_dir = "reports/run_full_benchmarks"
    chunk_summaries = glob.glob(os.path.join(run_dir, "chunk_*/benchmark_summary.json"))
    
    summaries = []
    for f in chunk_summaries:
        with open(f, 'r') as j:
            summaries.append(json.load(j))
            
    if not summaries:
        print("No chunk summaries found.")
        return
        
    final_summary = aggregate_weighted(summaries)
    
    # Save aggregated
    agg_dir = os.path.join(run_dir, "aggregated")
    os.makedirs(agg_dir, exist_ok=True)
    
    with open(os.path.join(agg_dir, "benchmark_summary.json"), 'w') as f:
        json.dump(final_summary, f, indent=4)
        
    generate_markdown_report(final_summary, os.path.join(agg_dir, "report.md"))
    plot_benchmark_results(final_summary, os.path.join(agg_dir, "plots"))
    
    print(f"Aggregation complete. Final report in {agg_dir}/report.md")

if __name__ == "__main__":
    main()
