import os
import argparse
import subprocess
import json
import glob
import pandas as pd
import time
from shared.reporting.summary_generator import generate_canonical_summary, generate_markdown_report
from shared.plotting_utils import plot_benchmark_results

def run_command(cmd):
    print(f"Running: {cmd}")
    env = os.environ.copy()
    env["HF_TOKEN"] = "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"
    env["PYTHONPATH"] = f"{env.get('PYTHONPATH', '')}:{os.getcwd()}"
    subprocess.run(cmd, shell=True, check=True, env=env)

def main():
    parser = argparse.ArgumentParser(description="Chunked Arabic ASR/AST Benchmarking Suite")
    parser.add_argument("--chunk-id", type=str, help="ID for this chunk (e.g. chunk_0001)")
    parser.add_argument("--start", type=int, help="Start index for this chunk")
    parser.add_argument("--end", type=int, help="End index for this chunk")
    parser.add_argument("--limit", type=int, default=None, help="Global limit (if not using chunks)")
    parser.add_argument("--run_name", type=str, default="run_full_benchmarks", help="Base directory for the run")
    parser.add_argument("--resume", action="store_true", help="Resume from tracker")
    args = parser.parse_args()

    base_dir = os.path.join("reports", args.run_name)
    os.makedirs(base_dir, exist_ok=True)
    tracker_path = os.path.join(base_dir, "progress_tracker.json")

    # Load or init tracker
    if os.path.exists(tracker_path):
        with open(tracker_path, 'r') as f:
            tracker = json.load(f)
    else:
        tracker = {"completed_chunks": [], "status": "initialized"}

    if args.chunk_id:
        if args.resume and args.chunk_id in tracker["completed_chunks"]:
            print(f"Chunk {args.chunk_id} already completed. Skipping.")
            return

        run_id = args.chunk_id
        run_dir = os.path.join(base_dir, run_id)
        asr_log_dir = os.path.join(run_dir, "asr_logs")
        ast_log_dir = os.path.join(run_dir, "ast_logs")
        os.makedirs(asr_log_dir, exist_ok=True)
        os.makedirs(ast_log_dir, exist_ok=True)

        print(f"\n=== EXECUTING CHUNK: {run_id} [{args.start}:{args.end}] ===")
        start_time = time.time()

        # Run ASR
        run_command(f"python asr/evaluate_asr.py --start {args.start} --end {args.end} --log_dir {asr_log_dir}")
        # Run AST
        run_command(f"python speech_translation/evaluate_ast.py --start {args.start} --end {args.end} --log_dir {ast_log_dir}")

        # Generate Chunk Summary
        summary = generate_canonical_summary(
            os.path.join(asr_log_dir, "*.jsonl"),
            os.path.join(ast_log_dir, "*.jsonl"),
            run_dir
        )
        
        runtime = (time.time() - start_time) / 60
        chunk_metadata = {
            "chunk_id": args.chunk_id,
            "start": args.start,
            "end": args.end,
            "runtime_minutes": runtime,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(os.path.join(run_dir, "chunk_metadata.json"), 'w') as f:
            json.dump(chunk_metadata, f, indent=4)

        # Update Tracker
        tracker["completed_chunks"].append(args.chunk_id)
        tracker["status"] = "running"
        with open(tracker_path, 'w') as f:
            json.dump(tracker, f, indent=4)
        
        print(f"Chunk {args.chunk_id} completed in {runtime:.2f} mins.")

    else:
        # Fallback to standard non-chunked run if limit provided
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{args.limit}_{timestamp}" if args.limit else "manual_run"
        run_dir = os.path.join(base_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)
        
        run_command(f"python asr/evaluate_asr.py --limit {args.limit} --log_dir {os.path.join(run_dir, 'asr_logs')}")
        run_command(f"python speech_translation/evaluate_ast.py --limit {args.limit} --log_dir {os.path.join(run_dir, 'ast_logs')}")
        
        summary = generate_canonical_summary(
            os.path.join(run_dir, "asr_logs", "*.jsonl"),
            os.path.join(run_dir, "ast_logs", "*.jsonl"),
            run_dir
        )
        generate_markdown_report(summary, os.path.join(run_dir, "report.md"))
        plot_benchmark_results(summary, os.path.join(run_dir, "plots"))

if __name__ == "__main__":
    main()
