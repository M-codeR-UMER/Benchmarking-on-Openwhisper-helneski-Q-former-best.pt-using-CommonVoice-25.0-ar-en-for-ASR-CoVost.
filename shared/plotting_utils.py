import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def plot_benchmark_results(summary, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. ASR WER Plot
    if summary.get("asr"):
        asr_df = pd.DataFrame(list(summary["asr"].values()))
        plt.figure(figsize=(10, 6))
        sns.barplot(x='model', y='wer', data=asr_df)
        plt.title('Arabic ASR Word Error Rate (WER)')
        plt.ylabel('WER (Lower is Better)')
        plt.savefig(os.path.join(output_dir, 'asr_wer_comparison.png'))
        plt.close()
        
        # ASR Latency Plot
        plt.figure(figsize=(10, 6))
        sns.barplot(x='model', y='latency_ms', data=asr_df)
        plt.title('Arabic ASR Latency')
        plt.ylabel('Latency (ms)')
        plt.savefig(os.path.join(output_dir, 'asr_latency_comparison.png'))
        plt.close()

    # 2. AST BLEU Plot
    if summary.get("ast"):
        ast_df = pd.DataFrame(list(summary["ast"].values()))
        plt.figure(figsize=(10, 6))
        sns.barplot(x='mode', y='bleu', data=ast_df)
        plt.title('Arabic-English AST BLEU Score')
        plt.ylabel('BLEU Score (Higher is Better)')
        plt.savefig(os.path.join(output_dir, 'ast_bleu_comparison.png'))
        plt.close()
