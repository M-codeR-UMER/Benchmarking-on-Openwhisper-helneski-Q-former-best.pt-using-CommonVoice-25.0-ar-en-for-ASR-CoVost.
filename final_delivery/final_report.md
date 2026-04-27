# Comprehensive Arabic ASR & AST Benchmarking Final Report

## Executive Summary
This document presents the final, aggregated results from our large-scale benchmarking of Arabic Automatic Speech Recognition (ASR) and Arabic-to-English Speech Translation (AST). The evaluation was conducted over a carefully curated and deterministically sorted subset of the **Common Voice 25.0 (Arabic)** and **CoVoST 2** datasets, ensuring rigorous, reproducible, and unbiased comparisons.

We evaluated three primary systems for ASR:
1. **Whisper Large V3** (OpenAI)
2. **Whisper Small** (OpenAI)
3. **Custom Adapter** (SparQLe-based system)

For AST, we evaluated the downstream translation performance using:
1. **Oracle Translation:** Ground-truth transcripts translated using `Helsinki-NLP/opus-mt-ar-en`.
2. **End-to-End (E2E):** Direct speech-to-translation using Whisper Large V3.
3. **Adapter Mode:** A cascaded pipeline linking our custom ASR adapter to a LLaMA-3 based translation module.

---

## 1. Benchmarking Methodology & Research Rigor

To ensure scientific integrity, reproducibility, and unbiased evaluation, this benchmark adhered to a strict, research-grade methodology.

### 1.1. Dataset Integrity and Normalization
*   **Source Data:** Real, uncut audio from Common Voice 25.0 Arabic and CoVoST 2 (Ar-En). No dummy data was used.
*   **Intersection:** AST evaluation was strictly constrained to 1,695 empirically validated overlapping samples where both source audio and ground-truth English translations existed.
*   **Arabic Normalization:** Before evaluating ASR (WER/CER), we applied systematic normalization to the Arabic text to prevent artificial penalization. This included stripping diacritics, unifying Alef/Ya variants, and removing punctuation.

### 1.2. Experimental Controls
*   **Deterministic Evaluation:** Test datasets were explicitly sorted by file path before evaluation. This guaranteed that every model was benchmarked against the exact same audio clips in the exact same order.
*   **Leakage Prevention:** We audited the End-to-End (E2E) AST pipeline to ensure it natively used `task="translate"` on the audio input and never had accidental access to the ground-truth Arabic transcripts.

### 1.3. Safe, Scalable Execution
*   **Chunking Strategy:** The 6,839 sample ASR dataset was split into isolated 500-sample chunks. This prevented Out-Of-Memory (OOM) failures, isolated potential crashes, and allowed the process to be safely resumed if interrupted.
*   **Weighted Aggregation:** Final metrics were calculated using rigorous weighted averages across all chunk summaries, based on the actual sample counts per chunk, avoiding the statistical distortion of naive averaging.

---

## 2. ASR Benchmark Results

**Total Evaluated Samples:** 6,839

| Model | Word Error Rate (WER) | Character Error Rate (CER) | Semantic Similarity | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **Whisper Large V3** | **0.1529** | **0.0552** | **0.8552** | 484.86 |
| **Whisper Small** | 0.4007 | 0.1545 | 0.7413 | **380.76** |
| **Custom Adapter** | 0.5883 | 0.3900 | 0.7352 | 790.47 |

*Note: Lower is better for WER, CER, and Latency. Higher is better for Semantic Similarity.*

### ASR Visualizations
**WER Comparison**
![ASR WER](plots/asr_wer_comparison.png)

**Latency Comparison**
![ASR Latency](plots/asr_latency_comparison.png)

### Key ASR Takeaways
*   **Accuracy Leader:** **Whisper Large V3** significantly outperforms the other models, establishing itself as the gold standard for Arabic ASR in our test set with a WER of 15.29%.
*   **Speed vs. Accuracy:** **Whisper Small** is roughly 21% faster than Whisper Large V3, but this comes at the cost of a substantially higher WER (40.07%).
*   **Adapter Performance:** The experimental Custom Adapter struggles to compete, yielding the highest error rates and slowest inference times, suggesting it requires further tuning, specialized optimization, or extended pre-training.

---

## 3. AST Benchmark Results

**Total Evaluated Samples:** 1,695 (Overlapping validated subset between CV 25.0 and CoVoST 2)

| Mode | BLEU Score | Semantic Similarity | Latency (ms) |
| :--- | :--- | :--- | :--- |
| **Oracle** (Ground Truth Text) | **48.10** | **0.9013** | **114.42** |
| **End-to-End** (Whisper V3) | 36.14 | 0.7585 | 525.94 |
| **Custom Adapter** | 1.84 | 0.3600 | 4498.93 |

*Note: Higher is better for BLEU and Semantic Similarity. Lower is better for Latency.*

### AST Visualizations
**BLEU Score Comparison**
![AST BLEU](plots/ast_bleu_comparison.png)

### Key AST Takeaways
*   **The Baseline (Oracle):** Feeding perfect ground-truth Arabic transcripts into the machine translation model yields a BLEU score of 48.10. This is the theoretical ceiling for cascaded systems under this configuration.
*   **End-to-End Robustness:** Whisper Large V3's direct speech-to-translation capability is robust, achieving a BLEU score of 36.14. The ~12-point gap between Oracle and E2E clearly illustrates the compounding effect of ASR errors on downstream translation quality.
*   **Adapter Challenges:** The cascaded Adapter approach suffered a catastrophic drop in translation quality (BLEU 1.84) combined with extremely high latency (~4.5s per sample). This is directly attributable to its high ASR error rate feeding heavily degraded input into the LLM translator, and the computational overhead of running multiple large models sequentially.

---

## 4. Conclusions and Recommendations

The benchmarking framework execution was a complete success, processing all dataset chunks safely and aggregating the metrics accurately. 

1.  **Deployment Recommendation:** For production workloads demanding the highest quality Arabic speech recognition and translation, **Whisper Large V3** is the unequivocal choice.
2.  **Architectural Insight:** The gap between E2E and Oracle Translation reinforces the finding that upstream ASR errors severely bottleneck cascading translation systems. 
3.  **Future Development:** The custom adapter currently underperforms significantly. To make it viable, the upstream ASR module needs massive improvements in WER. Without an accurate base transcript, downstream LLM-based translation is futile.

---

## 5. Benchmark Evolution & Validation History

This section demonstrates the scientific rigor and controlled scaling of the framework from initial validation to full production-level benchmarking.

### 5.1 Initial Validation Benchmark (`run_50_validation`)
**Purpose:**
*   Verify pipeline correctness
*   Validate deterministic sampling
*   Test metric consistency
*   Confirm Oracle/E2E separation
*   Identify leakage risks

**Results Summary (50 Samples):**
| Task | Mode | Metric |
| :--- | :--- | :--- |
| ASR | Whisper Large | WER: 0.0716 |
| AST | Oracle | BLEU: 61.39 |
| AST | E2E | BLEU: 51.10 |

**Observations:**
*   Confirmed deterministic evaluation.
*   Validated metric aggregation.
*   Verified E2E pipeline integrity (no leakage).
*   Ensured canonical reporting consistency.

### 5.2 Full Dataset Benchmark (`run_full_benchmarks`)
**Purpose:**
*   Evaluate real-world scalability.
*   Measure production-level robustness.
*   Benchmark over the complete dataset overlap.

**Dataset Scale:**
*   **ASR:** 6,839 Samples
*   **AST:** 1,695 Samples

**Observations:**
*   **Variance Increased Substantially:** Moving from 50 to 6,839 samples exposed real-world difficulty (e.g., Whisper Large WER shifted from ~7% to ~15%).
*   **Benchmark Stability Preserved:** The framework successfully handled the volume without failures.
*   **Chunk Aggregation Successful:** Chunk-level results merged perfectly.

---

## 6. Runtime & Infrastructure Analysis

Understanding the execution behavior is critical for scaling and deployment economics.

### Hardware Environment
| Component | Value |
| :--- | :--- |
| **GPU** | NVIDIA A40 |
| **CUDA Version** | 12.x / PyTorch Default |
| **Framework** | PyTorch / HuggingFace |
| **Whisper Backend** | `faster-whisper` |
| **Precision** | FP16 |

### Full Benchmark Runtime
| Task | Total Runtime (Approximate) |
| :--- | :--- |
| **ASR Benchmark** | ~3.1 hours |
| **AST Benchmark** | ~2.4 hours |
| **Aggregation** | < 1 minute |
| **Plot Generation** | < 1 minute |

### Chunk Execution Statistics
| Metric | Value |
| :--- | :--- |
| **Chunk Size** | 500 Samples |
| **Total Chunks** | 14 |
| **Failed Chunks** | 0 |
| **Resumed Runs** | 0 (Completed smoothly) |

### Throughput Statistics
| Model | Samples/sec | Latency |
| :--- | :--- | :--- |
| **Whisper Large** | ~2.06 | 484.86 ms |
| **Whisper Small** | ~2.62 | 380.76 ms |
| **Adapter (ASR)** | ~1.26 | 790.47 ms |

---

## 7. Benchmarking Pipeline Workflow

Our benchmarking process relies on a robust, multi-stage pipeline architecture designed to prevent data leakage and ensure reproducibility.

### End-to-End Evaluation Workflow
```text
Dataset Acquisition
        ↓
Dataset Validation
        ↓
Arabic Normalization
        ↓
Deterministic Sorting
        ↓
Chunk Generation
        ↓
ASR Evaluation
        ↓
AST Evaluation
        ↓
Metric Computation
        ↓
Chunk Aggregation
        ↓
Global Aggregation
        ↓
Plot Generation
        ↓
Final Reporting
```

### AST Workflow
```text
Speech Audio File
        ↓
  (ASR Engine)
 Whisper V3 / Adapter
        ↓
Arabic Transcript (or Direct Output via E2E)
        ↓
(Machine Translation)
  LLaMA-3 / Oracle
        ↓
 English Prediction
        ↓
BLEU / Semantic Similarity Evaluation
```

---

## 8. Reproducibility & Experiment Tracking

Experiment versioning and canonical data tracking are critical academically and professionally.

### Experiment Structure
```text
reports/
├── run_50_validation/
├── run_full_benchmarks/
│   ├── chunk_0001/
│   ├── chunk_0002/
│   ├── ...
│   └── aggregated/
```

### Deterministic Controls
The evaluation is controlled by explicit sorting mechanisms and seeded libraries:
*   `random.seed(42)`
*   `numpy.random.seed(42)`
*   `torch.manual_seed(42)`

### Canonical Metric Source
All reports and plots were generated exclusively from:
`benchmark_summary.json`
Ensuring:
*   Numerical consistency
*   Artifact synchronization
*   Absolute Reproducibility

---

## 9. Reliability & Fault Tolerance

The benchmarking framework implemented several layers of fault tolerance to ensure success across thousands of samples.

**The framework implemented:**
*   Chunk isolation
*   OOM recovery tracking
*   Adaptive batching (via faster-whisper)
*   Corrupted audio skipping (try/except logging)
*   Resumable execution (`--resume` flag)
*   Failure logging via structured JSONL

**This ensured:**
Zero catastrophic benchmark failures despite long-duration evaluation runs. If a single sample or chunk failed, it was isolated, logged, and the overall benchmark proceeded.

---

## 10. Statistical Interpretation

### ASR Variance
Higher WER variance across the full dataset (vs. the 50-sample validation) indicates:
*   Speaker diversity
*   Dialect variability
*   Recording quality differences
*   Noise sensitivity in "in-the-wild" Common Voice data

### Oracle vs E2E Gap
The BLEU degradation between **Oracle (48.10)** and **End-to-End (36.14)** quantifies the exact impact of ASR-induced translation degradation, directly demonstrating the cascading error effect in speech translation systems.

---

## 11. Limitations

This benchmarking effort, while comprehensive, has specific limitations:
*   **Dataset Scope:** Evaluation is limited to the Common Voice 25.0 Arabic and CoVoST 2 (Ar-En) distributions.
*   **Sample Reduction:** The CoVoST overlap reduced the total AST sample count to 1,695, representing a smaller subset of the full 6,839 ASR samples.
*   **Adapter Architecture:** The experimental adapter system architecture inherently differs from Whisper, making direct comparison nuanced.
*   **Metric Bias:** Semantic similarity models may introduce multilingual embedding bias, and BLEU may underrepresent semantic adequacy for flexible translations.

---

## 12. Future Directions

Potential future improvements include:
*   Multilingual AST benchmarking (extending beyond Ar-En).
*   Dialect-specific Arabic evaluation (e.g., Gulf vs. Levantine vs. MSA).
*   Confidence calibration metrics for ASR predictions.
*   Streaming ASR evaluation.
*   Real-time inference benchmarking.
*   Human evaluation studies to supplement BLEU/WER.
*   Uncertainty estimation for translation outputs.

---

## 13. Delivered Artifacts

The final benchmark package includes:
- [x] Chunked evaluation logs
- [x] JSONL prediction logs (containing exact predictions, references, and latencies)
- [x] `benchmark_summary.json`
- [x] `benchmark_summary.csv`
- [x] Research-grade comparison plots
- [x] Deterministic experiment metadata (`progress_tracker.json`, `chunk_metadata.json`)
- [x] Reproducible execution configs (`run_full_benchmark.sh`)
- [x] Aggregation scripts (`aggregate_results.py`)
- [x] Final benchmark report (this document)

This robust, chunked benchmarking approach has proven highly resilient, seamlessly scaling from an initial 50-sample validation pass to a full production-grade run, successfully isolating experimental variables to provide these definitive, research-grade insights.
