# Arabic ASR & AST Benchmarking Final Report

## Research Rigor Note
- **Determinism:** All models are evaluated on the exact same sorted samples from the test sets.
- **Normalization:** Arabic text normalization (diacritics, Alef/Ya variants, punctuation) is applied before WER/CER computation.
- **Canonical Source:** This report and accompanying plots are generated from `benchmark_summary.json` to ensure numeric consistency.

## ASR Results
| Model         |   Samples | Avg WER        |   Avg CER |   Avg Sim |   Avg Latency (ms) |   Empty Preds |
|:--------------|----------:|:---------------|----------:|----------:|-------------------:|--------------:|
| whisper-large |        50 | 0.0716 ± 0.133 |    0.0263 |    0.9574 |             464.19 |             0 |
| adapter       |        50 | 0.2860 ± 0.286 |    0.1069 |    0.7953 |             567.76 |             0 |
| whisper-small |        50 | 0.3821 ± 0.398 |    0.1353 |    0.8344 |             405.81 |             0 |

## AST Results
| Mode    |   Samples | Avg BLEU        |   Avg Sim |   Avg Latency (ms) |   Empty Preds |
|:--------|----------:|:----------------|----------:|-------------------:|--------------:|
| oracle  |        50 | 61.3992 ± 31.27 |    0.9163 |             126.3  |             0 |
| e2e     |        50 | 51.1088 ± 34.92 |    0.8234 |             482.81 |             0 |
| adapter |        50 | 2.4755 ± 2.42   |    0.3973 |            4539.52 |             0 |

## Conclusion
- **ASR Accuracy:** Whisper Large V3 remains the gold standard.
- **E2E vs Oracle:** The gap between Oracle and E2E translation highlights the impact of ASR errors.
