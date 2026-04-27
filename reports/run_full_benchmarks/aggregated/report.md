# Arabic ASR & AST Benchmarking Final Report

## Research Rigor Note
- **Determinism:** All models are evaluated on the exact same sorted samples from the test sets.
- **Normalization:** Arabic text normalization (diacritics, Alef/Ya variants, punctuation) is applied before WER/CER computation.
- **Canonical Source:** This report and accompanying plots are generated from `benchmark_summary.json` to ensure numeric consistency.

## ASR Results
| Model         |   Samples | Avg WER        |   Avg CER |   Avg Sim |   Avg Latency (ms) |   Empty Preds |
|:--------------|----------:|:---------------|----------:|----------:|-------------------:|--------------:|
| whisper-large |      6839 | 0.1529 ± 0.000 |    0.0552 |    0.8552 |             484.86 |             0 |
| whisper-small |      6839 | 0.4007 ± 0.000 |    0.1545 |    0.7413 |             380.76 |             4 |
| adapter       |      6839 | 0.5883 ± 0.000 |    0.39   |    0.7352 |             790.47 |             0 |

## AST Results
| Mode    |   Samples | Avg BLEU       |   Avg Sim |   Avg Latency (ms) |   Empty Preds |
|:--------|----------:|:---------------|----------:|-------------------:|--------------:|
| oracle  |      1695 | 48.1044 ± 0.00 |    0.9013 |             114.42 |             0 |
| e2e     |      1695 | 36.1382 ± 0.00 |    0.7585 |             525.94 |             9 |
| adapter |      1695 | 1.8421 ± 0.00  |    0.36   |            4498.93 |             0 |

## Conclusion
- **ASR Accuracy:** Whisper Large V3 remains the gold standard.
- **E2E vs Oracle:** The gap between Oracle and E2E translation highlights the impact of ASR errors.
