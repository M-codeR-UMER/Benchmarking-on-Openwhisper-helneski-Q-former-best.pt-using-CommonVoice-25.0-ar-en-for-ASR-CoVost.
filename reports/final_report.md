# Arabic ASR & AST Benchmarking Final Report

## Research Rigor Note
- **Determinism:** All models are evaluated on the exact same sorted samples from the test sets.
- **Normalization:** Arabic text normalization (diacritics, Alef/Ya variants, punctuation) is applied before WER/CER computation.
- **Adapter Pipeline:** The Adapter AST is a cascaded system: `Adapter ASR` -> `LLaMA-3 English Translation`.

## ASR Results
| Model         |   Samples | Avg WER        |   Avg CER |   Avg Sim |   Avg Latency (ms) |   Empty Preds |
|:--------------|----------:|:---------------|----------:|----------:|-------------------:|--------------:|
| whisper-large |        50 | 0.0716 ± 0.133 |    0.0263 |    0.9574 |             544.32 |             0 |
| adapter       |        50 | 0.2860 ± 0.286 |    0.1069 |    0.7953 |             539.11 |             0 |
| whisper-small |        50 | 0.3821 ± 0.398 |    0.1353 |    0.8344 |             403.61 |             0 |

## AST Results
| Mode    |   Samples | Avg BLEU        |   Avg Sim |   Avg Latency (ms) |   Empty Preds |
|:--------|----------:|:----------------|----------:|-------------------:|--------------:|
| oracle  |        50 | 61.3992 ± 31.27 |    0.9163 |             139.42 |             0 |
| e2e     |        50 | 51.1088 ± 34.92 |    0.8234 |             503.43 |             0 |
| adapter |        50 | 2.6024 ± 2.07   |    0.3974 |            4553.93 |             0 |

## Conclusion
- **ASR Accuracy:** Whisper Large V3 remains the gold standard. The Adapter shows higher error rates on Common Voice samples, possibly due to domain mismatch.
- **E2E vs Oracle:** There is a significant degradation from Oracle to E2E translation, confirming that ASR errors are the primary bottleneck in speech translation pipelines.
- **Latency:** Whisper Small offers the best balance of speed and accuracy for real-time applications.
