# Arabic ASR & AST Benchmarking Project

This document establishes the foundations and mandates for the benchmarking project, as defined in `new_plan.md`.

## Core Mandates

- **Strict Adherence:** Follow the plan in `new_plan.md` precisely. All evaluations must be real and final; no dummy data.
- **Project Root:** All operations must be centered in `/workspace/benchmarking_plan/project`.
- **No Training:** This is purely an evaluation/benchmarking project. Do not initiate any training processes.
- **Validation:** Double validation of results is required to ensure solid, complete evaluation.
- **Modularity:** Each task (ASR, AST) must have its own folder with structured sub-modules (dataloaders, models, metrics).
- **Tooling:** Use `faster-whisper` for Whisper models where possible for optimization.
- **Reporting:** Generate comprehensive reports (Markdown, CSV, JSON) and plots at the end of the evaluation.

## Directory Structure (Planned)

```text
/workspace/benchmarking_plan/project/
├── datasets/             # Raw and processed datasets
├── shared/               # Common utilities (metrics, logging, etc.)
├── asr/                  # Arabic Speech-to-Text evaluation
├── ast/                  # Arabic Speech-to-Translation evaluation
├── reports/              # Final benchmarking results and plots
└── arabic-speech-adapter/# Provided adapter model files
```

## Key Files & Assets

- **Adapter Model:** Found at `/workspace/arabic_speech_data/final_training/stage2_checkpoints/best.pt`.
- **Common Voice 25.0:** Fetch via API using provided credentials.
- **CoVoST2:** Match with Common Voice audio via path attributes.

## Verification Requirements

- **Metric Sanity:** Ensure no negative WER, valid BLEU ranges, and no NaN results.
- **Double Pass:** Run the full evaluation and verification cycle twice.
- **Hardware:** Optimized for NVIDIA A40. Ensure CUDA availability.
