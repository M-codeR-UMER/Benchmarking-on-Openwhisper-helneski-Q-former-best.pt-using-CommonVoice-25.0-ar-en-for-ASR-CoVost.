# This project is about the benchmarking purpose only or u can say evaluation-
Strictly follow this plan and add this into yours memory and and make subagents where possible and run them parallely to achieve this entire plan in short time
# Overview

In this project, Oracle and E2E means this:-
* **Oracle Performance:** Models are evaluated using ground-truth text inputs to measure their theoretical maximum accuracy.
* **End-to-End (E2E) Performance:** Models are evaluated in a cascaded pipeline (e.g., Speech -> ASR -> Translation) to measure real-world usability.

# Instructions
- You are basically doing a loop over dataset, metric computation, structured logging on running terminal.
- First of all install all the dependencies related this project in the parent/root folder `workspace/benchmarking_plan/project`and do everything according to this plan in this directory.
- `DO NOT NEED TO TRAIN ANYTHING` for evalution.
- U don't only have to structure according to plan but also review and test everything in the environment at the end and fix if any issues comes.
- recall this validation and final evaluation step 2 times so that this should be a solid, complete evaluation.
- Also check for the evaluation results are they valid or not under the default or must evaluation parameters. 
- generate readme.md at the end of results.
- `Dataset should be actual not dummy`. 
- `Everything should be real and final`.
- search for best.pt file in sub-directory `arabic-speech-adapter`.
- Each task should be on separate folder like for ASR separate folder and for AST separate folder, inside them they are structured properly like real AI evaluation         projects structure. There must be a script for runing all the evaluations form it. Also, separate real evaluation matrix modules, dataloader module, model file,    requirement file , setup_environment file and must have evaluation.md files.
  
## 📋 Task Breakdown

## Logging structure:- 
. "predicted transcript"
· "reference transcript"
. "task output"
. "latency"
**make it more structured**

### 1. Arabic ASR (Speech-to-Text)
- **Models:**
  - `openai/whisper-large-v3`
  - whisper small 
  - "Our System" inside arabic-speech-adapter folder contains all the files about arabic speech pipeline, use only final trained model called best.pt and then do evaluation of ASR on it. 
- **Dataset:** Common Voice Scripted Speech 25.0 - Arabic. yeh same rehna chahiye across all three models evaluation. This is to be used by moziladatacollective.com/api so cedientails of api are: client id :"mdc_8545bc5e251a1e23a850cad03ceaf4c9", api key :"4ee1e86bfbfac1acb7ff860118be701fa1e67971a00149a14b62365958fe48fc". 
- **Dataset Details**
make sure to fetch the data set through api in a `workspace/benchmarking_plan/project/dataset` folder and then use it.
use clips and validated_sentences.tsv for evaluation purpose and these are the details of these datasets(only focous on important features for testing):-
- Clips will be in `extracted_data` folder:- 
  
- Each row of a tsv file represents a single audio clip, and contains the following information:
- client_id - hashed UUID of a given user
- path - relative path of the audio file
- text - supposed transcription of the audio
- up_votes - number of people who said audio matches the text
- down_votes - number of people who said audio does not match text
- age - age of the speaker1
- gender - gender of the speaker1
- accents - accents of the speaker1
- variant - variant of the language1
- segment - if sentence belongs to a custom dataset segment, it will be listed here
- prompt_upvotes - number of upvotes the sentence prompt received
- prompt_reports - number of reports the sentence prompt received
- is_edited - whether the clip's transcription has been edited

validated_sentences.tsv will be in file named as `validation.csv`:-

The validated_sentences.tsv file contains one row per validated sentence in the text corpus:
sentence_id - unique identifier for the sentence
sentence - the sentence text
variant - the variant of the language
sentence_domain - the domain(s) the sentence belongs to
source - the source the sentence was collected from
is_used - whether the sentence is still in circulation for recording
clips_count - number of clips recorded for this sentence

- **Metrics:** 
  - Word Error Rate (WER), CER.
  - Hallucination Rate (HR) or possibility Semantic similarity (U can decide which one is best and easy to do but do one only not both) for stability assessment.
  - Final Evaluation results should include Plot, would need it for comparison between three models. 

### 2. Arabic AST (Speech-to-Text Translation: Ar -> En)
- **Evaluation Tiers:**
  - **Oracle:** Using ground-truth transcriptions as input for translation. and use `Helsinki-NLP/opus-mt-ar-en`
  - **End-to-End:** Direct speech-to-translation (e.g., Whisper's translation mode). and use `Helsinki-NLP/opus-mt-ar-en`
  - **Our Model:** Evaluation through the arabic speech adapter, final trained model `best.pt` find it and use it.
- **Dataset:** CoVoST 2 (Arabic-English) translations only at `workspace/benchmarking_plan/project/dataset/covost_v2.ar_en.tsv` for audio clips and translations use ` Common Voice Scripted Speech 25.0 - Arabic` dataset by matching the path attribute of `covost_v2.ar_en.tsv` with the same id of audio file of `Common Voice Scripted Speech 25.0 - Arabic`dataset. do evaluate this because same version of common voice dataset verison is updated to common voice 25.0 and also got separated into languages. we only have to use test splits for evaluation purpose.

#### do a complete research on how to merge these 2 datasets audio inputs paths for exact match of english translation for AST with their validated speech outcome and only perform evalution for speech files that are available for tranlsation in covost_v2.ar_en.tsv. It should be in the same dataframe and do this preprocessing before preforming evaluation. u can also read covost 2 paper at https://arxiv.org/pdf/2007.10310 for further details. 

- **Metrics:** 
  - BLEU Score, ROUGE, accuracy.
  - Final Evaluation results should include Plot, would need it for comparison between three modes or models.
  - Finally, compare oracle vs end-to-end performance to identify bottlenecks.

### **Execution Environment**
-  **Hardware:** Optimized for NVIDIA A40.  

# 1. Final Project Goal

Build a complete research-grade benchmarking framework for:

## Arabic ASR
Arabic Speech → Arabic Text

## Arabic AST
Arabic Speech → English Translation

Including:
- Whisper Large V3
- Whisper Small
- Adapter System (`best.pt`)
- Oracle vs End-to-End evaluation

The framework must produce:
- reproducible evaluations
- real metrics
- structured logs
- plots
- research summaries
- benchmark reports

WITHOUT training any model.

---

# 2. Final Core Evaluation Philosophy

---

## Oracle Evaluation

Purpose:
Measure the upper-bound translation quality independent of ASR errors.

Pipeline:
```text
Ground Truth Arabic
→ Helsinki-NLP/opus-mt-ar-en
→ English Translation
```

This isolates:
- translation quality
- MT robustness
- semantic preservation

---

## End-to-End Evaluation

Purpose:
Measure realistic deployment performance.

Pipeline:
```text
Speech
→ ASR
→ Translation
→ English Output
```

This captures:
- ASR degradation
- error propagation
- real-world usability

---

## Adapter Pipeline

Pipeline:
```text
Speech
→ Adapter Model (best.pt)
→ Translation
```

Used for:
- custom system benchmarking
- direct comparison against Whisper baselines

---

# 3. Final Recommended Project Structure

```text
workspace/benchmarking_plan/project/
│
├── setup_environment.sh
├── requirements.txt
├── README.md
├── benchmark_runner.py
├── evaluation_config.yaml
│
├── datasets/
│   ├── commonvoice_ar/
│   ├── covost/
│   ├── extracted_data/
│   └── cache/
│
├── shared/
│   ├── logging_utils.py
│   ├── gpu_utils.py
│   ├── plotting_utils.py
│   ├── preprocessing/
│   │   ├── arabic_normalizer.py
│   │   ├── audio_utils.py
│   │   └── dataset_merge_utils.py
│   │
│   ├── metrics/
│   │   ├── wer.py
│   │   ├── cer.py
│   │   ├── bleu.py
│   │   ├── rouge.py
│   │   ├── chrf.py
│   │   ├── ter.py
│   │   ├── semantic_similarity.py
│   │   └── accuracy.py
│   │
│   ├── dataloaders/
│   │   ├── commonvoice_loader.py
│   │   └── covost_loader.py
│   │
│   ├── validators/
│   │   ├── dataset_validator.py
│   │   ├── prediction_validator.py
│   │   ├── cuda_validator.py
│   │   └── metrics_validator.py
│   │
│   └── reporting/
│       ├── summary_generator.py
│       └── markdown_report_generator.py
│
├── asr/
│   ├── models/
│   │   ├── whisper_large.py
│   │   ├── whisper_small.py
│   │   └── adapter_model.py
│   │
│   ├── evaluate_asr.py
│   ├── run_all_asr.sh
│   ├── requirements.txt
│   ├── evaluation.md
│   ├── logs/
│   ├── outputs/
│   └── plots/
│
├── ast/
│   ├── models/
│   │   ├── oracle_translation.py
│   │   ├── e2e_translation.py
│   │   └── adapter_translation.py
│   │
│   ├── evaluate_ast.py
│   ├── run_all_ast.sh
│   ├── requirements.txt
│   ├── evaluation.md
│   ├── logs/
│   ├── outputs/
│   └── plots/
│
├── reports/
│   ├── final_report.md
│   ├── benchmark_summary.csv
│   ├── benchmark_summary.json
│   ├── metadata/
│   │   ├── environment.json
│   │   ├── versions.json
│   │   └── evaluation_config.yaml
│   │
│   └── comparison_plots/
│
└── arabic-speech-adapter/
```

---

# 4. Environment & Dependency Validation Layer

Before evaluation begins:

## Validate
- CUDA availability
- GPU memory
- PyTorch CUDA support
- cuDNN
- FFmpeg
- torchaudio backend
- transformers compatibility
- sentencepiece
- CTranslate2 compatibility

---

## GPU Stability Fallback Logic

Automatic precision fallback:

```text
FP16
↓
BF16
↓
FP32
```

This protects against:
- CUDA kernel instability
- unsupported attention ops
- FlashAttention issues
- mixed precision failures

---

# 5. Dataset Acquisition & Validation

---

## Common Voice 25.0 Arabic

Download using:
```text
mozilladatacollective.com/api
```

Store in:
```text
datasets/commonvoice_ar/
```

Required assets:
- clips/
- validated.tsv
- validated_sentences.tsv

---

## CoVoST2 Arabic-English

Store:
```text
datasets/covost/
```

Required file:
```text
covost_v2.ar_en.tsv
```

---

# 6. Dataset Merge Strategy (IMPORTANT)

The AST evaluation MUST merge:
- Common Voice Arabic audio
- CoVoST2 English translations

Using:
```text
path column matching
```

---

## Merge Validation

Generate:
```text
dataset_merge_report.json
```

Containing:
- matched samples
- unmatched samples
- duplicate rows
- missing translations
- missing audio

Only evaluate:
```text
intersection(CommonVoice, CoVoST2)
```

---

# 7. Dataset Validation Layer

Before evaluation:

---

## Audio Validation
Check:
- missing files
- corrupted audio
- unsupported formats
- duration anomalies
- silent clips

---

## Text Validation
Check:
- empty transcript
- invalid Arabic encoding
- NaN values
- malformed translations

---

## Arabic Text Normalization

Normalize:
```text
أ / إ / آ → ا
ى → ي
remove diacritics
normalize punctuation
```

Critical for fair WER/CER computation.

---

## Validation Output

Generate:
```text
dataset_validation_report.json
```

Containing:
- usable samples
- skipped samples
- corruption statistics
- duration distribution

---

# 8. ASR Evaluation Design

---

## Models

### Baselines
- openai/whisper-large-v3
- openai/whisper-small

### Recommended Backend
Use:
```text
faster-whisper
```

Reason:
- better CUDA stability
- lower VRAM
- faster inference
- optimized batching

---

## Adapter Model

Automatically discover:
```text
arabic-speech-adapter/**/best.pt
```

Use latest valid checkpoint.

---

# 9. ASR Metrics

---

## Primary Metrics
- WER
- CER

---

## Stability Metric
Use:
```text
SentenceTransformer cosine similarity
```

Instead of hallucination rate.

Reason:
- robust
- multilingual-friendly
- easier validation
- semantically meaningful

---

# 10. ASR Structured Logging

Each sample log:

```json
{
  "sample_id": "...",
  "audio_path": "...",
  "duration_sec": 0.0,
  "model_name": "...",
  "reference_transcript": "...",
  "normalized_reference": "...",
  "predicted_transcript": "...",
  "normalized_prediction": "...",
  "wer": 0.0,
  "cer": 0.0,
  "semantic_similarity": 0.0,
  "latency_ms": 0,
  "gpu_memory_mb": 0,
  "real_time_factor": 0.0,
  "status": "success"
}
```

Store as:
```text
JSONL
```

---

# 11. AST Evaluation Design

---

## Oracle Pipeline

```text
Ground Truth Arabic
→ opus-mt-ar-en
→ English Prediction
```

---

## E2E Pipeline

```text
Speech
→ ASR
→ Translation
→ English Prediction
```

---

## Adapter Pipeline

```text
Speech
→ Adapter ASR
→ Translation
```

---

# 12. AST Metrics

---

## Translation Metrics
- BLEU
- ROUGE-L
- chrF++
- TER

---

## Semantic Accuracy

Use:
```text
Sentence similarity threshold
```

Example:
```text
similarity > 0.85
```

Instead of exact-match accuracy.

---

# 13. Runtime Monitoring

Track:
- latency
- throughput
- VRAM usage
- samples/sec
- model load time
- real-time factor (RTF)

Formula:
```text
RTF = inference_time / audio_duration
```

---

# 14. Failure Recovery System

The benchmark must NEVER fully stop because of:
- corrupted audio
- CUDA OOM
- tokenizer failure
- invalid sample

Instead:
- retry
- reduce batch size
- fallback precision
- skip sample
- continue evaluation

Generate:
```text
failed_samples.json
skipped_samples.json
```

---

# 15. Evaluation Reliability Layer

---

## Double Validation Pass

Run:
- full evaluation
- metrics validation
- reproducibility verification

TWICE.

Purpose:
- detect nondeterminism
- identify intermittent CUDA issues
- validate metric consistency

---

## Deterministic Configuration

```python
random.seed(42)
numpy.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
```

---

# 16. Metric Sanity Validation

Automatically verify:
- no negative WER
- BLEU range valid
- CER range reasonable
- no NaN metrics
- no empty predictions

---

## Prediction Validation

Detect:
- repeated-token collapse
- hallucinated long outputs
- empty outputs
- non-Arabic corruption
- translation language mismatch

---

# 17. Performance Optimizations

---

## Batch Inference
Enable:
- dynamic batching
- dynamic padding

---

## Mixed Precision
Use:
```python
torch.autocast
```

when stable.

---

## Memory Protection
Implement:
- cache clearing
- OOM retry
- adaptive batch size fallback

---

# 18. Visualization & Plotting

---

## ASR Plots
Generate:
- WER comparison
- CER comparison
- latency comparison
- semantic similarity comparison
- WER histogram
- CER histogram

---

## AST Plots
Generate:
- BLEU comparison
- ROUGE comparison
- chrF++ comparison
- Oracle vs E2E degradation plot
- latency comparison

---

## Advanced Analysis Plots
Generate:
- error distribution histograms
- throughput comparison
- VRAM usage comparison
- translation length vs BLEU scatterplot

---

# 19. Reporting Layer

Generate:

---

## CSV Summary
```text
benchmark_summary.csv
```

---

## JSON Summary
```text
benchmark_summary.json
```

---

## Research Markdown Report
```text
final_report.md
```

Must include:
- environment metadata
- model comparison
- Oracle vs E2E analysis
- bottleneck discussion
- latency tradeoffs
- GPU utilization observations

---

# 20. README Requirements

README must explain:

---

## Setup
- dependencies
- CUDA requirements
- FFmpeg installation
- dataset download

---

## Running
Examples:
```bash
bash asr/run_all_asr.sh
bash ast/run_all_ast.sh
python benchmark_runner.py
```

---

## Output Structure
Explain:
- logs
- plots
- reports
- metrics
- summaries

---

# 21. Final Research Conclusions Section

The final report should conclude:

---

## ASR
- best recognition quality
- speed vs accuracy tradeoff
- adapter strengths/weaknesses

---

## AST
- Oracle vs E2E degradation
- ASR bottleneck contribution
- translation robustness
- deployment realism

---

# 22. Final Expected Deliverables

```text
✅ Complete Arabic ASR benchmark
✅ Complete Arabic AST benchmark
✅ Oracle vs E2E comparison
✅ Real Common Voice evaluation
✅ Real CoVoST2 evaluation
✅ Structured JSON logging
✅ CUDA-safe execution
✅ Dataset validation layer
✅ Prediction validation layer
✅ Automatic sanity checks
✅ Performance monitoring
✅ Research-quality plots
✅ Markdown benchmark reports
✅ Benchmark summary CSV/JSON
✅ Reproducible evaluation pipeline
✅ Final README
✅ Automatic adapter checkpoint discovery
```

---

# 23. Final Recommendation

## Strong Recommendation

Use:
```text
faster-whisper
```

instead of raw transformers Whisper.

Reason:
- lower VRAM
- better RTX stability
- faster inference
- optimized batching
- production-grade execution

A) Add Audio Resampling Standardization

Before inference:

ALL audio → 16kHz mono float32

Why:

Whisper expects this
prevents torchaudio inconsistencies
avoids silent metric corruption

Add:

shared/preprocessing/audio_resampler.py
B) Cache Model Outputs

Store:

predictions_cache/

Reason:

avoids recomputation
speeds metric debugging
allows metric recalculation without rerunning inference

Huge time saver.

C) Add Versioned Experiment IDs

Every run should create:

run_2026_04_25_001/

inside outputs.

Otherwise files become spaghetti noodles after multiple evaluations 🍝

D) Add Dataset Subsampling Mode

Useful for:

smoke tests
debugging
CUDA validation

Example:

python benchmark_runner.py --debug_samples 20

Very useful before full evaluation.

E) Add Confidence Interval Reporting

For final metrics:

WER = 18.2 ± 0.7
BLEU = 31.4 ± 1.1

This gives more research credibility.

⚠️ One Important Reality Check

Your pipeline is now:

BIG.

Meaning:

dataset prep alone may take hours
Whisper large evaluation may take very long
CoVoST merging can become memory-heavy
plotting/reporting is nontrivial

So parallel execution and modular runners are absolutely the correct direction.

Your “subagent-style modular execution” idea conceptually aligns well with:

separate runners
independent task orchestration
parallel evaluations
isolated logging

That’s exactly how large benchmarking systems are typically managed.
