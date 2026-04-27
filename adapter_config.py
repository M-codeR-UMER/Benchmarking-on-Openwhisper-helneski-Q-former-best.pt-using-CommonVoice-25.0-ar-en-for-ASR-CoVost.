"""
Final Training Configuration
Two-Stage SparQLe pipeline for Arabic Speech-to-Text

Stage 1: Q-Former Pre-training (STC + STM + LM)
Stage 2: LLM Fine-tuning (CE with frozen LLaMA)
"""

import os
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Stage1Config:
    """
    Stage 1: Q-Former Pre-training Configuration
    
    Train Q-Former with 3 losses BEFORE connecting to LLM:
      - STC: Speech-Text Contrastive
      - STM: Speech-Text Matching (hard negatives)
      - LM:  Language Modeling (Q-Former decoder)
    """

    # ========== DATA ==========
    dataset_dir: str = "/workspace/arabic_speech_data/datasets"
    commonvoice_dir: str = "/workspace/arabic_speech_data/datasets/commonvoice_ar"
    mtedx_dir: str = "/workspace/arabic_speech_data/datasets/mtedx_ar"
    clarts_dir: str = "/workspace/arabic_speech_data/datasets/clarts_ar"
    parallelcorp_dir: str = "/workspace/arabic_speech_data/datasets/parallelcorp_ar"
    unified_dir: str = "/workspace/arabic_speech_data/datasets/unified"
    output_dir: str = "/workspace/arabic_speech_data/final_training/stage1_checkpoints"
    log_dir: str = "/workspace/arabic_speech_data/final_training/logs/stage1"

    # ========== SPEECH ENCODER ==========
    speech_encoder_name: str = "MBZUAI/artst_asr_v2"
    speech_hidden_size: int = 768       # ArTST-v2 output dim
    freeze_speech_encoder: bool = True

    # ========== Q-FORMER ==========
    # CLIENT FIX: Use ArBERT (Arabic-specific BERT, same architecture as bert-base)
    qformer_base: str = "UBC-NLP/ARBERT"
    num_query_tokens: int = 100
    cross_attention_freq: int = 2
    bottleneck_dim: int = 256           # Projection dim for contrastive

    # ========== TRAINING ==========
    batch_size: int = 16
    gradient_accumulation_steps: int = 4   # Effective batch = 64
    num_epochs: int = 10
    learning_rate: float = 5e-5
    weight_decay: float = 0.1
    warmup_steps: int = 1000               # CRITICAL FIX: LR warmup
    max_grad_norm: float = 1.0
    lr_scheduler: str = "cosine"
    num_workers: int = 4

    # ========== AUDIO ==========
    sample_rate: int = 16000
    max_audio_duration: float = 30.0

    # ========== PRECISION ==========
    use_fp16: bool = True

    # ========== CHECKPOINTING ==========
    save_steps: int = 1000
    eval_steps: int = 1000
    logging_steps: int = 50

    # ========== CACHE ==========
    cache_dir: str = "/workspace/arabic_speech_data/huggingface"

    # ========== DEBUG ==========
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    def to_dict(self):
        return asdict(self)

    def print_config(self):
        print("=" * 80)
        print("STAGE 1: Q-FORMER PRE-TRAINING CONFIGURATION")
        print("=" * 80)
        print(f"  Speech Encoder: {self.speech_encoder_name} (frozen={self.freeze_speech_encoder})")
        print(f"  Q-Former Base:  {self.qformer_base}")
        print(f"  Query Tokens:   {self.num_query_tokens}")
        print(f"  Bottleneck Dim: {self.bottleneck_dim}")
        print(f"  Batch Size:     {self.batch_size} × {self.gradient_accumulation_steps} = {self.batch_size * self.gradient_accumulation_steps}")
        print(f"  Learning Rate:  {self.learning_rate}")
        print(f"  Warmup Steps:   {self.warmup_steps}")
        print(f"  Epochs:         {self.num_epochs}")
        print(f"  Output:         {self.output_dir}")
        print("=" * 80)


@dataclass
class Stage2Config:
    """
    Stage 2: LLM Fine-tuning Configuration
    
    Load pre-trained Q-Former from Stage 1.
    Strip Q-Former (remove word/position embeddings + FFN).
    Connect to frozen LLaMA via projection + LayerNorm.
    Train with CE loss only.
    """

    # ========== DATA ==========
    dataset_dir: str = "/workspace/arabic_speech_data/datasets"
    commonvoice_dir: str = "/workspace/arabic_speech_data/datasets/commonvoice_ar"
    mtedx_dir: str = "/workspace/arabic_speech_data/datasets/mtedx_ar"
    clarts_dir: str = "/workspace/arabic_speech_data/datasets/clarts_ar"
    parallelcorp_dir: str = "/workspace/arabic_speech_data/datasets/parallelcorp_ar"
    unified_dir: str = "/workspace/arabic_speech_data/datasets/unified"
    output_dir: str = "/workspace/arabic_speech_data/final_training/stage2_checkpoints"
    log_dir: str = "/workspace/arabic_speech_data/final_training/logs/stage2"

    # ========== STAGE 1 CHECKPOINT ==========
    stage1_checkpoint: str = "/workspace/arabic_speech_data/final_training/stage1_checkpoints/best.pt"

    # ========== SPEECH ENCODER ==========
    speech_encoder_name: str = "MBZUAI/artst_asr_v2"
    speech_hidden_size: int = 768
    freeze_speech_encoder: bool = True

    # ========== Q-FORMER ==========
    qformer_base: str = "UBC-NLP/ARBERT"
    num_query_tokens: int = 100
    cross_attention_freq: int = 2

    # ========== LLM (FROZEN - NO LoRA) ==========
    llm_model_path: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    freeze_llm: bool = True   # Client requirement: LLM stays frozen
    prompt: str = "arabic:"    # Language prompt (like SparQLe's '{target_lang}:')

    # ========== TRAINING ==========
    batch_size: int = 4
    gradient_accumulation_steps: int = 16   # Effective batch = 64
    num_epochs: int = 5
    learning_rate: float = 5e-5
    weight_decay: float = 0.1
    warmup_steps: int = 1000                # CRITICAL FIX: LR warmup
    max_grad_norm: float = 1.0
    lr_scheduler: str = "cosine"
    num_workers: int = 4

    # ========== AUDIO ==========
    sample_rate: int = 16000
    max_audio_duration: float = 30.0

    # ========== PRECISION ==========
    use_fp16: bool = True

    # ========== CHECKPOINTING ==========
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 10

    # ========== VALIDATION ==========
    num_generation_samples: int = 10
    semantic_similarity_threshold: float = 0.3

    # ========== CACHE ==========
    cache_dir: str = "/workspace/arabic_speech_data/huggingface"

    # ========== DEBUG ==========
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    def to_dict(self):
        return asdict(self)

    def print_config(self):
        print("=" * 80)
        print("STAGE 2: LLM FINE-TUNING CONFIGURATION")
        print("=" * 80)
        print(f"  Stage 1 Ckpt:   {self.stage1_checkpoint}")
        print(f"  Speech Encoder: {self.speech_encoder_name} (frozen={self.freeze_speech_encoder})")
        print(f"  Q-Former Base:  {self.qformer_base}")
        print(f"  LLM:            {self.llm_model_path} (frozen={self.freeze_llm})")
        print(f"  Prompt:         '{self.prompt}'")
        print(f"  Batch Size:     {self.batch_size} × {self.gradient_accumulation_steps} = {self.batch_size * self.gradient_accumulation_steps}")
        print(f"  Learning Rate:  {self.learning_rate}")
        print(f"  Warmup Steps:   {self.warmup_steps}")
        print(f"  Epochs:         {self.num_epochs}")
        print(f"  Output:         {self.output_dir}")
        print("=" * 80)


def get_stage1_config(**overrides) -> Stage1Config:
    """Create Stage 1 config with optional overrides."""
    return Stage1Config(**{k: v for k, v in overrides.items() if v is not None})


def get_stage2_config(**overrides) -> Stage2Config:
    """Create Stage 2 config with optional overrides."""
    return Stage2Config(**{k: v for k, v in overrides.items() if v is not None})
