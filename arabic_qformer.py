"""
Arabic Q-Former Model — Final Training
Faithful reproduction of SparQLe two-stage architecture for Arabic ASR.

Stage 1 model: Full Q-Former with STC + STM + LM capability
Stage 2 model: Stripped Q-Former + frozen LLM with LayerNorm projection

Key fixes over V1/V2:
  1. UBC-NLP/ARBERT (Arabic-specific BERT, per client requirement)
  2. Proper Q-Former stripping for Stage 2
  3. LayerNorm after llm_proj
  4. speech_proj_adapter for encoder→Q-Former
  5. Learnable temperature
  6. _query weight initialisation (BLIP-2 style)
"""

import os
import sys
import math
import logging
from argparse import Namespace
from typing import List, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BertTokenizer,
    SpeechT5Processor,
    SpeechT5ForSpeechToText,
)
from transformers.models.bert.configuration_bert import BertConfig

# Import Q-Former from the existing SparQLe codebase
sys.path.append(os.path.join(os.path.dirname(__file__), "../../rebooting-llm/SparQLe-fairseq"))
from Qformer import BertLMHeadModel

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
QFORMER_BASE = "UBC-NLP/ARBERT"


def disabled_train(self, mode=True):
    """Override .train() to keep a module permanently in eval mode."""
    return self


class FP32LayerNorm(nn.LayerNorm):
    """LayerNorm that always casts to FP32 internally for numerical stability."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        out = super().forward(x.float())
        return out.to(orig_dtype)


# ══════════════════════════════════════════════════════════════════════
# SHARED: Speech Encoder Builder
# ══════════════════════════════════════════════════════════════════════

def build_speech_encoder(model_name: str = "MBZUAI/artst_asr_v2"):
    """
    Load ArTST-v2 encoder and its processor.

    Returns:
        encoder: SpeechT5 encoder module
        processor: SpeechT5Processor
        hidden_size: int (768 for ArTST-v2)
    """
    processor = SpeechT5Processor.from_pretrained(model_name)
    asr_model = SpeechT5ForSpeechToText.from_pretrained(model_name)
    encoder = asr_model.speecht5.encoder
    hidden_size = encoder.config.hidden_size  # 768
    logger.info(f"ArTST-v2 loaded: hidden_size={hidden_size}")
    return encoder, processor, hidden_size


def build_qformer(
    num_query_tokens: int,
    encoder_width: int,
    cross_attention_freq: int = 2,
    qformer_base: str = QFORMER_BASE,
):
    """
    Build Q-Former with cross-attention and initialise query tokens.
    Uses UBC-NLP/ARBERT (Arabic-specific BERT, same bert-base architecture).

    Returns:
        Qformer: BertLMHeadModel
        query_tokens: nn.Parameter  [1, num_query_tokens, hidden_size]
        tokenizer: BertTokenizer
    """
    tokenizer = BertTokenizer.from_pretrained(qformer_base, truncation_side="right")
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})

    cfg = BertConfig.from_pretrained(qformer_base)
    cfg.encoder_width = encoder_width
    cfg.is_decoder = True
    cfg.add_cross_attention = True
    cfg.cross_attention_freq = cross_attention_freq
    cfg.query_length = num_query_tokens

    Qformer = BertLMHeadModel.from_pretrained(qformer_base, config=cfg)
    Qformer.resize_token_embeddings(len(tokenizer))

    # BLIP-2 initialisation: copy self-attention weights into _query variants
    state_dict = Qformer.state_dict()
    for name, param in Qformer.named_parameters():
        if "_query" in name:
            key_orig = name.replace("_query", "")
            if key_orig in state_dict:
                param.data.copy_(state_dict[key_orig])

    query_tokens = nn.Parameter(
        torch.zeros(1, num_query_tokens, cfg.hidden_size)
    )
    query_tokens.data.normal_(mean=0.0, std=cfg.initializer_range)

    return Qformer, query_tokens, tokenizer


# ══════════════════════════════════════════════════════════════════════
# STAGE 1: Q-Former Pre-training Model
# ══════════════════════════════════════════════════════════════════════

class ArabicQFormerStage1(nn.Module):
    """
    Stage 1 Pre-training Model (no LLM involved).

    Trains Q-Former from scratch using three losses on Arabic speech-text pairs:
      • STC — Speech-Text Contrastive (InfoNCE with learnable temperature)
      • STM — Speech-Text Matching (binary classification with hard negatives)
      • LM  — Language Modelling (Q-Former decoder conditioned on speech queries)

    This is a faithful reproduction of SparQLe train_pretrain.py.
    """

    def __init__(self, config):
        super().__init__()

        # ── Speech encoder (frozen) ──
        self.speech_encoder, self.artst_processor, self.speech_hidden_size = \
            build_speech_encoder(config.speech_encoder_name)

        for p in self.speech_encoder.parameters():
            p.requires_grad = False
        self.speech_encoder.eval()
        self.speech_encoder.train = disabled_train

        # ── LayerNorm on encoder output ──
        self.ln_speech = FP32LayerNorm(self.speech_hidden_size)

        # ── Adapter: encoder dim → Q-Former dim ──
        # ArTST hidden_size == BERT hidden_size == 768, but a learnable
        # adapter is still used (following SparQLe's speech_proj_adapter).
        self.speech_proj_adapter = nn.Linear(
            self.speech_hidden_size,
            768,  # Q-Former hidden size (ArBERT, same as bert-base)
        )

        # ── Q-Former ──
        self.Qformer, self.query_tokens, self.tokenizer = build_qformer(
            num_query_tokens=config.num_query_tokens,
            encoder_width=768,
            cross_attention_freq=config.cross_attention_freq,
            qformer_base=config.qformer_base,
        )

        hidden = self.Qformer.config.hidden_size  # 768

        # ── Projection heads for contrastive ──
        self.speech_proj = nn.Linear(hidden, config.bottleneck_dim)
        self.text_proj = nn.Linear(hidden, config.bottleneck_dim)

        # ── STM head (binary: match / no-match) ──
        self.stm_head = nn.Linear(hidden, 2)

        # ── Learnable temperature (critical fix) ──
        self.temp = nn.Parameter(0.07 * torch.ones([]))

        self.config = config
        logger.info("Stage 1 model initialised")
        logger.info(f"  Q-Former base:  {config.qformer_base}")
        logger.info(f"  Bottleneck dim: {config.bottleneck_dim}")
        logger.info(f"  Query tokens:   {config.num_query_tokens}")
        logger.info(f"  Trainable params: {self.count_trainable():,}")

    @property
    def device(self):
        return self.query_tokens.device

    # ──────────────────────── forward ──────────────────────────────────

    def forward(self, speech_inputs, speech_attention_mask, text_ids, text_attention_mask):
        """
        Full Stage 1 forward pass: STC + STM + LM.

        Args:
            speech_inputs:        [B, T]   raw waveform (already padded)
            speech_attention_mask: [B, T]   1 = real audio, 0 = padding
            text_ids:             [B, S]   tokenised text (ArBERT)
            text_attention_mask:  [B, S]   text attention mask
        Returns:
            dict with loss, loss_stc, loss_stm, loss_lm
        """
        B = speech_inputs.size(0)
        device = speech_inputs.device

        # ── 1. Encode speech ──
        with torch.no_grad():
            # Process through ArTST processor (expects numpy)
            feats = self.artst_processor(
                audio=[w.cpu().numpy() for w in speech_inputs],
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
            input_values = feats.input_values.to(device=device)
            enc_attention_mask = feats.attention_mask.to(device=device) if "attention_mask" in feats else None

            enc_out = self.speech_encoder(
                input_values=input_values,
                attention_mask=enc_attention_mask,
            )
            speech_embeds_raw = enc_out.last_hidden_state  # [B, S_enc, 768]

        # LayerNorm (FP32) then adapter
        speech_embeds = self.ln_speech(speech_embeds_raw.float())
        speech_embeds = self.speech_proj_adapter(speech_embeds)   # [B, S_enc, 768]

        # Encoder attention mask for Q-Former cross-attention
        # CRITICAL: Must be at encoder OUTPUT resolution (S_enc), NOT raw waveform
        # resolution (T_raw). The conv feature extractor downsamples T_raw → S_enc.
        speech_attn = torch.ones(
            speech_embeds.size()[:-1], dtype=torch.long, device=device
        )

        # ── 2. Q-Former with queries only (for STC) ──
        query_tokens = self.query_tokens.expand(B, -1, -1)

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=speech_embeds,
            encoder_attention_mask=speech_attn,
            use_cache=True,
            return_dict=True,
        )
        # query_output.last_hidden_state: [B, Q, 768]
        # query_output.past_key_values: cached KV for LM step

        # ── 3. Text encoding through Q-Former BERT ──
        text_output = self.Qformer.bert(
            text_ids,
            attention_mask=text_attention_mask,
            return_dict=True,
        )
        # text_output.last_hidden_state: [B, S_text, 768]

        # ── 4. STC Loss (Speech-Text Contrastive) ──
        speech_feats = F.normalize(
            self.speech_proj(query_output.last_hidden_state), dim=-1
        )  # [B, Q, bottleneck_dim]

        text_feat = F.normalize(
            self.text_proj(text_output.last_hidden_state[:, 0, :]), dim=-1
        )  # [B, bottleneck_dim]  (CLS token)

        # Cross-batch similarity matrix (SparQLe approach)
        # For each (speech_i, text_j) pair, compute max query similarity
        # speech_feats: [B, Q, D], text_feat: [B, D]
        # sim_q2t_all: [B_speech, B_text, Q] — similarity of each query to each text
        sim_q2t_all = torch.einsum(
            "bqd,cd->bcq", speech_feats, text_feat
        )  # [B, B, Q]
        # Max over queries for each pair → [B, B]
        sim_s2t, _ = sim_q2t_all.max(dim=-1)  # [B, B]
        sim_s2t = sim_s2t / self.temp

        # sim_t2s: [B_text, B_speech] — each text vs all speech samples
        sim_t2q_all = torch.einsum(
            "cd,bqd->cbq", text_feat, speech_feats
        )  # [B, B, Q]
        sim_t2s, _ = sim_t2q_all.max(dim=-1)  # [B, B]
        sim_t2s = sim_t2s / self.temp

        targets = torch.arange(B, device=device)
        loss_stc = (
            F.cross_entropy(sim_s2t, targets, label_smoothing=0.1) +
            F.cross_entropy(sim_t2s, targets, label_smoothing=0.1)
        ) / 2

        # ── 5. STM Loss (Speech-Text Matching with hard negatives) ──
        with torch.no_grad():
            # Zero out diagonal to avoid selecting the positive as hard negative
            # sim_s2t, sim_t2s are [B, B] cross-batch matrices
            sim_s2t_neg = sim_s2t.detach().clone()
            sim_t2s_neg = sim_t2s.detach().clone()
            sim_s2t_neg.fill_diagonal_(-1e4)
            sim_t2s_neg.fill_diagonal_(-1e4)
            weights_s2t = F.softmax(sim_s2t_neg, dim=1)  # [B, B]
            weights_t2s = F.softmax(sim_t2s_neg, dim=1)  # [B, B]

        # Select hard negatives
        speech_embeds_neg = []
        for b in range(B):
            neg_idx = torch.multinomial(weights_t2s[b], 1).item()
            speech_embeds_neg.append(speech_embeds[neg_idx])
        speech_embeds_neg = torch.stack(speech_embeds_neg, dim=0)

        text_ids_neg = []
        text_atts_neg = []
        for b in range(B):
            neg_idx = torch.multinomial(weights_s2t[b], 1).item()
            text_ids_neg.append(text_ids[neg_idx])
            text_atts_neg.append(text_attention_mask[neg_idx])
        text_ids_neg = torch.stack(text_ids_neg, dim=0)
        text_atts_neg = torch.stack(text_atts_neg, dim=0)

        # Triplets: (pos_speech + pos_text), (neg_speech + pos_text), (pos_speech + neg_text)
        text_ids_all = torch.cat([text_ids, text_ids, text_ids_neg], dim=0)
        text_atts_all = torch.cat([text_attention_mask, text_attention_mask, text_atts_neg], dim=0)

        query_tokens_stm = self.query_tokens.expand(text_ids_all.size(0), -1, -1)
        query_atts_stm = torch.ones(
            query_tokens_stm.size()[:-1], dtype=torch.long, device=device
        )
        attention_mask_all = torch.cat([query_atts_stm, text_atts_all], dim=1)

        speech_embeds_all = torch.cat(
            [speech_embeds, speech_embeds_neg, speech_embeds], dim=0
        )
        speech_atts_all = torch.ones(
            speech_embeds_all.size()[:-1], dtype=torch.long, device=device
        )

        output_stm = self.Qformer.bert(
            text_ids_all,
            query_embeds=query_tokens_stm,
            attention_mask=attention_mask_all,
            encoder_hidden_states=speech_embeds_all,
            encoder_attention_mask=speech_atts_all,
            return_dict=True,
        )

        stm_embeddings = output_stm.last_hidden_state[:, :query_tokens_stm.size(1), :]
        stm_logits = self.stm_head(stm_embeddings).mean(dim=1)  # [3B, 2]

        stm_labels = torch.cat([
            torch.ones(B, dtype=torch.long, device=device),
            torch.zeros(2 * B, dtype=torch.long, device=device),
        ])
        loss_stm = F.cross_entropy(stm_logits, stm_labels)

        # ── 6. LM Loss (Speech-conditioned Language Modelling) ──
        decoder_input_ids = text_ids.clone()
        decoder_input_ids[:, 0] = self.tokenizer.bos_token_id
        lm_labels = decoder_input_ids.masked_fill(
            decoder_input_ids == self.tokenizer.pad_token_id, -100
        )

        query_atts = torch.ones(
            query_tokens.size()[:-1], dtype=torch.long, device=device
        )
        lm_attention_mask = torch.cat([query_atts, text_attention_mask], dim=1)

        lm_output = self.Qformer(
            decoder_input_ids,
            attention_mask=lm_attention_mask,
            past_key_values=query_output.past_key_values,
            return_dict=True,
            labels=lm_labels,
        )
        loss_lm = lm_output.loss

        # ── Combined loss ──
        loss = loss_stc + loss_stm + loss_lm

        return {
            "loss": loss,
            "loss_stc": loss_stc,
            "loss_stm": loss_stm,
            "loss_lm": loss_lm,
        }

    # ──────────────────────── utilities ────────────────────────────────

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_checkpoint(self, path: str):
        """Save all trainable state (Q-Former + projections + adapter + query tokens)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "Qformer": self.Qformer.state_dict(),
            "query_tokens": self.query_tokens.data,
            "speech_proj_adapter": self.speech_proj_adapter.state_dict(),
            "speech_proj": self.speech_proj.state_dict(),
            "text_proj": self.text_proj.state_dict(),
            "stm_head": self.stm_head.state_dict(),
            "ln_speech": self.ln_speech.state_dict(),
            "temp": self.temp.data,
            "config": self.config.to_dict(),
        }
        torch.save(state, path)
        logger.info(f"Stage 1 checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        """Load a Stage 1 checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        self.Qformer.load_state_dict(ckpt["Qformer"], strict=False)
        self.query_tokens.data.copy_(ckpt["query_tokens"])
        self.speech_proj_adapter.load_state_dict(ckpt["speech_proj_adapter"])
        self.speech_proj.load_state_dict(ckpt["speech_proj"])
        self.text_proj.load_state_dict(ckpt["text_proj"])
        self.stm_head.load_state_dict(ckpt["stm_head"])
        self.ln_speech.load_state_dict(ckpt["ln_speech"])
        self.temp.data.copy_(ckpt["temp"])
        logger.info(f"Stage 1 checkpoint loaded: {path}")


# ══════════════════════════════════════════════════════════════════════
# STAGE 2: LLM Fine-tuning Model
# ══════════════════════════════════════════════════════════════════════

class ArabicQFormerStage2(nn.Module):
    """
    Stage 2 Fine-tuning Model with frozen LLaMA.

    Architecture (follows SparQLe train_finetune_llm.py exactly):
      Audio → ArTST-v2 → LayerNorm → speech_proj_adapter
            → Stripped Q-Former (query-only cross-attention, no FFN)
            → llm_proj → LayerNorm → [Prompt] + [Text] → Frozen LLaMA → CE Loss

    Critical differences from V1/V2:
      • Q-Former is STRIPPED: word_embeddings, position_embeddings, FFN removed
      • LayerNorm AFTER llm_proj (normalises before entering LLM)
      • Loads pre-trained weights from Stage 1
      • LLM is fully frozen (no LoRA)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        device_hint = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── 1. Load LLM (frozen) ──
        logger.info(f"Loading LLM: {config.llm_model_path}")
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            config.llm_model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            token=os.getenv("HF_TOKEN"),
            cache_dir=config.cache_dir,
        )
        self.llm_tokenizer = AutoTokenizer.from_pretrained(
            config.llm_model_path,
            token=os.getenv("HF_TOKEN"),
            use_fast=False,
        )
        if self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token
            self.llm_tokenizer.pad_token_id = self.llm_tokenizer.eos_token_id

        self.device = self.llm_model.get_input_embeddings().weight.device
        self.dtype = torch.float16

        for p in self.llm_model.parameters():
            p.requires_grad = False
        self.llm_model.eval()
        self.llm_model.train = disabled_train
        logger.info("  LLM frozen ✓")

        # ── 2. Speech encoder (frozen) ──
        self.speech_encoder, self.artst_processor, self.speech_hidden_size = \
            build_speech_encoder(config.speech_encoder_name)
        self.speech_encoder.to(device=self.device, dtype=self.dtype)
        for p in self.speech_encoder.parameters():
            p.requires_grad = False
        self.speech_encoder.eval()
        self.speech_encoder.train = disabled_train
        logger.info("  ArTST-v2 frozen ✓")

        # ── 3. LayerNorm on encoder output ──
        self.ln_speech = FP32LayerNorm(self.speech_hidden_size).to(self.device)

        # ── 4. Adapter: encoder → Q-Former ──
        self.speech_proj_adapter = nn.Linear(
            self.speech_hidden_size, 768
        ).to(self.device)

        # ── 5. Q-Former (STRIPPED for Stage 2) ──
        self.Qformer, self.query_tokens, self.bert_tokenizer = build_qformer(
            num_query_tokens=config.num_query_tokens,
            encoder_width=768,
            cross_attention_freq=config.cross_attention_freq,
            qformer_base=config.qformer_base,
        )

        # ═══ CRITICAL: Strip Q-Former for LLM stage ═══
        # Remove text-processing components — Q-Former should ONLY do
        # cross-attention from queries to speech features.
        self.Qformer.cls = None
        self.Qformer.bert.embeddings.word_embeddings = None
        self.Qformer.bert.embeddings.position_embeddings = None
        for layer in self.Qformer.bert.encoder.layer:
            layer.output = None
            layer.intermediate = None
        logger.info("  Q-Former stripped (word/pos embeddings + FFN removed) ✓")

        self.Qformer.to(self.device)
        self.query_tokens = nn.Parameter(self.query_tokens.data.to(self.device))

        # ── 6. LLM Projection + LayerNorm (CRITICAL FIX) ──
        qformer_hidden = 768  # ArBERT hidden size (same as bert-base)
        llm_hidden = self.llm_model.config.hidden_size  # 4096 for LLaMA-3-8B

        self.llm_proj = nn.Linear(qformer_hidden, llm_hidden).to(self.device)
        self.llm_proj_layer_norm = nn.LayerNorm(llm_hidden).to(self.device)
        logger.info(f"  Projection: {qformer_hidden} → {llm_hidden} + LayerNorm ✓")

        # ── 7. Prompt ──
        self.prompt = config.prompt  # "arabic:"

        # ── 8. Load Stage 1 checkpoint ──
        if os.path.exists(config.stage1_checkpoint):
            self._load_stage1_checkpoint(config.stage1_checkpoint)
        else:
            logger.warning(f"Stage 1 checkpoint not found: {config.stage1_checkpoint}")
            logger.warning("Training Stage 2 WITHOUT pre-trained Q-Former weights!")

        # ── 9. Freeze non-adapter weights ──
        self._freeze_non_adapter()

        logger.info(f"Stage 2 model initialised")
        logger.info(f"  Trainable params: {self.count_trainable():,}")

    # ──────────────────────── Stage 1 loading ─────────────────────────

    def _load_stage1_checkpoint(self, path: str):
        """
        Load Q-Former + adapter weights from Stage 1 checkpoint.
        Only loads weights that exist in the stripped Q-Former.
        """
        logger.info(f"Loading Stage 1 checkpoint: {path}")
        ckpt = torch.load(path, map_location="cpu")

        # Load Q-Former (strict=False because we stripped some layers)
        if "Qformer" in ckpt:
            missing, unexpected = self.Qformer.load_state_dict(
                ckpt["Qformer"], strict=False
            )
            logger.info(f"  Q-Former loaded (missing: {len(missing)}, unexpected: {len(unexpected)})")

        # Load query tokens
        if "query_tokens" in ckpt:
            self.query_tokens.data.copy_(ckpt["query_tokens"])
            logger.info("  Query tokens loaded ✓")

        # Load speech adapter
        if "speech_proj_adapter" in ckpt:
            self.speech_proj_adapter.load_state_dict(ckpt["speech_proj_adapter"])
            logger.info("  speech_proj_adapter loaded ✓")

        # Load LayerNorm
        if "ln_speech" in ckpt:
            self.ln_speech.load_state_dict(ckpt["ln_speech"])
            logger.info("  ln_speech loaded ✓")

        logger.info("Stage 1 weights loaded into Stage 2 model ✓")

    # ──────────────────────── freeze ──────────────────────────────────

    def _freeze_non_adapter(self):
        """Freeze everything except trainable adapter components."""
        trainable_keys = [
            "Qformer", "query_tokens", "llm_proj", "llm_proj_layer_norm",
            "ln_speech", "speech_proj_adapter",
        ]
        for name, param in self.named_parameters():
            if any(key in name for key in trainable_keys):
                param.requires_grad = True
            else:
                param.requires_grad = False

    # ──────────────────────── forward ─────────────────────────────────

    def forward(self, speech_inputs, text_ids, text_attention_mask, speech_attention_mask=None):
        """
        Stage 2 forward: CE loss through frozen LLM.

        Args:
            speech_inputs:      [B, T]  raw waveform (padded)
            text_ids:           [B, S]  tokenised target text (LLM tokenizer)
            text_attention_mask: [B, S]  target text attention mask
            speech_attention_mask: [B, T] optional, 1 = real audio, 0 = padding
        Returns:
            dict with loss
        """
        B = speech_inputs.size(0)
        device = self.device

        # ── 1. Encode speech (frozen) ──
        with torch.no_grad():
            feats = self.artst_processor(
                audio=[w.cpu().numpy() for w in speech_inputs],
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
            input_values = feats.input_values.to(device=device, dtype=self.dtype)
            enc_mask = feats.attention_mask.to(device=device) if "attention_mask" in feats else None

            enc_out = self.speech_encoder(
                input_values=input_values,
                attention_mask=enc_mask,
            )
            speech_embeds_raw = enc_out.last_hidden_state

        # LayerNorm + adapter
        speech_embeds = self.ln_speech(speech_embeds_raw.float())
        speech_embeds = self.speech_proj_adapter(speech_embeds)

        # Attention mask at encoder OUTPUT resolution for Q-Former cross-attention
        speech_attn = torch.ones(
            speech_embeds.size()[:-1], dtype=torch.long, device=device
        )

        # ── 2. Stripped Q-Former (query-only, no text input) ──
        query_tokens = self.query_tokens.expand(B, -1, -1)
        q_out = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=speech_embeds,
            encoder_attention_mask=speech_attn,
            use_cache=False,
            return_dict=True,
        )

        # ── 3. Project to LLM space + LayerNorm ──
        inputs_llm = self.llm_proj(q_out.last_hidden_state)
        inputs_llm = self.llm_proj_layer_norm(inputs_llm)
        inputs_llm = inputs_llm.to(self.dtype)  # Cast to FP16 for LLM

        atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long, device=device)

        # ── 4. Prompt tokens ──
        prompt_tokens = self.llm_tokenizer(
            self.prompt, return_tensors="pt", add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokens.input_ids.expand(B, -1)
        prompt_embeds = self.llm_model.model.embed_tokens(prompt_ids)
        prompt_attn = torch.ones(B, prompt_ids.size(1), dtype=torch.long, device=device)

        # ── 5. Target text embeddings ──
        text_embeds = self.llm_model.model.embed_tokens(text_ids)

        # ── 6. Concatenate: [Audio] + [Prompt] + [Text] ──
        inputs_embeds = torch.cat([inputs_llm, prompt_embeds, text_embeds], dim=1)
        attention_mask = torch.cat([atts_llm, prompt_attn, text_attention_mask], dim=1)

        # ── 7. Labels: -100 for audio + prompt positions ──
        prefix_len = inputs_llm.size(1) + prompt_ids.size(1)
        prefix_labels = torch.full(
            (B, prefix_len), -100, dtype=torch.long, device=device
        )
        labels = torch.cat([prefix_labels, text_ids.clone()], dim=1)
        # Mask padding in labels
        labels[labels == self.llm_tokenizer.pad_token_id] = -100

        # ── 8. Forward through frozen LLM ──
        outputs = self.llm_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )

        # ── 9. Shifted CE loss (manual, following SparQLe) ──
        shift_logits = outputs.logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, self.llm_model.config.vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        return {"loss": loss}

    # ──────────────────────── generation ───────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        speech_inputs: torch.Tensor,
        max_new_tokens: int = 64,
        num_beams: int = 1,
        temperature: float = 1.0,
        repetition_penalty: float = 1.5,
    ) -> List[str]:
        """
        Generate Arabic transcription from audio.

        Args:
            speech_inputs: [B, T] raw waveform
            max_new_tokens: max tokens to generate
            repetition_penalty: penalise repeated tokens (>1 = less repetition)
        Returns:
            List[str]: transcriptions
        """
        self.eval()
        B = speech_inputs.size(0)
        device = self.device

        # 1. Encode speech
        feats = self.artst_processor(
            audio=[w.cpu().numpy() for w in speech_inputs],
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        input_values = feats.input_values.to(device=device, dtype=self.dtype)
        enc_mask = feats.attention_mask.to(device=device) if "attention_mask" in feats else None

        enc_out = self.speech_encoder(
            input_values=input_values,
            attention_mask=enc_mask,
        )
        speech_embeds = self.ln_speech(enc_out.last_hidden_state.float())
        speech_embeds = self.speech_proj_adapter(speech_embeds)

        # Attention mask at encoder OUTPUT resolution for Q-Former
        speech_attn = torch.ones(
            speech_embeds.size()[:-1], dtype=torch.long, device=device
        )

        # 2. Q-Former
        query_tokens = self.query_tokens.expand(B, -1, -1)
        q_out = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=speech_embeds,
            encoder_attention_mask=speech_attn,
            use_cache=False,
            return_dict=True,
        )

        # 3. Project + LayerNorm
        inputs_llm = self.llm_proj(q_out.last_hidden_state)
        inputs_llm = self.llm_proj_layer_norm(inputs_llm)
        inputs_llm = inputs_llm.to(self.dtype)

        # 4. Add prompt
        prompt_tokens = self.llm_tokenizer(
            self.prompt, return_tensors="pt", add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokens.input_ids.expand(B, -1)
        prompt_embeds = self.llm_model.model.embed_tokens(prompt_ids)

        inputs_embeds = torch.cat([inputs_llm, prompt_embeds], dim=1)
        attn_mask = torch.ones(inputs_embeds.size()[:-1], dtype=torch.long, device=device)

        # 5. Generate
        eos_id = self.llm_tokenizer.eos_token_id
        # Also stop on newline and common Arabic sentence-end punctuation
        stop_ids = [eos_id]
        for stop_str in ["\n", ".", "؟", "!", "\u060c"]:
            tid = self.llm_tokenizer.convert_tokens_to_ids(
                self.llm_tokenizer.tokenize(stop_str)
            )
            if tid:
                stop_ids.append(tid[-1])
        stop_ids = list(set(stop_ids))

        generated = self.llm_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            temperature=temperature,
            do_sample=(temperature != 1.0),
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=3,
            eos_token_id=stop_ids,
            early_stopping=True,
        )

        texts = self.llm_tokenizer.batch_decode(generated, skip_special_tokens=True)
        return texts

    # ──────────────────────── utilities ────────────────────────────────

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_checkpoint(self, path: str):
        """Save adapter-only checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "Qformer": self.Qformer.state_dict(),
            "query_tokens": self.query_tokens.data,
            "speech_proj_adapter": self.speech_proj_adapter.state_dict(),
            "llm_proj": self.llm_proj.state_dict(),
            "llm_proj_layer_norm": self.llm_proj_layer_norm.state_dict(),
            "ln_speech": self.ln_speech.state_dict(),
            "config": self.config.to_dict(),
        }
        torch.save(state, path)
        logger.info(f"Stage 2 checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        """Load a Stage 2 adapter checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        self.Qformer.load_state_dict(ckpt["Qformer"], strict=False)
        self.query_tokens.data.copy_(ckpt["query_tokens"])
        self.speech_proj_adapter.load_state_dict(ckpt["speech_proj_adapter"])
        self.llm_proj.load_state_dict(ckpt["llm_proj"])
        self.llm_proj_layer_norm.load_state_dict(ckpt["llm_proj_layer_norm"])
        self.ln_speech.load_state_dict(ckpt["ln_speech"])
        logger.info(f"Stage 2 checkpoint loaded: {path}")
