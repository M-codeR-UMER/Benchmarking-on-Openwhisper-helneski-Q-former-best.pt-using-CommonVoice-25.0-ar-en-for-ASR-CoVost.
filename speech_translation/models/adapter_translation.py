import os
import sys
import torch
import numpy as np

# Use local copies of adapter files
from adapter_config import Stage2Config
from arabic_qformer import ArabicQFormerStage2

class AdapterTranslation:
    """Arabic Speech -> Arabic Text (via Adapter) -> English Text (via LLaMA)."""
    def __init__(self, checkpoint_path="best.pt"):
        self.config = Stage2Config()
        # The Stage2Config already has a prompt like "arabic:"
        # For translation, we want to instruct LLaMA to translate.
        # Based on inference_harness.py, Translate is two-step.
        self.model = ArabicQFormerStage2(self.config)
        self.model.load_checkpoint(checkpoint_path)
        self.model.eval()
        self.device = self.model.device
        
        # Override prompt for translation if needed, but generate() method uses self.prompt
        # Let's see if we can use the two-step approach explicitly or via prompt change.
        # Actually, the ArabicQFormerStage2.generate is designed for ASR.
        # For AST, we can either change the prompt or do ASR then MT.
        # Plan says: "Evaluation through the arabic speech adapter"
        # inference_harness.py says Translate task:
        # Step 1: ASR produces Arabic transcript.
        # Step 2: LLaMA translates the transcript to English using the instruction prompt.
        
    def translate(self, audio_path):
        import torchaudio
        waveform, sample_rate = torchaudio.load(audio_path)
        if sample_rate != 16000:
            import torchaudio.transforms as T
            resampler = T.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Step 1: ASR (using the default prompt 'arabic:')
        with torch.no_grad():
            self.model.prompt = "arabic:"
            asr_results = self.model.generate(waveform.to(self.device), max_new_tokens=128)
            transcript = asr_results[0].strip()
            
        # Step 2: Translation (feeding transcript back to LLaMA)
        # Based on inference_harness.py: "Translate the following Arabic text to English:\n{transcript}"
        translate_prompt = f"Translate the following Arabic text to English:\n{transcript}"
        
        # We can use the LLaMA model directly since it's part of the ArabicQFormerStage2 object
        inputs = self.model.llm_tokenizer(translate_prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.llm_model.generate(**inputs, max_new_tokens=128)
            translation = self.model.llm_tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            
        return translation.strip()
