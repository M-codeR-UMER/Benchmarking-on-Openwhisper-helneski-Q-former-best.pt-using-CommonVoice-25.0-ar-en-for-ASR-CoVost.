from transformers import MarianMTModel, MarianTokenizer
import torch

class OracleTranslation:
    """Ground truth Arabic text -> English Translation using OPUS-MT."""
    def __init__(self):
        self.model_name = "Helsinki-NLP/opus-mt-ar-en"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = MarianTokenizer.from_pretrained(self.model_name)
        self.model = MarianMTModel.from_pretrained(self.model_name).to(self.device)

    def translate(self, text):
        if not text:
            return ""
            
        inputs = self.tokenizer(text, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            translated = self.model.generate(**inputs)
            
        return self.tokenizer.decode(translated[0], skip_special_tokens=True)
