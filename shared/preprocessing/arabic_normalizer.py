import re

class ArabicNormalizer:
    def __init__(self):
        # Arabic diacritics
        self.diacritics = re.compile(r'[\u064B-\u0652]')
        # Alif variations
        self.alif_variations = re.compile(r'[أإآ]')
        # Ya and Alef Maksura
        self.ya_variations = re.compile(r'[ى]')
        # Punctuation and non-Arabic/English characters
        self.unwanted = re.compile(r'[^\u0621-\u064A\u0660-\u0669a-zA-Z\s]')

    def normalize(self, text):
        if not text:
            return ""
        
        # Remove diacritics
        text = self.diacritics.sub('', text)
        # Normalize Alif
        text = self.alif_variations.sub('ا', text)
        # Normalize Ya
        text = self.ya_variations.sub('ي', text)
        # Remove unwanted characters but keep spaces
        text = self.unwanted.sub(' ', text)
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
