import jiwer
from shared.preprocessing.arabic_normalizer import ArabicNormalizer

class CERMetric:
    def __init__(self):
        self.normalizer = ArabicNormalizer()

    def compute(self, reference, hypothesis, normalize=True):
        if normalize:
            reference = self.normalizer.normalize(reference)
            hypothesis = self.normalizer.normalize(hypothesis)
            
        if not reference and not hypothesis:
            return 0.0
        if not reference:
            return 1.0
            
        return jiwer.cer(reference, hypothesis)
