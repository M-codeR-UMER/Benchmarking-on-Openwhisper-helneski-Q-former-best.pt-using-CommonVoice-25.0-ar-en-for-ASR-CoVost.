import sacrebleu

class BLEUMetric:
    def compute(self, reference, hypothesis):
        if not reference or not hypothesis:
            return 0.0
        
        bleu = sacrebleu.sentence_bleu(hypothesis, [reference])
        return bleu.score
