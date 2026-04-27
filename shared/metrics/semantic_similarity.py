from sentence_transformers import SentenceTransformer, util
import torch

class SemanticSimilarityMetric:
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = SentenceTransformer(model_name).to(self.device)

    def compute(self, text1, text2):
        if not text1 or not text2:
            return 0.0
        
        embeddings = self.model.encode([text1, text2], convert_to_tensor=True)
        similarity = util.cos_sim(embeddings[0], embeddings[1])
        return similarity.item()
