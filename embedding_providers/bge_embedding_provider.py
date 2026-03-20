from sentence_transformers import SentenceTransformer

from embedding import EmbeddingProvider

__all__ = ["BGEEmbeddingProvider"]

class BGEEmbeddingProvider(EmbeddingProvider):

    def __init__(self):
        self.model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()
