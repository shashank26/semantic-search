from openai import OpenAI

from embedding import EmbeddingProvider

from dotenv import load_dotenv
import os

__all__ = ["OpenAIEmbeddingProvider"]

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
model = os.getenv("MODEL")



class OpenAIEmbeddingProvider(EmbeddingProvider):

    def __init__(self, model=model):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed(self, texts):
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]
