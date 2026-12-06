from langchain_core.embeddings import Embeddings
from openai import OpenAI


class OpenAIEmbeddings(Embeddings):
    """Embed text through an OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        model: str = "dengcao/Qwen3-Embedding-0.6B:Q8_0",
        base_url: str = "https://abuelzoz33-qwen-embedding.hf.space/v1",
        api_key: str = "ollama",
    ) -> None:
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=self.model, input=texts, encoding_format="float"
        )
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]