from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        
    def embed_documents(self, chunks: list[str]):
        return self.model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)

    def embed_query(self, query: str):
        return self.model.encode(query, normalize_embeddings=True)
