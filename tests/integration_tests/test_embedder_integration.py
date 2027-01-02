import numpy as np
import pytest
from src.components.embedder.embedder import Embedder

@pytest.fixture
def embedder():
    
    return Embedder(model_name="sentence-transformers/all-MiniLM-L6-v2")


def test_model_initialization(embedder):
    
    assert embedder.model is not None
    

def test_embed_one_document(embedder):
    chunk = ["Machine learning is a branch of artificial intelligence."]
    
    embedding = embedder.embed_documents(chunk)
    
    assert embedding.shape[0] == 1
    assert embedding.shape[1] > 0
    

def test_embed_two_documents(embedder):
    chunks = ["There may exist an insurance service for almost anything.",
              "Table tennis is a racket sport played on a table."]
    
    embeddings = embedder.embed_documents(chunks)
    
    assert embeddings.shape[0] == 2
    assert embeddings.shape[1] > 0
    
    
def test_embedding_normalization(embedder):
    chunk = ["Linear algebra is about vectors and matrices."]
    
    embedding = embedder.embed_documents(chunk)
    
    norms = np.linalg.norm(embedding, axis=1)
    
    assert np.allclose(norms, 1.0, atol=1e-5)
