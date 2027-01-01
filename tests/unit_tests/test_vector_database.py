import pytest
from src.components.vectorDB.vector_database import VectorDatabase

@pytest.fixture
def db(tmp_path):
    return VectorDatabase(
        database_path=str(tmp_path / "test_db"),
        collection_name="test_collection"
    )

def test_add_documents(db):

    db.add_documents(
        ids=["document_1"],
        documents=["Space is very cool"],
        embeddings=[[0.1, 0.2, 0.3]]
    )

    assert db.count_documents() == 1

def test_get_document(db):

    db.add_documents(
            ids=["document_1"],
            documents=["Space is very cool"],
            embeddings=[[0.1, 0.2, 0.3]]
    )

    result = db.get_document("document_1")

    assert result["ids"] == ["document_1"]

def test_delete_documents(db):

    db.add_documents(
                ids=["document_1"],
                documents=["Space is very cool"],
                embeddings=[[0.1, 0.2, 0.3]]
    )

    db.delete_documents("document_1")
    assert db.count_documents() == 0

def test_mismatched_input(db):
    with pytest.raises(ValueError):
        db.add_documents(
            ids = ["document_1", "document_2"],
            documents=["Only one document given two IDs as input"],
            embeddings=[[0.1, 0.2, 0.3]]
        )