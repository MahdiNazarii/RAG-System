from src.components.vectorDB.vector_database import VectorDatabase

def test_persistent_storage(tmp_path):

    db_path = str(tmp_path / "persistent_db")
    db1 = VectorDatabase(
        database_path = db_path,
        collection_name = "wikipedia"
    )

    db1.upsert_documents(
        ids = ["document_1"],
        documents = ["Space is very cool"],
        embeddings = [[0.1, 0.2, 0.3]],
        metadatas = [{"title": "Astronomy"}]
    )

    db2 = VectorDatabase(
        database_path = db_path,
        collection_name = "wikipedia"
    )

    assert db2.count_documents() == 1
    result = db2.get_document("document_1")
    assert result["ids"] == ["document_1"]

def test_similarity_search(tmp_path):

    db = VectorDatabase(
        database_path = str(tmp_path / "search_db"),
        collection_name = "wikipedia"
    )

    db.add_documents(
        ids = ["document_1", "document_2"],
        documents = ["Space is very cool", "The capital of Sweden is Stockholm"],
        embeddings = [[0.1, 0.2, 0.3], [0.6, 0.5, 0.8]]
    )

    results = db.query_documents(query_embedding=[0.1, 0.2, 0.3], n_results=1)

    assert results["ids"][0][0] == "document_1"