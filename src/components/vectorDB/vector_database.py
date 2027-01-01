import chromadb

class VectorDatabase:
    def __init__(self, database_path='./chroma_db', collection_name='wikipedia_articles'):
        self.client = chromadb.PersistentClient(path=database_path)

        # create or retrieve collection
        self.collection = self.client.get_or_create_collection(
            name = collection_name,
            embedding_function = None,
            configuration = {
                'hnsw': {
                    'space': 'cosine'
                }
            }
        )

    def _validate_data(self, ids, documents, embeddings):
        """
        Validate input before storing in DB.
        """

        if not (len(ids) == len(documents) == len(embeddings)):
            raise ValueError("IDs, documents, and embeddings must have equal lengths.")

        if len(set(ids)) != len(ids):
            raise ValueError("Document IDs are not unique.")

        if not ids:
            raise ValueError("Cannot insert empty batch.")

    # assuming that embedder will return ids, documents, embeddings, and metadata
    def add_documents(self, ids, documents, embeddings, metadatas=None):
        """
        Add documents and their embeddings to the database, where a document is defined as text in the chunk.
        """

        self._validate_data(ids, documents, embeddings)

        self.collection.add(
            ids = ids,
            documents = documents,
            embeddings = embeddings,
            metadatas = metadatas
        )

    def upsert_documents(self, ids, documents, embeddings, metadatas=None):
        """
        Add or update already existing documents by ID.
        """

        self._validate_data(ids, documents, embeddings)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def update_documents(self, ids, documents, embeddings, metadatas=None):
        """
        Update existing documents (for instance, new metadata).
        """

        self._validate_data(ids, documents, embeddings)
        self.collection.update(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas
                )


    def query_documents(self, query_embedding, n_results=5, where=None):
        """
        Search for similar documents given a query.
        """

        if self.collection.count() == 0:
            return {}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results = min(n_results, self.collection.count()),
            where=where, 
            include = ["documents", "metadatas", "distances"]
        )

        return results

    def get_document(self, document_ids):
        """
        Retrieve documents by their IDs.
        """

        results = self.collection.get(
            ids = [document_ids]
        )

        return results

    def delete_documents(self, document_ids):
        """
        Delete documents by their IDs.
        """

        self.collection.delete(ids=document_ids)

    def count_documents(self):
        """
        Return the number of stored documents.
        """

        return self.collection.count()