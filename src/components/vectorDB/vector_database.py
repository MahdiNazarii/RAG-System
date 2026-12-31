import chromadb

class VectorDatabase:

    def __init__(self, database_path='./chroma_db', collection_name='wikipedia_articles'):
        self.client = chromadb.persistentClient(path=database_path)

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

    # assuming that embedder will return ids, documents, embeddings, and metadata
    def add_documents(self, ids, documents, embeddings, metadata=None):
        """
        Add documents and their embeddings to the database, where document refers to text in the chunk
        """

        self.collection.add(
            ids = ids,
            documents = documents,
            embeddings = embeddings,
            metadata = metadata
        )

    def query_documents(self, query, n_results=5):
        """
        Search for similar documents given a query
        """

        results = self.collection.query(
            query_embeddings=[query],
            n_results = n_results
        )

        return results

    def get_document(self, document_id):
        """
        Retrieve a document by its ID
        """

        results = self.collection.get(
            ids = [document_id]
        )

        return results

    def delete_documents(self, document_ids):
        """
        Delete documents by their IDs
        """

        self.collection.delete(ids=document_ids)

    def count_documents(self):
        """
        Return the number of stored documents
        """

        return self.collection.count()