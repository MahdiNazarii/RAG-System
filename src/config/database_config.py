from pathlib import Path

class DatabaseConfig:

    def init(self, database_path='./chroma_db', collection_name='wikipedia_articles'):
        self.database_path = database_path
        self.collection_name = collection_name