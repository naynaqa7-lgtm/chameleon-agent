import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import os

class RAGSystem:
    def __init__(self, embedder_model='all-MiniLM-L6-v2'):
        self.embedder = SentenceTransformer(embedder_model)
        self.index = None
        self.documents = []

    def load_documents(self, folder_path):
        for file in os.listdir(folder_path):
            if file.endswith('.txt'):
                with open(os.path.join(folder_path, file), 'r', encoding='utf-8') as f:
                    self.documents.append(f.read())

    def build_index(self):
        if not self.documents:
            return
        embeddings = self.embedder.encode(self.documents)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings.astype('float32'))

    def retrieve(self, query, k=3):
        if self.index is None:
            return []
        query_emb = self.embedder.encode([query]).astype('float32')
        distances, indices = self.index.search(query_emb, k)
        return [self.documents[i] for i in indices[0] if i < len(self.documents)]