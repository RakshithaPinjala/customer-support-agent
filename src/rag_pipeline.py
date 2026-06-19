import os
import chromadb
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHROMA_DB_DIR, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RETRIEVAL

class LocalRAGPipeline:
    def __init__(self):
        self.client = genai.Client()
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.collection = self.chroma_client.get_or_create_collection(
            name="support_kb",
            metadata={"hnsw:space": "cosine"}
        )

    def get_embedding(self, text: str) -> list:
        """Calls Gemini Embedding model."""
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text
        )
        return response.embeddings[0].values

    def ingest_document(self, doc_name: str, content: str):
        """Splits document and adds to ChromaDB."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, 
            chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_text(content)

        if not chunks:
            return

        embeddings = []
        ids = []
        metadatas = []
        docs = []

        for idx, chunk in enumerate(chunks):
            embedding = self.get_embedding(chunk)
            embeddings.append(embedding)
            ids.append(f"{doc_name}_chunk_{idx}")
            metadatas.append({"source": doc_name, "chunk_index": idx})
            docs.append(chunk)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=docs
        )

    def retrieve_context(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> list:
        """Retrieves top-k context using cosine similarity."""
        query_vector = self.get_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k
        )

        retrieved_items = []
        if results and results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                # ChromaDB cosine distance: lower is better, similarity is 1 - distance
                distance = results['distances'][0][i] if results['distances'] else 0.0
                similarity = 1.0 - distance
                
                retrieved_items.append({
                    "text": results['documents'][0][i],
                    "source": results['metadatas'][0][i]['source'],
                    "score": similarity
                })
        return retrieved_items
