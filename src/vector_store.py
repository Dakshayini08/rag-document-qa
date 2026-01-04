"""
🗄️ Vector Store Module
======================
This module handles storing and searching document embeddings.

WHAT YOU'LL LEARN:
- What is a vector database
- How semantic search works
- Using ChromaDB (open-source vector DB)

📚 KEY CONCEPT - VECTOR DATABASE:
A vector database stores embeddings and enables fast similarity search.
Instead of searching by keywords, it finds semantically similar content!

Traditional search: "python programming" → exact keyword match
Semantic search: "python programming" → also finds "coding in python", "python development"
"""

import os
from typing import List, Optional, Tuple
from langchain.schema import Document

# ChromaDB is our vector database
import chromadb
from chromadb.config import Settings


class VectorStore:
    """
    Vector store using ChromaDB.
    
    📚 LEARNING POINT:
    ChromaDB is an open-source embedding database.
    - Runs locally (no cloud needed)
    - Persistent storage (survives restarts)
    - Fast similarity search
    """
    
    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./data/chroma_db"
    ):
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name for this document collection
            persist_directory: Where to save the database
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client with persistence
        from chromadb.config import Settings

        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "RAG Document Store"}
        )
        
        print(f"✅ Vector store initialized: {collection_name}")
        print(f"   📁 Storage: {persist_directory}")
        print(f"   📊 Documents: {self.collection.count()}")
    
    def add_documents(
        self,
        documents: List[Document],
        embeddings: List[List[float]]
    ) -> None:
        """
        Add documents and their embeddings to the store.
        
        📚 LEARNING POINT:
        Each document is stored with:
        - ID: Unique identifier
        - Embedding: Vector representation
        - Document: Original text
        - Metadata: Additional info (source, page, etc.)
        """
        # Generate unique IDs
        start_id = self.collection.count()
        ids = [f"doc_{start_id + i}" for i in range(len(documents))]
        
        # Extract texts and metadata
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"✅ Added {len(documents)} documents to vector store")
    
    def search(
        self,
        query_embedding: List[float],
        n_results: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents.
        
        📚 LEARNING POINT - HOW SEARCH WORKS:
        1. Your question is converted to an embedding
        2. ChromaDB finds the N closest embeddings
        3. "Closest" means highest cosine similarity
        4. Returns documents with their similarity scores
        
        Args:
            query_embedding: Vector representation of the question
            n_results: How many results to return
            
        Returns:
            List of (Document, similarity_score) tuples
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Convert to Document objects
        documents_with_scores = []
        
        if results['documents'] and results['documents'][0]:
            for i, (text, metadata, distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                doc = Document(page_content=text, metadata=metadata)
                # Convert distance to similarity (ChromaDB returns L2 distance)
                # Lower distance = higher similarity
                similarity = 1 / (1 + distance)
                documents_with_scores.append((doc, similarity))
        
        return documents_with_scores
    
    def clear(self) -> None:
        """Clear all documents from the collection."""
        # Delete and recreate collection
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "RAG Document Store"}
        )
        print("🗑️ Vector store cleared")
    
    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "persist_directory": self.persist_directory
        }


