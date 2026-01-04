"""
🧠 Embeddings Module
====================
This module handles converting text to vector embeddings.

WHAT YOU'LL LEARN:
- What are embeddings and why they matter
- How semantic similarity works
- Using pre-trained models from HuggingFace

📚 KEY CONCEPT - EMBEDDINGS:
Embeddings convert text into numerical vectors (lists of numbers).
Similar texts have similar vectors, enabling semantic search!

Example:
- "happy" → [0.2, 0.8, 0.1, ...]
- "joyful" → [0.21, 0.79, 0.12, ...]  (similar to "happy"!)
- "sad" → [0.8, 0.1, 0.7, ...]        (different from "happy")
"""

from typing import List
from langchain.embeddings.base import Embeddings


class LocalEmbeddings(Embeddings):
    """
    Create embeddings using a local model (no API needed!).
    
    📚 LEARNING POINT:
    We use 'sentence-transformers' which runs entirely on your computer.
    - FREE (no API costs)
    - Private (your data stays local)
    - Fast (after initial model download)
    
    The model 'all-MiniLM-L6-v2' is:
    - Small (~80MB)
    - Fast
    - Good quality for most use cases
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.
        
        Popular model choices:
        - "all-MiniLM-L6-v2": Fast, good quality (recommended for learning)
        - "all-mpnet-base-v2": Higher quality, slower
        - "paraphrase-multilingual-MiniLM-L12-v2": Supports multiple languages
        """
        from sentence_transformers import SentenceTransformer
        
        print(f"🔄 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device="cpu")
        self.model_name = model_name
        print(f"✅ Model loaded! Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Convert multiple texts to embeddings.
        
        📚 LEARNING POINT:
        This is used for your documents/chunks.
        We process them in batches for efficiency.
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """
        Convert a single query to embedding.
        
        📚 LEARNING POINT:
        This is used for user questions.
        The query embedding is compared against document embeddings
        to find the most similar content.
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()


def get_embeddings(model_name: str = "all-MiniLM-L6-v2") -> LocalEmbeddings:
    """
    Factory function to create embeddings.
    
    📚 LEARNING POINT:
    Factory functions are a common pattern in software engineering.
    They abstract away the creation details and make code more flexible.
    """
    return LocalEmbeddings(model_name=model_name)
