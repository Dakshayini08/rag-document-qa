"""
🔗 RAG Pipeline Module
======================
This module combines all components into a complete RAG system.

WHAT YOU'LL LEARN:
- How to build end-to-end AI pipelines
- Connecting multiple components
- The complete RAG flow

📚 RAG FLOW:
1. User uploads document → Document Processor chunks it
2. Chunks → Embedding Model → Vectors
3. Vectors → Vector Store (saved)
4. User asks question → Embedding Model → Query Vector
5. Query Vector → Vector Store → Similar Chunks
6. Similar Chunks + Question → LLM → Answer
"""

from typing import List, Optional, Tuple
from langchain.schema import Document

from src.document_processor import process_uploaded_file, chunk_text
from src.embeddings import get_embeddings, LocalEmbeddings
from src.vector_store import VectorStore
from src.llm import create_llm_client, LLMClient


class RAGPipeline:
    """
    Complete RAG (Retrieval-Augmented Generation) Pipeline.
    
    📚 LEARNING POINT:
    This class orchestrates all the components:
    - Document processing
    - Embedding generation
    - Vector storage
    - Similarity search
    - LLM response generation
    
    Design Pattern: This follows the "Pipeline" pattern,
    where data flows through multiple processing stages.
    """
    
    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "llama-3.1-8b-instant",      
          collection_name: str = "documents",
        persist_directory: str = "./data/chroma_db"
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            groq_api_key: API key for Groq (LLM provider)
            embedding_model: Model for text embeddings
            llm_model: Model for text generation
            collection_name: Name for vector store collection
            persist_directory: Where to save vector database
        """
        print("🚀 Initializing RAG Pipeline...")
        print("-" * 40)
        
        # Initialize components
        self.embeddings = get_embeddings(embedding_model)
        self.vector_store = VectorStore(collection_name, persist_directory)
        
        # LLM is optional (can be added later)
        self.llm: Optional[LLMClient] = None
        if groq_api_key:
            try:
                self.llm = create_llm_client(groq_api_key, llm_model)
            except ValueError as e:
                print(f"⚠️ LLM not initialized: {e}")
        
        print("-" * 40)
        print("✅ RAG Pipeline ready!")
    
    def set_api_key(self, api_key: str, model: str = "llama-3.1-8b-instant") -> bool:
        """Set or update the API key for the LLM."""
        try:
            self.llm = create_llm_client(api_key, model)
            return True
        except Exception as e:
            print(f"❌ Failed to initialize LLM: {e}")
            return False
    
    def add_document(
        self,
        uploaded_file,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> int:
        """
        Process and add a document to the knowledge base.
        
        📚 LEARNING POINT - THE INGESTION FLOW:
        1. File → Text (document processor)
        2. Text → Chunks (text splitter)
        3. Chunks → Embeddings (embedding model)
        4. Embeddings → Vector Store (database)
        
        Returns:
            Number of chunks added
        """
        print(f"📄 Processing document: {uploaded_file.name}")
        
        # Step 1 & 2: Load and chunk document
        documents = process_uploaded_file(
            uploaded_file,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        print(f"   ✓ Created {len(documents)} chunks")
        
        # Step 3: Generate embeddings
        print("   ✓ Generating embeddings...")
        texts = [doc.page_content for doc in documents]
        embeddings = self.embeddings.embed_documents(texts)
        
        # Step 4: Store in vector database
        self.vector_store.add_documents(documents, embeddings)
        print(f"   ✓ Added to vector store")
        
        return len(documents)
    
    def add_text(
        self,
        text: str,
        source_name: str = "user_input",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> int:
        """
        Add raw text to the knowledge base.
        
        Useful for adding text directly without a file.
        """
        # Chunk the text
        documents = chunk_text(text, chunk_size, chunk_overlap)
        
        # Add source metadata
        for doc in documents:
            doc.metadata["source"] = source_name
        
        # Generate embeddings and store
        texts = [doc.page_content for doc in documents]
        embeddings = self.embeddings.embed_documents(texts)
        self.vector_store.add_documents(documents, embeddings)
        
        return len(documents)
    
    def search(
        self,
        query: str,
        n_results: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Search for relevant documents.
        
        📚 LEARNING POINT - SEMANTIC SEARCH:
        This doesn't search for keywords!
        It finds documents with similar MEANING to your query.
        
        "What is the company revenue?" might match
        "Annual income was $10 million" even without shared words!
        """
        # Convert query to embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, n_results)
        
        return results
    
    def ask(
        self,
        question: str,
        n_context_docs: int = 3,
        temperature: float = 0.3
    ) -> Tuple[str, List[Document]]:
        """
        Ask a question and get an answer based on stored documents.
        
        📚 LEARNING POINT - THE COMPLETE RAG FLOW:
        1. Question → Embedding
        2. Embedding → Search → Top N relevant chunks
        3. Chunks + Question → LLM → Answer
        
        Args:
            question: The user's question
            n_context_docs: Number of documents to use as context
            temperature: LLM creativity (lower = more focused)
            
        Returns:
            Tuple of (answer, source_documents)
        """
        if not self.llm:
            return (
                "❌ LLM not configured. Please add your Groq API key first.",
                []
            )
        
        # Step 1 & 2: Find relevant documents
        search_results = self.search(question, n_results=n_context_docs)
        
        if not search_results:
            return (
                "I couldn't find any relevant information in the documents.",
                []
            )
        
        # Extract documents (without scores)
        context_docs = [doc for doc, score in search_results]
        
        # Step 3: Generate answer
        answer = self.llm.answer_with_context(
            question=question,
            context_docs=context_docs,
            temperature=temperature
        )
        
        return answer, context_docs
    
    def clear_knowledge_base(self) -> None:
        """Clear all documents from the knowledge base."""
        self.vector_store.clear()
    
    def get_stats(self) -> dict:
        """Get statistics about the RAG system."""
        return {
            **self.vector_store.get_stats(),
            "llm_configured": self.llm is not None,
            "embedding_model": self.embeddings.model_name
        }

