"""
📄 Document Processor Module
============================
This module handles loading and processing documents (PDF, TXT, DOCX)

WHAT YOU'LL LEARN:
- How to extract text from different file formats
- Text chunking strategies for better RAG performance
- Why chunk size and overlap matter for AI applications
"""

from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


def load_pdf(file_path: str) -> str:
    """
    Load and extract text from a PDF file.
    
    📚 LEARNING POINT:
    PDFs are complex - they contain images, tables, and formatted text.
    PyPDF extracts the text layer, which works for most documents.
    """
    from pypdf import PdfReader
    
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def load_text(file_path: str) -> str:
    """Load plain text file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def load_docx(file_path: str) -> str:
    """Load Microsoft Word document."""
    from docx import Document as DocxDocument
    
    doc = DocxDocument(file_path)
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text


def load_document(file_path: str) -> str:
    """
    Automatically detect file type and load document.
    
    📚 LEARNING POINT:
    Good software should be flexible! This function handles
    multiple file types so users don't need to worry about format.
    """
    file_path_lower = file_path.lower()
    
    if file_path_lower.endswith('.pdf'):
        return load_pdf(file_path)
    elif file_path_lower.endswith('.txt'):
        return load_text(file_path)
    elif file_path_lower.endswith('.docx'):
        return load_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Split text into smaller chunks for processing.
    
    📚 LEARNING POINT - WHY CHUNKING MATTERS:
    
    1. LLMs have context limits (e.g., 4096 tokens)
    2. Smaller chunks = more precise retrieval
    3. Overlap ensures we don't lose context at boundaries
    
    Example:
    - chunk_size=1000: Each chunk is ~1000 characters
    - chunk_overlap=200: Last 200 chars of chunk N appear at start of chunk N+1
    
    EXPERIMENT: Try different values and see how it affects answers!
    - Smaller chunks (500): More precise but might miss context
    - Larger chunks (2000): More context but less precise retrieval
    """
    
    # RecursiveCharacterTextSplitter is smart!
    # It tries to split at natural boundaries: paragraphs > sentences > words
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]  # Priority order for splitting
    )
    
    # Split and convert to Document objects
    chunks = text_splitter.split_text(text)
    
    # Wrap each chunk in a Document object (LangChain's standard format)
    documents = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": i, "total_chunks": len(chunks)}
        )
        for i, chunk in enumerate(chunks)
    ]
    
    return documents


def process_uploaded_file(uploaded_file, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Process a file uploaded through Streamlit.
    
    📚 LEARNING POINT:
    Streamlit's uploaded files are in-memory objects, not file paths.
    We need to handle them differently than regular files.
    """
    import tempfile
    import os
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        # Load and process
        text = load_document(tmp_path)
        documents = chunk_text(text, chunk_size, chunk_overlap)
        
        # Add filename to metadata
        for doc in documents:
            doc.metadata["source"] = uploaded_file.name
            
        return documents
    finally:
        # Clean up temp file
        os.unlink(tmp_path)


# Quick test if run directly
if __name__ == "__main__":
    # Create a test document
    test_text = """
    Artificial Intelligence (AI) is transforming the world.
    Machine Learning is a subset of AI that enables computers to learn from data.
    
    Deep Learning uses neural networks with many layers.
    These networks can recognize patterns in images, text, and audio.
    
    RAG (Retrieval-Augmented Generation) combines search with generation.
    It retrieves relevant documents and uses them to generate accurate answers.
    """
    
    chunks = chunk_text(test_text, chunk_size=200, chunk_overlap=50)
    
    print(f"📄 Split text into {len(chunks)} chunks:\n")
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i+1} ---")
        print(chunk.page_content[:100] + "...")
        print()

