"""
🚀 RAG Document Q&A Application
================================
A beautiful, interactive web app for document question-answering.

Run with: streamlit run app.py
"""

import streamlit as st
import os
from typing import Optional

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()  # This loads GROQ_API_KEY from .env file automatically!

# Page configuration - must be first Streamlit command
st.set_page_config(
    page_title="📄 Smart Document Q&A",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .stApp {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main container */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(0,0,0,0.3);
    }
    
    .main-header h1 {
        color: #e94560;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: #a2d2ff;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* Cards */
    .info-card {
        background: linear-gradient(145deg, #1e1e2f, #2d2d44);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #e94560;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .success-card {
        background: linear-gradient(145deg, #1a332e, #1e3a34);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #00d9a5;
        margin: 1rem 0;
    }
    
    .warning-card {
        background: linear-gradient(145deg, #3d2e1a, #4a371f);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #ffa726;
        margin: 1rem 0;
    }
    
    /* Answer box */
    .answer-box {
        background: linear-gradient(145deg, #0d1b2a, #1b263b);
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid #415a77;
        margin: 1.5rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    
    .answer-box h4 {
        color: #00d9a5;
        font-family: 'Outfit', sans-serif;
        margin-bottom: 1rem;
    }
    
    .answer-text {
        color: #e0e1dd;
        line-height: 1.8;
        font-size: 1.05rem;
    }
    
    /* Source cards */
    .source-card {
        background: linear-gradient(145deg, #1a1a2e, #252542);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 3px solid #778da9;
    }
    
    .source-card code {
        color: #a2d2ff;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
    }
    
    /* Stats badges */
    .stat-badge {
        background: linear-gradient(135deg, #e94560, #c73659);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        margin: 0.25rem;
        font-size: 0.9rem;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f1a 100%);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom button */
    .stButton > button {
        background: linear-gradient(135deg, #e94560, #c73659);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        font-weight: 600;
        font-family: 'Outfit', sans-serif;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(233, 69, 96, 0.4);
    }
    
    /* Learning tip */
    .learning-tip {
        background: linear-gradient(145deg, #2d1b4e, #3d2663);
        padding: 1rem 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #9d4edd;
        margin: 1rem 0;
    }
    
    .learning-tip strong {
        color: #c77dff;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'api_key_set' not in st.session_state:
        st.session_state.api_key_set = False
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = 0
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []


def initialize_pipeline(api_key: Optional[str] = None):
    """Initialize or update the RAG pipeline."""
    from src.rag_pipeline import RAGPipeline
    
    if st.session_state.pipeline is None:
        with st.spinner("🔄 Initializing AI components..."):
            st.session_state.pipeline = RAGPipeline(groq_api_key=api_key)
    elif api_key and not st.session_state.api_key_set:
        st.session_state.pipeline.set_api_key(api_key)
        st.session_state.api_key_set = True


def render_header():
    """Render the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>📄 Smart Document Q&A Assistant</h1>
        <p>Upload documents and ask questions in natural language. Powered by RAG (Retrieval-Augmented Generation).</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar with settings and info."""
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # API Key input
        st.markdown("### 🔑 API Key")
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            help="Get your FREE key at https://console.groq.com/keys"
        )
        
        if api_key:
            if st.button("✅ Set API Key"):
                initialize_pipeline(api_key)
                if st.session_state.pipeline and st.session_state.pipeline.llm:
                    st.session_state.api_key_set = True
                    st.success("API key configured!")
                else:
                    st.error("Invalid API key")
        
        st.markdown("---")
        
        # Model selection
        st.markdown("### 🤖 Model Settings")
        model = st.selectbox(
            "LLM Model",
            ["llama-3.1-8b-instant", "llama-3.1-70b-versatile", "mixtral-8x7b-32768", "gemma2-9b-it"],
            help="Choose the language model for answering questions"
        )
        
        temperature = st.slider(
            "Temperature",
            0.0, 1.0, 0.3,
            help="Lower = more focused, Higher = more creative"
        )
        
        n_results = st.slider(
            "Context Documents",
            1, 10, 3,
            help="Number of document chunks to use as context"
        )
        
        st.markdown("---")
        
        # Chunk settings
        st.markdown("### 📄 Document Settings")
        chunk_size = st.slider(
            "Chunk Size",
            200, 2000, 1000,
            help="Size of text chunks (in characters)"
        )
        
        chunk_overlap = st.slider(
            "Chunk Overlap",
            0, 500, 200,
            help="Overlap between chunks"
        )
        
        st.markdown("---")
        
        # Stats
        if st.session_state.pipeline:
            stats = st.session_state.pipeline.get_stats()
            st.markdown("### 📊 Statistics")
            st.markdown(f"""
            <span class="stat-badge">📚 {stats['document_count']} chunks</span>
            <span class="stat-badge">{'✅ LLM Ready' if stats['llm_configured'] else '⚠️ No LLM'}</span>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Learning resources
        st.markdown("### 📚 Learning Resources")
        st.markdown("""
        - [What is RAG?](https://www.pinecone.io/learn/retrieval-augmented-generation/)
        - [LangChain Docs](https://python.langchain.com/)
        - [ChromaDB Guide](https://docs.trychroma.com/)
        - [Groq Console](https://console.groq.com/)
        """)
        
        return {
            "model": model,
            "temperature": temperature,
            "n_results": n_results,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap
        }


def render_upload_section(settings: dict):
    """Render the document upload section."""
    st.markdown("## 📤 Upload Documents")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_files = st.file_uploader(
            "Choose files to upload",
            type=['pdf', 'txt', 'docx'],
            accept_multiple_files=True,
            help="Upload PDF, TXT, or DOCX files"
        )
        
        if uploaded_files:
            if st.button("🚀 Process Documents", type="primary"):
                initialize_pipeline()
                
                with st.spinner("Processing documents..."):
                    total_chunks = 0
                    for file in uploaded_files:
                        chunks = st.session_state.pipeline.add_document(
                            file,
                            chunk_size=settings['chunk_size'],
                            chunk_overlap=settings['chunk_overlap']
                        )
                        total_chunks += chunks
                        st.session_state.documents_loaded += 1
                    
                    st.markdown(f"""
                    <div class="success-card">
                        <h4>✅ Documents Processed!</h4>
                        <p>Added <strong>{total_chunks}</strong> chunks from <strong>{len(uploaded_files)}</strong> file(s) to the knowledge base.</p>
                    </div>
                    """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="learning-tip">
            <strong>💡 Learning Tip:</strong><br>
            Documents are split into "chunks" because:
            <ul>
                <li>LLMs have token limits</li>
                <li>Smaller chunks = precise retrieval</li>
                <li>Overlap prevents context loss</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


def render_qa_section(settings: dict):
    """Render the Q&A section."""
    st.markdown("## 💬 Ask Questions")
    
    # Check if ready
    if not st.session_state.pipeline:
        initialize_pipeline()
    
    stats = st.session_state.pipeline.get_stats()
    
    if stats['document_count'] == 0:
        st.markdown("""
        <div class="warning-card">
            <h4>⚠️ No Documents Loaded</h4>
            <p>Please upload some documents first to start asking questions.</p>
        </div>
        """, unsafe_allow_html=True)
        return
    
    if not stats['llm_configured']:
        st.markdown("""
        <div class="warning-card">
            <h4>⚠️ API Key Required</h4>
            <p>Please add your Groq API key in the sidebar to enable Q&A.</p>
            <p>Get your FREE key at: <a href="https://console.groq.com/keys" target="_blank">console.groq.com</a></p>
        </div>
        """, unsafe_allow_html=True)
        return
    
    # Question input
    question = st.text_input(
        "Ask a question about your documents:",
        placeholder="e.g., What are the main topics discussed in this document?"
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        ask_button = st.button("🔍 Ask", type="primary")
    
    if ask_button and question:
        with st.spinner("🤔 Thinking..."):
            # Update model if changed
            if settings['model'] != st.session_state.pipeline.llm.model:
                st.session_state.pipeline.llm.model = settings['model']
            
            answer, sources = st.session_state.pipeline.ask(
                question,
                n_context_docs=settings['n_results'],
                temperature=settings['temperature']
            )
        
        # Display answer
        st.markdown(f"""
        <div class="answer-box">
            <h4>💡 Answer</h4>
            <div class="answer-text">{answer}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Display sources
        if sources:
            st.markdown("### 📚 Source Documents")
            for i, doc in enumerate(sources):
                source = doc.metadata.get('source', 'Unknown')
                chunk_idx = doc.metadata.get('chunk_index', '?')
                
                with st.expander(f"📄 Source {i+1}: {source} (Chunk {chunk_idx})"):
                    st.markdown(f"""
                    <div class="source-card">
                        <code>{doc.page_content}</code>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Save to history
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer
        })
    
    # Show chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown("### 📜 Chat History")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history[-5:])):
            with st.expander(f"Q: {chat['question'][:50]}..."):
                st.markdown(f"**Question:** {chat['question']}")
                st.markdown(f"**Answer:** {chat['answer']}")


def render_learning_section():
    """Render educational content about RAG."""
    st.markdown("## 📖 How It Works")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>1️⃣ Document Processing</h4>
            <p>Your documents are split into smaller chunks and converted to numerical vectors (embeddings) using AI models.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>2️⃣ Semantic Search</h4>
            <p>When you ask a question, we find the most relevant chunks by comparing vector similarity - not just keywords!</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>3️⃣ AI Generation</h4>
            <p>The relevant chunks are sent to an LLM along with your question to generate an accurate, contextual answer.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="learning-tip">
        <strong>🎯 RAG vs Traditional Chatbots:</strong><br>
        Traditional chatbots only know their training data. RAG systems can answer questions about YOUR documents 
        by retrieving relevant information first, then generating answers. This is why it's called 
        <em>Retrieval-Augmented Generation</em>!
    </div>
    """, unsafe_allow_html=True)


def main():
    """Main application entry point."""
    init_session_state()
    render_header()
    
    # Sidebar settings
    settings = render_sidebar()
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["📤 Upload & Process", "💬 Ask Questions", "📖 Learn"])
    
    with tab1:
        render_upload_section(settings)
    
    with tab2:
        render_qa_section(settings)
    
    with tab3:
        render_learning_section()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #778da9; padding: 1rem;">
        <p>🚀 Built for learning AI/ML | Using LangChain, ChromaDB, and Groq</p>
        <p>Made with ❤️ as a portfolio project</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

