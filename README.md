# 📄 Smart Document Q&A Assistant

> A hands-on AI/ML learning project using RAG (Retrieval-Augmented Generation)

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.1.20-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Project Overview

This project teaches you how to build a **production-ready RAG system** that can answer questions about any document you upload. It's perfect for your AI/ML portfolio!

### What is RAG?

**RAG (Retrieval-Augmented Generation)** combines two powerful techniques:
1. **Retrieval**: Finding relevant information from a knowledge base
2. **Generation**: Using an LLM to generate natural language answers

This allows AI to answer questions about YOUR specific documents, not just its training data!

### Skills You'll Learn

| Skill | Description |
|-------|-------------|
| 🔤 **Text Embeddings** | Convert text to vectors for semantic search |
| 🗄️ **Vector Databases** | Store and search document embeddings |
| 🤖 **LLM APIs** | Use language models via APIs |
| 🔗 **AI Pipelines** | Chain multiple AI components together |
| 🌐 **Web Development** | Build beautiful UIs with Streamlit |
| 📄 **Document Processing** | Extract text from PDFs, DOCX, TXT |

---

## 🚀 Quick Start

### Step 1: Clone & Setup Environment

```bash
# Navigate to project directory
cd /home/dakshayini_v/Documents/personal/RAG

# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Get Your FREE API Key

1. Go to [Groq Console](https://console.groq.com/keys)
2. Create a free account
3. Generate an API key
4. Set it as an environment variable:

```bash
export GROQ_API_KEY='your_api_key_here'
```

### Step 3: Run the Application

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501` 🎉

---

## 📁 Project Structure

```
RAG/
├── app.py                    # 🌐 Main Streamlit web application
├── requirements.txt          # 📦 Python dependencies
├── README.md                 # 📖 This file
│
├── src/
│   ├── __init__.py
│   ├── document_processor.py # 📄 Load & chunk documents
│   ├── embeddings.py         # 🧠 Text embedding generation
│   ├── vector_store.py       # 🗄️ ChromaDB vector database
│   ├── llm.py                # 🤖 LLM API integration
│   └── rag_pipeline.py       # 🔗 Complete RAG pipeline
│
└── data/
    └── chroma_db/            # 💾 Persistent vector storage
```

---

## 🧪 Learning Experiments

### Experiment 1: Understanding Embeddings

Run this to see how embeddings capture semantic meaning:

```bash
python -m src.embeddings
```

**What to observe:**
- Similar sentences have similar vector values
- The similarity matrix shows which sentences are related
- "Python programming" is closer to "coding" than to "weather"

### Experiment 2: Vector Search

Run this to understand semantic search:

```bash
python -m src.vector_store
```

**What to observe:**
- Search finds relevant content by MEANING, not keywords
- "How do computers understand text?" matches NLP content
- Even without shared words, related content is found

### Experiment 3: Full RAG Pipeline

Run this for the complete demo:

```bash
python -m src.rag_pipeline
```

---

## 🎓 Key Concepts Explained

### 1. Text Embeddings

Embeddings are numerical representations of text that capture meaning:

```
"happy" → [0.2, 0.8, 0.1, ...]
"joyful" → [0.21, 0.79, 0.12, ...]  # Similar to "happy"!
"sad" → [0.8, 0.1, 0.7, ...]        # Different from "happy"
```

**Why it matters:** This allows computers to understand that "king" and "monarch" mean similar things, even though they share no letters.

### 2. Chunking Strategy

Documents are split into smaller pieces because:
- LLMs have context limits (e.g., 4096 tokens)
- Smaller chunks enable more precise retrieval
- Overlap ensures context isn't lost at boundaries

**Parameters to tune:**
- `chunk_size`: Larger = more context, less precision
- `chunk_overlap`: More overlap = better continuity

### 3. Vector Databases

ChromaDB stores embeddings and enables fast similarity search:

```python
# Store document
vector_store.add(embedding, document)

# Search by similarity
results = vector_store.query(query_embedding, top_k=5)
```

### 4. RAG Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    DOCUMENT INGESTION                        │
│  PDF/TXT → Chunks → Embeddings → Vector Database            │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      QUERY PROCESSING                        │
│  Question → Embedding → Search → Top Chunks                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                     ANSWER GENERATION                        │
│  Chunks + Question → LLM → Contextual Answer                 │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔧 Configuration Options

### Embedding Models

| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| `all-MiniLM-L6-v2` | 80MB | Fast | Good |
| `all-mpnet-base-v2` | 420MB | Medium | Better |
| `paraphrase-multilingual-MiniLM-L12-v2` | 420MB | Medium | Multilingual |

### LLM Models (via Groq)

| Model | Context | Best For |
|-------|---------|----------|
| `llama-3.1-8b-instant` | 8K tokens | General use, fast |
| `llama-3.1-70b-versatile` | 8K tokens | Complex reasoning |
| `mixtral-8x7b-32768` | 32K tokens | Long documents |
| `	gemma2-9b-it` | 8K tokens | Instruction following |

---

## 📊 Add to Your Resume

### Project Description
```
Smart Document Q&A Assistant
- Built a RAG (Retrieval-Augmented Generation) system for document question-answering
- Implemented semantic search using text embeddings and ChromaDB vector database
- Integrated LLM APIs (Groq/Llama3) for natural language generation
- Created interactive web interface with Streamlit
- Technologies: Python, LangChain, ChromaDB, Sentence-Transformers, Streamlit
```

### Skills to Highlight
- Natural Language Processing (NLP)
- Vector Databases & Semantic Search
- LLM API Integration
- AI/ML Pipeline Development
- Full-Stack AI Application Development

---

## 🐛 Troubleshooting

### "GROQ_API_KEY not found"
```bash
export GROQ_API_KEY='your_key_here'
# Or add to your .bashrc/.zshrc for persistence
```

### "Model not found" error
Make sure you're using a valid model name from Groq's free tier.

### Slow embedding generation
The first run downloads the model (~80MB). Subsequent runs are faster.

### ChromaDB errors
Try deleting the `data/chroma_db` folder and restarting.

---

## 📚 Further Learning

1. **LangChain Documentation**: https://python.langchain.com/
2. **ChromaDB Guide**: https://docs.trychroma.com/
3. **Sentence Transformers**: https://www.sbert.net/
4. **Groq Documentation**: https://console.groq.com/docs

### Next Steps
- [ ] Add support for more file types (HTML, Markdown)
- [ ] Implement conversation memory
- [ ] Add document summarization
- [ ] Deploy to cloud (Streamlit Cloud, HuggingFace Spaces)
- [ ] Add authentication for multi-user support

---

## 📄 License

MIT License - feel free to use this project for learning and your portfolio!

---

Made with ❤️ for learning AI/ML

