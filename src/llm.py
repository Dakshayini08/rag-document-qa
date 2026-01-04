"""
🤖 LLM (Large Language Model) Module
====================================
This module handles interaction with language models.

WHAT YOU'LL LEARN:
- How to use LLM APIs
- Prompt engineering basics
- The RAG prompt pattern

📚 KEY CONCEPT - LLM APIs:
Instead of running huge models locally (needs expensive GPUs),
we use APIs to access powerful models in the cloud.

GROQ: We use Groq because:
- FREE tier available
- Very fast (special hardware)
- Access to open-source models (Llama, Mixtral)
"""

import os
from typing import List, Optional
from langchain.schema import Document


class LLMClient:
    """
    Client for interacting with LLMs via Groq API.
    
    📚 LEARNING POINT:
    Groq provides API access to open-source models:
    - llama-3.1-8b-instant: Meta's Llama 3 (8B parameters)
    - llama-3.1-70b-versatile: Larger, more capable Llama 3
    - mixtral-8x7b-32768: Mistral's mixture of experts model
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "llama-3.1-8b-instant"
    ):
        """
        Initialize the LLM client.
        
        Args:
            api_key: Groq API key (or set GROQ_API_KEY env variable)
            model: Model to use
        """
        from groq import Groq
        
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "❌ GROQ_API_KEY not found!\n"
                "   Get your FREE API key at: https://console.groq.com/keys\n"
                "   Then set it as environment variable or pass to this function."
            )
        
        self.client = Groq(api_key=self.api_key)
        self.model = model
        print(f"✅ LLM Client initialized with model: {model}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024
    ) -> str:
        """
        Generate a response from the LLM.
        
        📚 LEARNING POINT - TEMPERATURE:
        - temperature=0: Deterministic, always same output
        - temperature=0.7: Balanced creativity and consistency
        - temperature=1.0+: More random/creative
        
        For factual Q&A, use lower temperature (0.3-0.5)
        For creative tasks, use higher temperature (0.7-1.0)
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content
    
    def answer_with_context(
        self,
        question: str,
        context_docs: List[Document],
        temperature: float = 0.3
    ) -> str:
        """
        Answer a question using retrieved context documents.
        
        📚 LEARNING POINT - RAG PROMPT PATTERN:
        The key to RAG is the prompt structure:
        1. System prompt: Set the AI's role and rules
        2. Context: Provide the retrieved documents
        3. Question: The user's actual question
        
        This ensures the AI answers based on YOUR documents,
        not just its training data!
        """
        
        # Build context string from documents
        context_parts = []
        for i, doc in enumerate(context_docs):
            source = doc.metadata.get('source', 'Unknown')
            context_parts.append(f"[Document {i+1} - Source: {source}]\n{doc.page_content}")
        
        context_text = "\n\n".join(context_parts)
        
        # System prompt defines the AI's behavior
        system_prompt = """You are a helpful assistant that answers questions based on the provided context documents.

IMPORTANT RULES:
1. ONLY use information from the provided context to answer
2. If the context doesn't contain the answer, say "I don't have enough information in the provided documents to answer this question."
3. Be concise but thorough
4. If you quote from the documents, mention which document number
5. Don't make up information that isn't in the context"""

        # User prompt with context and question
        user_prompt = f"""Context Documents:
{context_text}

---

Question: {question}

Please answer the question based ONLY on the context provided above."""

        return self.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=temperature
        )


def create_llm_client(api_key: Optional[str] = None, model: str = "llama-3.1-8b-instant") -> LLMClient:
    """
    Factory function to create an LLM client.
    
    Available models on Groq (free tier):
    - "llama-3.1-8b-instant": Fast, good for most tasks
    - "llama-3.1-70b-versatile": More capable, slower
    - "mixtral-8x7b-32768": Good for longer contexts
    - "gemma2-9b-it": Google's Gemma model
    """
    return LLMClient(api_key=api_key, model=model)

