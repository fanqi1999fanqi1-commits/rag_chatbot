import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()

from groq import Groq

def get_client():
    key = os.environ.get("GROQ_API_KEY", "")
    return Groq(api_key=key)


# ─────────────────────────────────────────────
# Free local embeddings using sentence-transformers
# ─────────────────────────────────────────────
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


# ─────────────────────────────────────────────
# Simple in-memory vector store
# ─────────────────────────────────────────────
class VectorStore:
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.metadata = []

    def add_documents(self, chunks, source="uploaded"):
        embedder = get_embedder()
        print(f"  Embedding {len(chunks)} chunks from '{source}'...")
        vecs = embedder.encode(chunks, show_progress_bar=False)
        for i, (chunk, vec) in enumerate(zip(chunks, vecs)):
            self.documents.append(chunk)
            self.embeddings.append(vec)
            self.metadata.append({"source": source, "chunk": i})
        print(f"  Done. Total chunks: {len(self.documents)}")

    def search(self, query, top_k=4):
        if not self.embeddings:
            return []
        embedder = get_embedder()
        query_vec = embedder.encode([query])[0]
        scores = [
            np.dot(query_vec, emb) / (np.linalg.norm(query_vec) * np.linalg.norm(emb) + 1e-9)
            for emb in self.embeddings
        ]
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0.25:
                results.append({
                    "text": self.documents[idx],
                    "score": float(scores[idx]),
                    "source": self.metadata[idx]["source"]
                })
        return results

    def is_empty(self):
        return len(self.documents) == 0

    def clear(self):
        self.documents = []
        self.embeddings = []
        self.metadata = []


# ─────────────────────────────────────────────
# Text chunking helpers
# ─────────────────────────────────────────────
def chunk_text(text, chunk_size=500, overlap=80):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i: i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return [c for c in chunks if len(c.strip()) > 50]


def load_text_file(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf_file(filepath):
    try:
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        text = ""
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
        return text
    except ImportError:
        return "Error: run: pip install pypdf"


# ─────────────────────────────────────────────
# RAG Chat — yields (token, sources) tuples
# ─────────────────────────────────────────────
def rag_chat(user_message, vector_store, conversation_history, system_prompt=""):
    client = get_client()
    sources_used = []
    context_block = ""

    if not vector_store.is_empty():
        results = vector_store.search(user_message, top_k=4)
        if results:
            context_parts = []
            seen_sources = set()
            for r in results:
                context_parts.append(r["text"])
                seen_sources.add(r["source"])
            context_block = "\n\n---\n\n".join(context_parts)
            sources_used = list(seen_sources)

    base_system = system_prompt or (
        "You are a helpful, knowledgeable assistant. "
        "Answer clearly and concisely. If you don't know something, say so."
    )

    if context_block:
        full_system = (
            f"{base_system}\n\n"
            "Use the following retrieved context to answer the user's question. "
            "If the context is relevant, prioritize it. "
            "If it's not relevant, answer from your general knowledge.\n\n"
            f"=== RETRIEVED CONTEXT ===\n{context_block}\n=== END CONTEXT ==="
        )
    else:
        full_system = base_system

    messages = [{"role": "system", "content": full_system}]
    messages += conversation_history[-12:]
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",   # free, fast, very capable
        messages=messages,
        temperature=0.7,
        max_tokens=1024,
        stream=True
    )

    for chunk in response:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta, sources_used

    yield None, sources_used
