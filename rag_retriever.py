# rag_retriever.py
"""
Lightweight RAG retriever using HuggingFace Inference API Embeddings.
Currently in placeholder mode — BUT with full debug logs so you can verify
RAG calls from llm_client and the UI.
"""

import os
import requests
from typing import List, Dict, Any

HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY")
EMBED_URL = (
    "https://api-inference.huggingface.co/pipeline/feature-extraction/"
    "sentence-transformers/all-MiniLM-L6-v2"
)

HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

# ---------------------------------------------------
# Cloud embedding function (still unused until full RAG)
# ---------------------------------------------------
def get_embedding(text: str) -> List[float]:
    """
    Sends input text to HuggingFace cloud embeddings.
    Not used yet — full RAG activation will use this.
    """
    print(f"[RAG] Requesting embedding for text: {text[:60]}...")

    payload = {"inputs": text, "options": {"wait_for_model": True}}

    r = requests.post(EMBED_URL, headers=HEADERS, json=payload, timeout=30)

    if r.status_code != 200:
        print("[RAG] HF embedding ERROR:", r.text)
        return []

    print("[RAG] Embedding returned successfully.")
    return r.json()


# ---------------------------------------------------
# DEBUG-ENABLED RETRIEVER (CURRENT MODE)
# ---------------------------------------------------
def retrieve_top_chunks(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Placeholder retrieval — NO actual vector search yet.
    BUT prints full debug logs to confirm RAG pipeline is being hit.
    """

    print("\n=================== RAG DEBUG ===================")
    print(f"[RAG] Query received: '{query}'")
    print(f"[RAG] Requested top_k: {top_k}")
    print("[RAG] Currently using placeholder retrieval (no DB search yet).")
    print("[RAG] Returning empty list.")
    print("=================================================\n")

    return []   # Empty list until real chunk search is enabled.
