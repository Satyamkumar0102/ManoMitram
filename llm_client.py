# llm_client.py — Chat Router + Mistral + RAG Integration
import os, requests, json, time
from typing import List, Optional
from dotenv import load_dotenv

from rag_retriever import retrieve_top_chunks
from models_rag_enabled import log_retrieval

load_dotenv(override=True)

HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct:cerebras")
LLM_MODE = (os.getenv("LLM_MODE", "chat") or "chat").lower()  # "chat" | "mistral"

CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}" if HF_TOKEN else "",
    "Content-Type": "application/json",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

SAFE_PREFIX = (
    "I'm here with you. I’m not a doctor, but I can offer supportive guidance. "
    "If you’re in immediate danger or considering self-harm, please contact your local emergency number "
    "or a trusted person nearby.\n\n"
)
CRISIS_KEYWORDS = ["suicide", "kill myself", "self-harm", "end my life"]

def _log(msg: str):
    print(f"[llm_client] {msg}")

def _crisis_guard(text: str) -> Optional[str]:
    t = (text or "").lower()
    if any(k in t for k in CRISIS_KEYWORDS):
        return (SAFE_PREFIX +
                "I’m really sorry you’re going through this. You’re not alone. "
                "In India, consider Kiran helpline: 1800-599-0019 (24x7). "
                "Would you like to share what made you feel this way?")
    return None

SYSTEM_PROMPT = (
    "You are ManoMitram, an empathetic mental health companion. "
    "Be supportive, validating, concise, and safe. Avoid medical claims or diagnoses. "
    "Offer 1–2 short, practical coping steps. If the user implies crisis, encourage contacting trusted people and helplines. "
    "Keep replies to ~5–8 short sentences and end with a gentle question."
)

print("[llm_client] HF_TOKEN set:", bool(HF_TOKEN))
print("[llm_client] LLM_MODE:", LLM_MODE)
print("[llm_client] MODEL:", HF_MODEL_ID)
print("[llm_client] CHAT_URL:", CHAT_URL if LLM_MODE == "chat"
      else f"https://router.huggingface.co/hf-inference/models/{HF_MODEL_ID}")


# ---------------- Helper for OpenAI-style messages ----------------
def _build_openai_messages(full_user_message: str, history: Optional[List[dict]]) -> List[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for turn in history[-6:]:
            role = (turn.get("role") or "").strip()
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                msgs.append({"role": role, "content": content})

    msgs.append({"role": "user", "content": full_user_message})
    return msgs


# ---------------- Mistral Chat Template Builder ----------------
def _as_mistral_chat(messages: List[dict]) -> str:
    system = next((m["content"] for m in messages if m.get("role") == "system"), SYSTEM_PROMPT)
    parts = [f"<s>[SYSTEM]\n{system}\n[/SYSTEM]\n"]
    for m in messages:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"[INST]\n{content}\n[/INST]\n")
        elif role == "assistant":
            parts.append(content + "\n</s>\n")
    return "".join(parts)


# ---------------- HuggingFace Chat Router ----------------
def _call_chat_router(full_user_message: str, history: Optional[List[dict]]) -> str:
    if not HF_TOKEN:
        raise RuntimeError("Missing HF token.")

    messages = _build_openai_messages(full_user_message, history)
    payload = {
        "model": HF_MODEL_ID,
        "messages": messages,
        "temperature": 0.6,
        "top_p": 1.0,
        "max_tokens": 512,
        "stop": ["\n\nUser:"],
    }

    for attempt in range(2):
        _log(f"POST {CHAT_URL}")
        r = requests.post(CHAT_URL, headers=HEADERS, json=payload, timeout=60)
        _log(f"HF POST status={r.status_code}")
        _log(f"HF response head: {r.text[:800]}")
        if r.status_code == 200:
            data = r.json()
            return (data["choices"][0]["message"]["content"] or "").strip()

        if r.status_code in (503, 529) or "loading" in r.text.lower():
            time.sleep(1.5)
            continue

        raise RuntimeError(f"HF error {r.status_code}: {r.text[:800]}")

    raise RuntimeError("Chat router retries exhausted.")


# ---------------- Mistral Text Generation ----------------
def _call_mistral_tg(full_user_message: str, history: Optional[List[dict]]) -> str:
    if not HF_TOKEN:
        raise RuntimeError("Missing HF token.")

    messages = _build_openai_messages(full_user_message, history)
    prompt = _as_mistral_chat(messages)
    url = f"https://router.huggingface.co/hf-inference/models/{HF_MODEL_ID}"

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 220,
            "temperature": 0.7,
            "top_p": 0.9,
            "return_full_text": False,
            "repetition_penalty": 1.15,
            "stop": ["</s>", "[INST]", "[/INST]", "[SYSTEM]", "[/SYSTEM]"],
        },
    }

    for attempt in range(2):
        _log(f"POST {url}")
        r = requests.post(url, headers=HEADERS, json=payload, timeout=60)
        _log(f"HF status={r.status_code}")
        _log(f"HF head={r.text[:800]}")
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list):
                return (data[0].get("generated_text") or "").strip()
            return (data.get("generated_text") or "").strip()

        if r.status_code in (503, 529) or "loading" in r.text.lower():
            time.sleep(1.5)
            continue

        raise RuntimeError(f"Mistral error {r.status_code}: {r.text[:800]}")

    raise RuntimeError("Mistral retries exhausted.")


# ====================================================================
#                      RAG-ENABLED generate_reply()
# ====================================================================
def generate_reply(
    user_text: str,
    history: Optional[List[dict]] = None,
    conversation_id: Optional[str] = None,
    turn_index: Optional[int] = None
) -> str:

    # ---------- Crisis Gate ----------
    crisis = _crisis_guard(user_text)
    if crisis:
        return crisis

    # ---------- RAG Retrieval ----------
    retrieved = retrieve_top_chunks(user_text, top_k=3)
    print("[RAG] Retrieved chunks:", retrieved)

    retrieved_text = "\n".join([f"- {c['text']}" for c in retrieved]) if retrieved else ""

    log_retrieval(
        conversation_id=conversation_id,
        turn_index=turn_index,
        query_text=user_text,
        retrieved=retrieved
    )

    # ---------- Build RAG-Augmented User Input ----------
    if retrieved_text:
        rag_context = (
            "Here is relevant knowledge to help you respond meaningfully:\n"
            f"{retrieved_text}\n\n"
            "Use this information to improve accuracy and safety. Do NOT mention these chunks explicitly."
        )
        full_user_message = f"{rag_context}\n\nUser question: {user_text}"
    else:
        full_user_message = user_text

    # ---------- Route to selected model ----------
    if LLM_MODE == "mistral":
        return _call_mistral_tg(full_user_message, history)

    return _call_chat_router(full_user_message, history)
