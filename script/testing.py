import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ===== CONFIG =====
MODEL_NAME =  "gpt2"  
MAX_SAMPLES = 10   # keep small to avoid slow run

# ==================

print("Loading dataset...")
df = pd.read_csv("script\output_conversations_context_response.csv")

texts = df["response"].astype(str).tolist()[:MAX_SAMPLES]

print(f"Computing perplexity on {len(texts)} samples")

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.eval()

# Tokenize
inputs = tokenizer(
    texts,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=256
)

with torch.no_grad():
    outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss

perplexity = torch.exp(loss)

print("Perplexity:", perplexity.item())
