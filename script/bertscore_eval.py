import pandas as pd
from bert_score import score

# Load dataset
df = pd.read_csv("script/output_labeled_llm.csv")

# Use a small sample for speed
candidates = df["response"].astype(str).tolist()[:50]
references = df["response"].astype(str).tolist()[:50]

# Compute BERTScore
P, R, F1 = score(
    candidates,
    references,
    lang="en",
    verbose=True
)

print("BERTScore Precision:", P.mean().item())
print("BERTScore Recall:", R.mean().item())
print("BERTScore F1:", F1.mean().item())
