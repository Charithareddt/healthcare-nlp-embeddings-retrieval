import pandas as pd
import joblib
from pathlib import Path
import numpy as np
from src.preprocess import clean_text

DATA_PATH = Path("data/raw/clinical_notes.csv")
MODEL_DIR = Path("models")

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))

def retrieve(query: str, top_k: int = 3):
    df = pd.read_csv(DATA_PATH)
    df["text_clean"] = df["text"].astype(str).apply(clean_text)

    encoder = joblib.load(MODEL_DIR / "encoder.joblib")
    docs = df["text_clean"].tolist()

    doc_emb = encoder.encode(docs, normalize_embeddings=True)
    q_emb = encoder.encode([clean_text(query)], normalize_embeddings=True)[0]

    sims = [cosine_sim(q_emb, e) for e in doc_emb]
    top_idx = np.argsort(sims)[::-1][:top_k]

    results = []
    for i in top_idx:
        results.append({"text": df.loc[i, "text"], "label": df.loc[i, "label"], "score": float(sims[i])})
    return results

if __name__ == "__main__":
    q = "patient has cough and breathing difficulty"
    res = retrieve(q, top_k=3)
    print("Query:", q)
    for r in res:
        print("-", r)
