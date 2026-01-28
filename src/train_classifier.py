import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sentence_transformers import SentenceTransformer
from src.preprocess import clean_text
from src.utils import ensure_dir

DATA_PATH = Path("data/raw/clinical_notes.csv")
MODEL_DIR = Path("models")
OUT_PATH = Path("data/outputs/classification_report.txt")

def main():
    df = pd.read_csv(DATA_PATH)
    df["text_clean"] = df["text"].astype(str).apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text_clean"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )

    # Transformer-based embeddings (BERT-style sentence model)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    Xtr = encoder.encode(X_train.tolist(), normalize_embeddings=True)
    Xte = encoder.encode(X_test.tolist(), normalize_embeddings=True)

    clf = LogisticRegression(max_iter=2000)
    clf.fit(Xtr, y_train)

    preds = clf.predict(Xte)
    report = classification_report(y_test, preds)

    ensure_dir(MODEL_DIR)
    joblib.dump(clf, MODEL_DIR / "clf.joblib")
    joblib.dump(encoder, MODEL_DIR / "encoder.joblib")

    ensure_dir(OUT_PATH.parent)
    OUT_PATH.write_text(report)

    print("Saved model to:", MODEL_DIR)
    print("Report:\n", report)

if __name__ == "__main__":
    main()
