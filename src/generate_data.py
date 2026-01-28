import pandas as pd
from pathlib import Path
from src.utils import ensure_dir

DATA_PATH = Path("data/raw/clinical_notes.csv")

def build_dataset() -> pd.DataFrame:
    base = [
        ("patient reports chest pain and shortness of breath", "cardio"),
        ("elevated blood pressure and palpitations noted", "cardio"),
        ("history of myocardial infarction, follow-up visit", "cardio"),
        ("wheezing, cough, and difficulty breathing", "respiratory"),
        ("asthma exacerbation, prescribed inhaler", "respiratory"),
        ("pneumonia suspected with fever and cough", "respiratory"),
        ("high glucose levels and insulin adjustment", "endocrine"),
        ("thyroid panel abnormal, fatigue and weight gain", "endocrine"),
        ("type 2 diabetes follow-up with diet counseling", "endocrine"),
        ("joint pain and swelling in knees", "ortho"),
        ("lower back pain after lifting heavy object", "ortho"),
        ("arthritis symptoms worsening over months", "ortho"),
        ("abdominal pain with nausea and reflux", "gastro"),
        ("gallbladder ultrasound recommended", "gastro"),
        ("diarrhea and dehydration, supportive care", "gastro"),
        ("headache and dizziness, neuro exam normal", "neuro"),
        ("migraine history, medication refill", "neuro"),
        ("numbness in hand, possible neuropathy", "neuro"),
    ]

    # Expand dataset by lightly varying the text (still synthetic)
    expanded = []
    for i in range(8):  # 18 * 8 = 144 samples
        for text, label in base:
            expanded.append((f"{text} (visit {i+1})", label))

    df = pd.DataFrame(expanded, columns=["text", "label"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


if __name__ == "__main__":
    ensure_dir(DATA_PATH.parent)
    df = build_dataset()
    df.to_csv(DATA_PATH, index=False)
    print("Saved:", DATA_PATH)
