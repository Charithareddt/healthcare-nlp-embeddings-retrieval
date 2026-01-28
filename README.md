# Healthcare NLP: Transformer Embeddings + Retrieval + Classification

This project demonstrates an enterprise-style NLP workflow for healthcare text using **transformer-based embeddings**:
- Text classification (clinical note category prediction)
- Embedding-based retrieval (semantic search using cosine similarity)

⚠️ Disclaimer  
This project uses fully synthetic text data and does not contain any PHI or proprietary employer data.

## Why this project
In healthcare settings, teams often need:
- categorization of notes/claims text
- semantic search over internal knowledge or patient note summaries  
This repo demonstrates the building blocks using transformer embeddings.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.generate_data
python -m src.train_classifier
python -m src.embed_retrieve
