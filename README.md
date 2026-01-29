# Healthcare NLP: Embeddings and Semantic Retrieval
This project demonstrates a practical healthcare NLP workflow using transformer-based embeddings for text classification and semantic retrieval.
It focuses on core NLP patterns commonly used in healthcare data teams, such as organizing clinical text and finding relevant information based on meaning rather than keywords.
# What this project includes
-- Classification of healthcare text into clinical categories  
-- Transformer-based sentence embeddings  
-- Embedding-based semantic search using cosine similarity  
# Why this matters
-- Healthcare teams often work with large volumes of unstructured text.  
-- Embedding-based NLP techniques help improve categorization, search, and downstream analytics.
# How to run
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.generate_data
python -m src.train_classifier
python -m src.embed_retrieve
# Data disclaimer
All data in this repository is fully synthetic and created for demonstration purposes only.  
No patient data, PHI, or proprietary employer information is used.

