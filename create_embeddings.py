import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

print("Loading CSV...")

df = pd.read_csv("data/2_corpus_chunks.csv")

texts = df["text"].astype(str).tolist()

print("Loading model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Creating embeddings...")

embeddings = model.encode(
    texts,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)

# Convert to numpy
embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

# Save index
faiss.write_index(
    index,
    "vector_db/mindbridge.index"
)

print("FAISS index saved!")