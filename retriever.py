import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load CSV
df = pd.read_csv("data/2_corpus_chunks.csv")

texts = df["text"].astype(str).tolist()
chunk_ids = df["chunk_id"].tolist()

# Load model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Load FAISS index
index = faiss.read_index(
    "vector_db/mindbridge.index"
)

def retrieve(query, k=3):

    query_embedding = model.encode([query])

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        k
    )

    results = []

    for idx in indices[0]:

        results.append({
            "chunk_id": chunk_ids[idx],
            "text": texts[idx]
        })

    return results


question = "I feel lonely at university"

results = retrieve(question)

for r in results:
    print("\n")
    print(r["chunk_id"])
    print(r["text"][:200])