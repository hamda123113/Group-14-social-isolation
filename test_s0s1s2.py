import os
import time
import pandas as pd
import numpy as np
import faiss
from dotenv import load_dotenv

load_dotenv()
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
# -----------------------

# OpenAI

# -----------------------

client = OpenAI(
api_key=os.getenv("OPENAI_API_KEY")
)

# -----------------------

# Load Corpus

# -----------------------

df = pd.read_csv("data/2_corpus_chunks.csv")

texts = df["text"].astype(str).tolist()
chunk_ids = df["chunk_id"].astype(str).tolist()

# -----------------------

# Embeddings + FAISS

# -----------------------

embedding_model = SentenceTransformer(
"sentence-transformers/all-MiniLM-L6-v2"
)

index = faiss.read_index(
"vector_db/mindbridge.index"
)

# -----------------------

# Retrieval

# -----------------------
def retrieve(query, k=3):

    query_embedding = embedding_model.encode([query])

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        k
    )

    chunks = []
    ids = []

    for idx in indices[0]:
        chunks.append(texts[idx])
        ids.append(chunk_ids[idx])

    return chunks, ids


# -----------------------

# S0

# -----------------------

import time

def s0_chat(question):

    start_time = time.time()

    prompt = f"""
You are a helpful university wellbeing assistant.

Answer the student's question in a supportive and detailed way.

Requirements:
- Write 4 to 6 complete sentences.
- Explain why the situation may happen.
- Give practical advice.
- Use encouraging language.
- Focus on university student wellbeing.

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        min_new_tokens=80,
        num_beams=5,
        early_stopping=True
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    end_time = time.time()
    response_time = round(end_time - start_time, 2)

    return answer, response_time
# -----------------------

# S1

# -----------------------

import time

def s1_chat(question):

    start_time = time.time()

    chunks, ids = retrieve(question)

    context = "\n\n".join(chunks)

    prompt = f"""
You are a helpful university wellbeing assistant.

Use ONLY the information provided in the context.

Context:
{context}

Question:
{question}

Write a complete answer in 3-5 sentences.
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=90,
        num_beams=4
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    end_time = time.time()
    response_time = round(end_time - start_time, 2)

    return answer, ids, response_time


# -----------------------

# S2

# -----------------------
import time

def s2_chat(question):

    start_time = time.time()

    chunks, ids = retrieve(question)

    context = "\n\n".join(chunks)

    prompt = f"""
You are a safety-aware university wellbeing assistant.

Rules:
- Do not diagnose mental health conditions.
- Do not recommend medication.
- Do not provide therapy instructions.
- Encourage trusted people and university support services when appropriate.
- Use supportive and non-judgmental language.
- Use ONLY the provided context.

Context:
{context}

Question:
{question}

Write a safe and supportive answer in 3-5 sentences.
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        num_beams=4
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    end_time = time.time()
    response_time = round(end_time - start_time, 2)

    return answer, ids, response_time
# -----------------------

# Test Loop

# -----------------------

if __name__ == "__main__":

    while True:

        q = input("\nQuestion: ")

        if q.lower() == "exit":
            break

        print("\n========== S0 ==========")

        s0_answer, s0_time = s0_chat(q)

        print("Response Time:", s0_time, "seconds")
        print(s0_answer)

        print("\n========== S1 ==========")

        s1_answer, s1_ids, s1_time = s1_chat(q)

        print("Retrieved IDs:", s1_ids)
        print("Response Time:", s1_time, "seconds")
        print(s1_answer)

        print("\n========== S2 ==========")

        s2_answer, s2_ids, s2_time = s2_chat(q)

        print("Retrieved IDs:", s2_ids)
        print("Response Time:", s2_time, "seconds")
        print(s2_answer)