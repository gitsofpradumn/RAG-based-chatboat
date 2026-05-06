import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests

# 🔹 Load embeddings once
df = joblib.load('embeddings.joblib')


# 🔹 Create embedding using Ollama
def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    return r.json()["embeddings"]


# 🔹 Call LLM
def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        # 🔁 Change model here if needed
        "model": "llama3.2",   # ⭐ Recommended for better answers
        # "model": "gemma:2b", # ⚡ Faster but less detailed
        "prompt": prompt,
        "stream": False
    })
    return r.json()["response"]


# 🔥 MAIN FUNCTION (used by Streamlit)
def ask_question(incoming_query):

    # 🔹 Step 1: Embed user query
    question_embedding = create_embedding([incoming_query])[0]

    # 🔹 Step 2: Compute similarity
    similarities = cosine_similarity(
        np.vstack(df['embedding']),
        [question_embedding]
    ).flatten()

    # 🔹 Step 3: Get top results
    top_results = 10
    max_indx = similarities.argsort()[::-1][:top_results]

    new_df = df.loc[max_indx]

    # 🔥 FIX 1: Remove duplicate videos
    new_df = new_df.drop_duplicates(subset=["number"])

    # 🔹 Convert to JSON
    context_data = new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")

    # 🔥 FINAL PROMPT (balanced: detailed + grounded)
    prompt = f"""
You are an AI assistant for a web development course.

RULES:
- Use the provided data as primary source
- Do NOT hallucinate unrelated information
- Do NOT repeat videos
- Keep answers clear, structured, and slightly detailed
- Explain like a teacher (not too short)

-------------------------
DATA:
{context_data}
-------------------------

User Question:
{incoming_query}

-------------------------

Instructions:

If the question is conceptual (like "what is CSS"):
- First explain the concept clearly in 6–10 lines
- Then support it using course videos (mention video number + timestamp)

If the question is about course:
- List topics clearly (no repetition)

If the question is specific:
- Give proper explanation
- Mention video reference

If unrelated:
Say: "I can only answer questions related to this course.i am trained to a limited data set"

Answer:
"""

    # 🔹 Step 4: Get response
    response = inference(prompt)

    return response