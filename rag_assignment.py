# ================================
# RAG SYSTEM 
# ================================

import numpy as np
import faiss
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# -------------------------------
# CONFIG
# -------------------------------
PDF_PATH = "The Intelligent Investor.pdf"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 7

# -------------------------------
# SET API KEY
# -------------------------------
genai.configure(api_key="AIzaSyAcIrC6RPMVmRAJKW_Y5Jgehhji6rcBBXU")

model = genai.GenerativeModel("gemini-2.5-flash")

# -------------------------------
# STEP 1: LOAD PDF
# -------------------------------
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# -------------------------------
# STEP 2: CHUNKING
# -------------------------------
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks

# -------------------------------
# STEP 3: EMBEDDINGS
# -------------------------------
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(chunks):
    return np.array(embedding_model.encode(chunks))

# -------------------------------
# STEP 4: FAISS
# -------------------------------
def create_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# -------------------------------
# STEP 5: RETRIEVAL
# -------------------------------
def retrieve(query, index, chunks, k=3):
    query_emb = embedding_model.encode([query])
    D, I = index.search(np.array(query_emb), k)
    return [chunks[i] for i in I[0]]

# -------------------------------
# STEP 6: GEMINI GENERATION
# -------------------------------
def generate_answer(query, context):
    prompt = f"""
You are an expert assistant.

Rules:
- Answer ONLY using the context
- Combine information from multiple parts
- Explain clearly in 2–4 sentences
- If not found, say: "Not found in document"

Context:
{context}

Question:
{query}
"""

    response = model.generate_content(prompt)
    return response.text

# -------------------------------
# MAIN
# -------------------------------
def main():
    print("\n📥 Loading PDF...")
    text = load_pdf(PDF_PATH)

    print("\n✂️ Chunking...")
    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    print("Total chunks:", len(chunks))

    print("\n🔢 Creating embeddings...")
    embeddings = create_embeddings(chunks)

    print("\n📦 Creating FAISS index...")
    index = create_index(embeddings)

    # ---------------------------
    # SHOW FOR ASSIGNMENT
    # ---------------------------
    print("\n📊 SAMPLE CHUNKS:")
    for i in range(2):
        print(f"\nChunk {i}:\n", chunks[i][:300])

    print("\n📊 SAMPLE EMBEDDINGS:")
    for i in range(2):
        print(f"\nEmbedding {i} (first 10 values):\n", embeddings[i][:10])

    # ---------------------------
    # REQUIRED QUESTIONS
    # ---------------------------
    questions = [
        "how to deal with brokerage houses?",
        "what is theory of diversification?",
        "how to become intelligent investor?",
        "how to do business valuation?",
        "what is putting all eggs in one basket analogy?"
    ]

    print("\n🚀 RUNNING QUERIES...\n")

    for q in questions:
        print("=" * 60)
        print(f"\n❓ QUESTION: {q}")

        relevant_chunks = retrieve(q, index, chunks, TOP_K)
        context = "\n".join(relevant_chunks)

        print("\n📚 RETRIEVED CONTEXT:\n")
        print(context[:1000])

        answer = generate_answer(q, context)

        print("\n✅ ANSWER:\n")
        print(answer)
        print("\n")

if __name__ == "__main__":
    main()