import os
import chromadb
from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ── Step 1: Set up embedding model ────────────────────────────────────────────
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ── Step 2: Set up ChromaDB ────────────────────────────────────────────────────
client = chromadb.PersistentClient(path="./chroma_data")

try:
    client.delete_collection("day3_docs")
except:
    pass

collection = client.get_or_create_collection(
    name="day3_docs",
    metadata={"hnsw:space": "cosine"}
)

knowledge_chunks = [
    "The company was founded in 2010 by Alice Johnson and Bob Smith in San Francisco.",
    "The annual revenue for 2023 was $4.2 million, a 30% increase from 2022.",
    "The company offers three products: DataSync, CloudBridge, and QueryBot.",
    "QueryBot is an AI-powered tool for natural language database queries.",
    "The refund policy allows returns within 30 days of purchase with a valid receipt.",
    "Customer support is available Monday to Friday, 9am to 6pm Pacific Time.",
]

embeddings = embed_model.encode(knowledge_chunks).tolist()
collection.add(
    ids=[f"doc_{i}" for i in range(len(knowledge_chunks))],
    embeddings=embeddings,
    documents=knowledge_chunks,
)
print(f"Indexed {len(knowledge_chunks)} chunks.\n")

# ── Step 3: RAG function ───────────────────────────────────────────────────────
def rag_answer(user_question: str, collection, embed_model, n_chunks: int = 3):
    query_vector = embed_model.encode([user_question]).tolist()
    results = collection.query(query_embeddings=query_vector, n_results=n_chunks)
    retrieved_chunks = results["documents"][0]

    context = "\n\n".join(
        f"[Source {i+1}]: {chunk}"
        for i, chunk in enumerate(retrieved_chunks)
    )

    prompt = f"""You are a helpful assistant that answers questions strictly based on the provided context.
If the answer is not found in the context, respond with "I don't have that information in the provided documents."
Do not use any knowledge outside the context below.

Context:
{context}

Question: {user_question}

Answer:"""

    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content, retrieved_chunks

# ── Step 4: Test questions ─────────────────────────────────────────────────────
test_questions = [
    "Who founded the company?",
    "What is QueryBot?",
    "What is the return policy?",
    "What is the company's office address?",
]

for question in test_questions:
    print(f"Q: {question}")
    try:
        answer, sources = rag_answer(question, collection, embed_model)
        print(f"A: {answer.strip()}")
        print("Retrieved chunks used:")
        for s in sources:
            print(f"  → {s[:80]}...")
    except Exception as e:
        print(f"ERROR: {e}")
    print("-" * 60)