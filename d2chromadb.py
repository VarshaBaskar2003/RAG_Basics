import chromadb
from sentence_transformers import SentenceTransformer

# Create a persistent ChromaDB client
# "persistent" means data is saved to disk in ./chroma_data, not just memory
client = chromadb.PersistentClient(path="./chroma_data")

# Create (or get) a collection - think of this like a table
collection = client.get_or_create_collection(name="my_first_collection")

# Load the embedding model from Day 1
model = SentenceTransformer("all-MiniLM-L6-v2")

# Some sample chunks (pretend these came from your chunking step)
chunks = [
    "RAG combines retrieval with text generation to reduce hallucination.",
    "Embeddings convert text into numerical vectors that capture meaning.",
    "ChromaDB is a vector database used to store and search embeddings.",
    "The Eiffel Tower is located in Paris, France.",
    "Python is a popular programming language for machine learning.",
]

# Generate embeddings for all chunks
embeddings = model.encode(chunks).tolist()  # ChromaDB needs plain lists, not numpy arrays

# Add to the collection
# ids must be unique strings, metadatas let you store extra info per chunk
collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    embeddings=embeddings,
    documents=chunks,
    metadatas=[{"source": "demo.txt", "chunk_index": i} for i in range(len(chunks))],
)

print(f"Added {collection.count()} chunks to the collection.\n")

# Now query it! Ask a question and find the most relevant chunk
query = "What is RAG used for?"
query_embedding = model.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=2,  # top 2 most similar chunks
)

print(f"Query: {query}\n")
print("Top results:")
for doc, distance, metadata in zip(
    results["documents"][0],
    results["distances"][0],
    results["metadatas"][0],
):
    print(f"  Distance: {distance:.4f} | Source: {metadata['source']}")
    print(f"  Text: {doc}\n")