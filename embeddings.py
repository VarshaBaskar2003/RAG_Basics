# Import the SentenceTransformer library
# This library downloads pretrained embedding models and lets you use them easily
from sentence_transformers import SentenceTransformer

# Import numpy for math operations
import numpy as np

# Load a pretrained embedding model
# "all-MiniLM-L6-v2" is a small, fast model — good for learning
# The first time you run this, it downloads the model (~80MB)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Define some sentences to embed
sentences = [
    "This is sentence A.",  
    "This is sentence B, which is similar to A."
]

# Convert sentences to embeddings (vectors)
# embeddings is now a numpy array of shape (3, 384)
# 3 sentences × 384 numbers each
embeddings = model.encode(sentences)

# Print the shape to understand what we got
print(f"Shape of embeddings: {embeddings.shape}")
# Output: Shape of embeddings: (3, 384)

# Print the first 5 numbers of sentence A's embedding
print(f"\nFirst 5 numbers of sentence A's vector: {embeddings[0][:5]}")

# Now let's compute cosine similarity between A and B, and A and C
# numpy makes this easy

def cosine_similarity(vec1, vec2):
    # dot product divided by product of magnitudes
    dot_product = np.dot(vec1, vec2)
    magnitude = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    return dot_product / magnitude

sim_AB = cosine_similarity(embeddings[0], embeddings[1])

print(f"\nSimilarity between A and B: {sim_AB:.4f}")
