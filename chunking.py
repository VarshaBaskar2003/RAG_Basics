# RecursiveCharacterTextSplitter tries paragraph -> sentence -> word -> char splits, in that order
from langchain_text_splitters import RecursiveCharacterTextSplitter

# A sample "document" - imagine this came from a PDF
document_text = """
RAG, or Retrieval-Augmented Generation, is a technique that combines information
retrieval with text generation. Instead of relying solely on what a language model
learned during training, RAG retrieves relevant information from an external
knowledge base at query time.

The process works in two phases. First, during indexing, documents are split into
chunks, converted into embeddings, and stored in a vector database. Second, during
querying, the user's question is embedded and used to search the vector database
for the most relevant chunks.

This approach has several advantages. It reduces hallucination because the model
is grounded in real retrieved text. It allows the model to access information
beyond its training cutoff. It also allows you to cite sources, since you know
exactly which chunk the answer came from.
"""
# Initialize the splitter
# chunk_size = max characters per chunk
# chunk_overlap = characters shared between consecutive chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
)

# Split the document into chunks
chunks = splitter.split_text(document_text)

# Inspect what we got
print(f"Number of chunks: {len(chunks)}\n")
for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ({len(chunk)} chars) ---")
    print(chunk)
    print()