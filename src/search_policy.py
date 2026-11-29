
from pathlib import Path
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# File locations
DATA_DIR = Path("data")
INDEX_FILE = DATA_DIR / "policy_vectors.faiss"
CHUNKS_FILE = DATA_DIR / "policy_chunks.json"

# Load embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# Load FAISS vector database
index = faiss.read_index(str(INDEX_FILE))

# Load original chunks and metadata
with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


def search_policy(question, top_k=3):
    # Convert user question into an embedding
    question_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_vector = np.asarray(question_vector, dtype="float32")

    # Search for similar vectors
    scores, indices = index.search(question_vector, top_k)

    print("\nUser Question:", question)
    print("\nTop Relevant Policy Chunks:")

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if idx < 0:
            continue

        item = chunks[idx]

        print(f"\nResult {rank}")
        print("Chunk ID:", item["chunk_id"])
        print("Document:", item["document_name"])
        print("Category:", item["category"])
        print("Similarity Score:", round(float(score), 4))
        print("Text:", item["text"])


if __name__ == "__main__":
    question = "What is the minimum password length?"
    search_policy(question)
