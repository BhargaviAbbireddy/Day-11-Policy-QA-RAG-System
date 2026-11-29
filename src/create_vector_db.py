
from pathlib import Path
import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load generated policy chunks
INPUT_FILE = Path("data/policy_chunks.json")
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load a lightweight sentence embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# Read chunks
with INPUT_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [item["text"] for item in chunks]

# Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    normalize_embeddings=True
)

embeddings = np.asarray(embeddings, dtype="float32")

# Create FAISS vector index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# Save vector database
faiss.write_index(index, str(OUTPUT_DIR / "policy_vectors.faiss"))

# Save chunk metadata for retrieval
with (OUTPUT_DIR / "chunk_metadata.pkl").open("wb") as file:
    pickle.dump(chunks, file)

print("\nEmbedding generation completed successfully!")
print(f"Total chunks embedded: {len(texts)}")
print(f"Embedding dimensions: {dimension}")
print(f"FAISS vectors stored: {index.ntotal}")
print("Vector database saved in the data folder.")
