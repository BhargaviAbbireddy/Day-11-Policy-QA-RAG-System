
from pathlib import Path
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
INDEX_FILE = DATA_DIR / "policy_vectors.faiss"
CHUNKS_FILE = DATA_DIR / "policy_chunks.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.35

print("Loading RAG system...")

model = SentenceTransformer(MODEL_NAME)
index = faiss.read_index(str(INDEX_FILE))

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


def answer_question(question, top_k=3):
    question_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_vector = np.asarray(
        question_vector, dtype="float32"
    )

    scores, indices = index.search(question_vector, top_k)

    best_score = float(scores[0][0])
    best_index = int(indices[0][0])

    print("\nQuestion:", question)

    if best_index < 0 or best_score < SIMILARITY_THRESHOLD:
        print("\nAnswer: I don't know.")
        print("Reason: No sufficiently relevant policy information was found.")
        return

    print("\nAnswer based on retrieved policy information:")

    found = False

    for score, idx in zip(scores[0], indices[0]):
        idx = int(idx)
        score = float(score)

        if idx < 0 or score < SIMILARITY_THRESHOLD:
            continue

        item = chunks[idx]
        print("\nRetrieved information:")
        print(item["text"])
        print(
            f"Citation: {item['document_name']} "
            f"(Chunk ID: {item['chunk_id']})"
        )
        found = True

    if not found:
        print("I don't know.")


if __name__ == "__main__":
    print("\nPolicy Q&A RAG System")
    question = input("\nEnter your policy question: ")
    answer_question(question)
