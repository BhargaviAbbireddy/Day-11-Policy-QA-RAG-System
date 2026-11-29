
from pathlib import Path
import json

DOCUMENTS_DIR = Path("documents")
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Smaller chunks for better retrieval
CHUNK_SIZE = 35
CHUNK_OVERLAP = 8


def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.replace("\ufeff", "").split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def process_documents():
    all_chunks = []

    document_files = list(DOCUMENTS_DIR.glob("*.txt"))

    for file_path in document_files:
        text = file_path.read_text(encoding="utf-8-sig")
        chunks = split_into_chunks(text)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{file_path.stem}_{index + 1}",
                "document_name": file_path.name,
                "category": file_path.stem,
                "chunk_number": index + 1,
                "text": chunk
            })

    output_file = OUTPUT_DIR / "policy_chunks.json"
    output_file.write_text(
        json.dumps(all_chunks, indent=4),
        encoding="utf-8"
    )

    print("Document chunking completed successfully!")
    print(f"Total documents: {len(document_files)}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE} words")
    print(f"Chunk overlap: {CHUNK_OVERLAP} words")
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    process_documents()
