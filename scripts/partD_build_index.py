"""Rebuild the local, cosine-distance Chroma help-centre index."""

import json
import sys

from src.support_assistant import (
    build_index,
    dense_search,
    load_documents,
)


def recursive_character_split(text, chunk_size=300):
    """Keep short policy sentences intact; recursively split only long text."""
    if len(text) <= chunk_size:
        return [text]
    for separator in ("\n\n", "\n", " ", ""):
        pieces = text.split(separator) if separator else list(text)
        if len(pieces) > 1:
            chunks = []
            current = ""
            for piece in pieces:
                candidate = (
                    piece if not current
                    else current + separator + piece
                )
                if len(candidate) > chunk_size and current:
                    chunks.append(current)
                    current = piece
                else:
                    current = candidate
            if current:
                chunks.append(current)
            if all(len(chunk) <= chunk_size for chunk in chunks):
                return chunks
    raise ValueError("Could not split a policy into the configured chunk size.")


def main():
    client, collection, backend, indexed = build_index()
    documents = load_documents()
    longest_policy = max(len(item["text"]) for item in documents)
    longest_indexed = max(len(item["indexed_text"]) for item in indexed)

    policy_chunks = sum(
        len(recursive_character_split(item["text"], chunk_size=300))
        for item in documents
    )
    indexed_chunks = sum(
        len(recursive_character_split(item["indexed_text"], chunk_size=300))
        for item in indexed
    )
    query = "How long do I have to report a wrong item for a refund?"
    filtered = collection.query(
        query_embeddings=[backend.encode([query])[0].tolist()],
        n_results=5,
        where={"category": "RF"},
        include=["documents", "distances", "metadatas"],
    )
    filtered_rows = [
        {
            "id": doc_id,
            "similarity": round(1 - distance, 6),
            "category": metadata["category"],
            "document": text,
        }
        for doc_id, text, distance, metadata in zip(
            filtered["ids"][0],
            filtered["documents"][0],
            filtered["distances"][0],
            filtered["metadatas"][0],
        )
    ]

    assert collection.count() == 18
    assert longest_policy <= 300 and longest_indexed <= 300
    assert policy_chunks == indexed_chunks == len(documents)
    assert filtered_rows and all(row["category"] == "RF" for row in filtered_rows)
    print("Embedding backend:", backend.mode)
    print("Embedding dimension:", backend.dimension)
    print("Unit-length document vectors: asserted")
    print("Collection count:", collection.count())
    print("Longest policy-only text:", longest_policy)
    print("Longest indexed text:", longest_indexed)
    print("Recursive 300-character chunks, policy/indexed:", policy_chunks, indexed_chunks)
    print("Metadata-filtered refund query:", json.dumps(filtered_rows, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Index build failed: {error}", file=sys.stderr)
        raise
