"""Local retrieval and model helpers for the support assistant."""

import json
import os
import re
import warnings
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
STORE_DIR = ROOT / "chroma_store"
COLLECTION_NAME = "zomato_help_center"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REFUSAL = "I don't have information about that. Please contact support."
_TEXT_GENERATOR = None
_CROSS_ENCODER = None
_CROSS_ENCODER_ERROR = None


def load_documents():
    with (DATA_DIR / "help_center.json").open(encoding="utf-8") as file:
        documents = json.load(file)
    if not documents or any(
        not document.get("doc_id") or not document.get("text")
        for document in documents
    ):
        raise ValueError("help_center.json must contain document ids and text.")
    return documents


def indexed_documents(documents=None):
    documents = documents or load_documents()
    return [
        {
            "doc_id": item["doc_id"],
            "text": item["text"],
            "indexed_text": f"{item['doc_id']}: {item['text']}",
            "category": item["doc_id"].split("-")[1],
        }
        for item in documents
    ]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class EmbeddingBackend:
    """Uses MiniLM when available, otherwise a local TF-IDF cosine stand-in."""

    def __init__(self, mode, indexed_texts):
        self.mode = mode
        self.model = None
        self.vectorizer = None
        if mode == "sentence-transformer":
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
            self.dimension = int(self.model.get_embedding_dimension())
        elif mode == "tfidf":
            self.vectorizer = TfidfVectorizer(
                tokenizer=tokenize,
                token_pattern=None,
                lowercase=False,
                norm="l2",
            )
            self.vectorizer.fit(indexed_texts)
            self.dimension = len(self.vectorizer.vocabulary_)
        else:
            raise ValueError(f"Unknown embedding backend: {mode}")

    def encode(self, texts):
        if self.mode == "sentence-transformer":
            vectors = self.model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        else:
            vectors = self.vectorizer.transform(texts).toarray()
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        return vectors


def choose_embedding_backend(indexed_texts):
    requested = os.environ.get("SUPPORT_EMBEDDING_BACKEND", "auto")
    if requested not in {"auto", "sentence-transformer", "tfidf"}:
        raise ValueError(
            "SUPPORT_EMBEDDING_BACKEND must be auto, "
            "sentence-transformer or tfidf."
        )
    if requested == "tfidf":
        print("Using TF-IDF cosine vectors as the local dense-retrieval stand-in.")
        return EmbeddingBackend("tfidf", indexed_texts)
    try:
        backend = EmbeddingBackend("sentence-transformer", indexed_texts)
        print(
            f"Loaded {EMBEDDING_MODEL} with "
            f"{backend.dimension} dimensions."
        )
        return backend
    except Exception as error:
        if requested == "sentence-transformer":
            raise RuntimeError(
                f"Could not load {EMBEDDING_MODEL}: {error}"
            ) from error
        warnings.warn(
            f"Sentence model unavailable ({error}); using TF-IDF cosine "
            "vectors, as allowed by the assignment.",
            RuntimeWarning,
        )
        return EmbeddingBackend("tfidf", indexed_texts)


def load_embedding_backend(indexed_texts):
    config_path = STORE_DIR / "embedding_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            "The retrieval index is missing. Run "
            "scripts/partD_build_index.py first."
        )
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    return EmbeddingBackend(config["mode"], indexed_texts)


def build_index():
    documents = indexed_documents()
    texts = [item["indexed_text"] for item in documents]
    backend = choose_embedding_backend(texts)
    vectors = backend.encode(texts)
    norms = np.linalg.norm(vectors, axis=1)
    assert vectors.shape == (len(documents), backend.dimension)
    assert np.allclose(norms, 1.0, atol=1e-6), (
        "Every document embedding must have unit length."
    )

    STORE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(STORE_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception as error:
        if "does not exist" not in str(error).lower():
            raise
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[item["doc_id"] for item in documents],
        documents=texts,
        metadatas=[{"category": item["category"]} for item in documents],
        embeddings=vectors.tolist(),
    )
    with (STORE_DIR / "embedding_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {"mode": backend.mode, "dimension": backend.dimension},
            file,
            indent=2,
        )
    return client, collection, backend, documents


@lru_cache(maxsize=1)
def open_collection():
    indexed = indexed_documents()
    texts = [item["indexed_text"] for item in indexed]
    backend = load_embedding_backend(texts)
    client = chromadb.PersistentClient(path=str(STORE_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    if collection.count() != len(indexed):
        raise ValueError(
            f"Expected {len(indexed)} help documents; "
            f"found {collection.count()}."
        )
    return collection, backend, indexed


def dense_search(question, collection=None, backend=None, top_k=10):
    if collection is None or backend is None:
        collection, backend, _ = open_collection()
    vector = backend.encode([question])[0]
    result = collection.query(
        query_embeddings=[vector.tolist()],
        n_results=min(top_k, collection.count()),
        include=["documents", "distances", "metadatas"],
    )
    return [
        {
            "doc_id": doc_id,
            "text": text.split(": ", 1)[1],
            "indexed_text": text,
            "distance": float(distance),
            "similarity": 1.0 - float(distance),
            "metadata": metadata,
        }
        for doc_id, text, distance, metadata in zip(
            result["ids"][0],
            result["documents"][0],
            result["distances"][0],
            result["metadatas"][0],
        )
    ]


def bm25_scores(query, documents):
    corpus = [tokenize(item["indexed_text"]) for item in documents]
    query_tokens = tokenize(query)
    document_count = len(corpus)
    average_length = (
        sum(len(tokens) for tokens in corpus) / document_count
        if document_count else 0
    )
    scores = []
    for tokens in corpus:
        counts = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        score = 0.0
        for token in query_tokens:
            frequency = counts.get(token, 0)
            if not frequency:
                continue
            doc_frequency = sum(token in row for row in corpus)
            inverse_frequency = np.log(
                1 + (document_count - doc_frequency + 0.5)
                / (doc_frequency + 0.5)
            )
            k1 = 1.5
            b = 0.75
            denominator = frequency + k1 * (
                1 - b + b * len(tokens) / average_length
            )
            score += (
                inverse_frequency * frequency * (k1 + 1) / denominator
            )
        scores.append(float(score))
    return np.asarray(scores)


def bm25_search(query, documents, top_k=10):
    scores = bm25_scores(query, documents)
    order = sorted(
        range(len(documents)),
        key=lambda index: (-scores[index], documents[index]["doc_id"]),
    )
    return [
        {**documents[index], "score": float(scores[index])}
        for index in order[:top_k]
        if scores[index] > 0
    ]


def hybrid_search(query, documents, dense_results, top_k=10, rrf_k=60):
    bm_results = bm25_search(query, documents, top_k=10)
    dense_ranks = {
        row["doc_id"]: rank
        for rank, row in enumerate(dense_results[:10], start=1)
    }
    bm_ranks = {
        row["doc_id"]: rank for rank, row in enumerate(bm_results, start=1)
    }
    scores = {}
    for doc_id in set(dense_ranks) | set(bm_ranks):
        scores[doc_id] = (
            1 / (rrf_k + dense_ranks[doc_id])
            if doc_id in dense_ranks else 0
        ) + (
            1 / (rrf_k + bm_ranks[doc_id])
            if doc_id in bm_ranks else 0
        )
    lookup = {item["doc_id"]: item for item in documents}
    return [
        {**lookup[doc_id], "score": score}
        for doc_id, score in sorted(
            scores.items(), key=lambda pair: (-pair[1], pair[0])
        )[:top_k]
    ]


def rerank_cross_encoder(query, candidates):
    global _CROSS_ENCODER, _CROSS_ENCODER_ERROR
    if _CROSS_ENCODER_ERROR is not None:
        return list(candidates[:10]), "hybrid fallback (identical ranking)"
    try:
        if _CROSS_ENCODER is None:
            from sentence_transformers import CrossEncoder
            import torch

            torch.set_num_threads(1)
            _CROSS_ENCODER = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                device="cpu",
            )
        pairs = [
            (query, item["indexed_text"]) for item in candidates[:10]
        ]
        scores = _CROSS_ENCODER.predict(pairs, show_progress_bar=False)
        return [
            {**item, "cross_encoder_score": float(score)}
            for item, score in sorted(
                zip(candidates[:10], scores),
                key=lambda pair: (
                    -float(pair[1]), pair[0]["doc_id"]
                ),
            )
        ], "cross-encoder/ms-marco-MiniLM-L-6-v2"
    except Exception as error:
        _CROSS_ENCODER_ERROR = error
        warnings.warn(
            f"Cross-encoder unavailable ({error}); retaining the hybrid "
            "ranking for this allowed fallback.",
            RuntimeWarning,
        )
        return list(candidates[:10]), "hybrid fallback (identical ranking)"


class LocalTextGenerator:
    """Loads a small free local instruction model, or a deterministic stub."""

    def __init__(self):
        self.mode = "stub"
        self.tokenizer = None
        self.model = None
        requested = os.environ.get("SUPPORT_LLM_BACKEND", "auto")
        if requested not in {"auto", "local", "stub"}:
            raise ValueError(
                "SUPPORT_LLM_BACKEND must be auto, local or stub."
            )
        if requested == "stub":
            print("Using the deterministic local support-model stub.")
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch.set_num_threads(1)
            self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
            self.model = AutoModelForCausalLM.from_pretrained(
                LLM_MODEL,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            self.model.eval()
            self.mode = LLM_MODEL
            print(f"Loaded local instruction model {LLM_MODEL}.")
        except Exception as error:
            if requested == "local":
                raise RuntimeError(
                    f"Could not load local instruction model {LLM_MODEL}: "
                    f"{error}"
                ) from error
            warnings.warn(
                f"Local instruction model unavailable ({error}); using "
                "deterministic local stubs for triage, answers and judging.",
                RuntimeWarning,
            )

    def generate(self, prompt, max_new_tokens=64):
        if self.mode == "stub":
            return ""
        import torch

        messages = [{"role": "user", "content": prompt}]
        try:
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            generated = output[0, inputs["input_ids"].shape[1]:]
        except (AttributeError, TypeError):
            encoded = self.tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                output = self.model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            generated = output[0, encoded["input_ids"].shape[1]:]
        return self.tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()


def get_text_generator():
    global _TEXT_GENERATOR
    if _TEXT_GENERATOR is None:
        _TEXT_GENERATOR = LocalTextGenerator()
    return _TEXT_GENERATOR


def triage_stub(text):
    lowered = text.lower()
    rules = [
        ("payment_failure", ("debited", "deducted", "payment", "upi", "paid but")),
        ("wrong_item", ("wrong", "different dish", "missing item", "not my order")),
        ("food_quality", ("spoiled", "cold", "quality", "stale", "taste")),
        ("account", ("account", "login", "phone number", "profile", "password")),
        ("refund", ("refund", "reimbursement", "money back", "cancelled", "canceled")),
        ("delivery_delay", ("late", "delay", "rider", "delivery", "arrived")),
    ]
    for label, terms in rules:
        if any(term in lowered for term in terms):
            return label
    return "delivery_delay"


def classify_ticket(text, prompt, generator=None):
    """Return a validated label and the raw generation for invalid-rate scoring."""
    generator = generator or get_text_generator()
    raw = ""
    if generator.mode != "stub":
        raw = generator.generate(
            prompt.replace("{ticket_text}", text),
            max_new_tokens=24,
        )
    else:
        raw = json.dumps({"category": triage_stub(text)})
    try:
        parsed = json.loads(raw)
        label = parsed.get("category") if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        label = None
    allowed = {
        "delivery_delay",
        "refund",
        "wrong_item",
        "payment_failure",
        "food_quality",
        "account",
    }
    return (label if label in allowed else None), raw


def answer_with_context(question, retrieved, generator=None):
    """Return a grounded answer; the fallback quotes the retrieved policy."""
    if not retrieved:
        return REFUSAL
    context = "\n".join(
        f"{row['doc_id']}: {row['text']}" for row in retrieved[:3]
    )
    prompt_template = (ROOT / "prompts" / "rag_answer.txt").read_text(
        encoding="utf-8"
    )
    prompt = (
        prompt_template.replace("{context}", context)
        .replace("{question}", question)
    )
    generator = generator or get_text_generator()
    if generator.mode != "stub":
        response = generator.generate(prompt, max_new_tokens=120)
        source_tokens = set(tokenize(context))
        response_tokens = set(tokenize(response))
        if response and response_tokens <= source_tokens:
            return response
    return f"{retrieved[0]['doc_id']}: {retrieved[0]['text']}"


def similarity_threshold():
    path = ROOT / "data" / "support_threshold.json"
    if not path.exists():
        return 0.30
    with path.open(encoding="utf-8") as file:
        return float(json.load(file)["threshold"])


def answer(question, threshold=None):
    """Return answer, refusal flag, source ids, and retrieval score."""
    collection, backend, indexed = open_collection()
    results = dense_search(
        question, collection=collection, backend=backend, top_k=3
    )
    score = results[0]["similarity"] if results else 0.0
    threshold = similarity_threshold() if threshold is None else threshold
    if score < threshold:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "similarity": score,
        }
    retrieval_config = ROOT / "data" / "support_retrieval_config.json"
    method = "hybrid"
    if retrieval_config.exists():
        with retrieval_config.open(encoding="utf-8") as file:
            method = json.load(file).get("method", method)
    if method == "dense":
        answer_results = results
    else:
        if method in {"hybrid", "cross-encoder"}:
            answer_results = hybrid_search(
                question, indexed, results, top_k=10
            )
            if method == "cross-encoder":
                answer_results, _ = rerank_cross_encoder(
                    question, answer_results
                )
        elif method == "bm25":
            answer_results = bm25_search(question, indexed, top_k=10)
        else:
            raise ValueError(f"Unknown configured retriever: {method}")
    return {
        "answer": answer_with_context(question, answer_results),
        "refused": False,
        "sources": [row["doc_id"] for row in answer_results[:3]],
        "similarity": score,
    }
