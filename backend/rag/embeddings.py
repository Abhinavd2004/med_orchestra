"""BioBERT sentence embeddings for the offline RAG retrieval layer.

Model: "pritamdeka/S-BioBert-snli-multinli-stsb" — a BioBERT (BERT
pretrained on PubMed/PMC biomedical text) encoder further fine-tuned
for semantic similarity on SNLI + MultiNLI + STS-B, published on
huggingface.co and loadable directly via sentence-transformers. Its
encoder is BERT-base sized, so its sentence embeddings are 768-dimensional
— confirmed at runtime via `model.get_embedding_dimension()`
(see EMBEDDING_DIM below and backend/rag/test_query.py's printed output).

The model is loaded once and cached at module level — loading a
sentence-transformer is expensive; embedding a string is not.
"""

import os

from sentence_transformers import SentenceTransformer

MODEL_NAME = os.environ.get("BIOBERT_MODEL_NAME", "pritamdeka/S-BioBert-snli-multinli-stsb")

# Expected output dimension for MODEL_NAME. Verified by loading the model
# and checking get_sentence_embedding_dimension(); asserted in
# _get_model() so a swapped-in model with a different dimension fails
# loudly instead of silently corrupting the Qdrant collection (which is
# created with vector size EMBEDDING_DIM in backend/rag/ingest.py).
EMBEDDING_DIM = 768

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        model = SentenceTransformer(MODEL_NAME)
        actual_dim = model.get_embedding_dimension()
        if actual_dim != EMBEDDING_DIM:
            raise RuntimeError(
                f"{MODEL_NAME!r} produces {actual_dim}-dim embeddings, "
                f"expected {EMBEDDING_DIM}. Update EMBEDDING_DIM (and the "
                "Qdrant collection's vector size) if you intentionally "
                "changed BIOBERT_MODEL_NAME."
            )
        _model = model
    return _model


def embed_text(text: str) -> list[float]:
    model = _get_model()
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()
