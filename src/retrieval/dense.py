"""S2: exact cosine search over multilingual-e5-small embeddings."""

import hashlib
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from src.data.schemas import DocumentRecord
from src.retrieval.interfaces import RetrievedDocument, top_k

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_FILES = ["*.json", "model.safetensors", "sentencepiece.bpe.model"]
MIN_FREE_BYTES = 2 * 1024**3


class Encoder(Protocol):
    """Maps texts to L2-normalized row vectors."""

    config: dict

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...


class E5Encoder:
    """multilingual-e5-small with the "query: " / "passage: " prefixes its card requires."""

    def __init__(self, cache_dir: Path, batch_size: int = 16) -> None:
        # Imported here so that everything else works without loading torch.
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        download = {
            "repo_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "cache_dir": cache_dir,
            "token": False,  # public model; ignore any saved login
            "allow_patterns": MODEL_FILES,
            "ignore_patterns": ["onnx/*", "openvino/*"],
        }
        try:
            path = snapshot_download(**download, local_files_only=True)
        except FileNotFoundError:
            cache_dir.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(cache_dir).free < MIN_FREE_BYTES:
                raise RuntimeError("less than 2 GiB free; not downloading the model") from None
            path = snapshot_download(**download)
        self._model = SentenceTransformer(path, device="cpu")
        self._batch_size = batch_size
        self.config = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "embedding_dimension": self._model.get_sentence_embedding_dimension(),
            "max_sequence_length_tokens": self._model.max_seq_length,
            "truncation": "tokens beyond the maximum are dropped from the end",
            "pooling": "mean",
            "l2_normalized": True,
            "similarity": "cosine (dot product of normalized vectors)",
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "device": "cpu",
            "dtype": "float32",
            "passage_batch_size": batch_size,
            "query_batch_size": 1,
        }

    def _encode(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        return self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        # One at a time, so a query's vector does not depend on its batch neighbours.
        return self._encode([f"query: {t}" for t in texts], batch_size=1)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts], self._batch_size)

    def count_truncated_passages(self, texts: Sequence[str]) -> int:
        tokenizer = self._model.tokenizer
        limit = self._model.max_seq_length
        encoded = tokenizer([f"passage: {t}" for t in texts], truncation=False, verbose=False)
        return sum(len(ids) > limit for ids in encoded["input_ids"])


def passage_embeddings(
    encoder: Encoder, documents: Sequence[DocumentRecord], cache_dir: Path
) -> np.ndarray:
    """Embed passages, reusing a cache keyed by the encoder settings and exact corpus."""
    key = hashlib.sha256(
        json.dumps(
            [encoder.config, [(d.doc_id, d.text) for d in documents]], sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
    path = cache_dir / f"{key}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    embeddings = encoder.encode_passages([d.text for d in documents])
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npy")
    np.save(partial, embeddings, allow_pickle=False)
    partial.replace(path)
    return embeddings


class DenseRetriever:
    def __init__(
        self, encoder: Encoder, documents: Sequence[DocumentRecord], cache_dir: Path
    ) -> None:
        if not documents:
            raise ValueError("documents must not be empty")
        self._encoder = encoder
        self._doc_ids = [d.doc_id for d in documents]
        self._embeddings = passage_embeddings(encoder, documents, cache_dir)
        if len(self._embeddings) != len(self._doc_ids):
            raise ValueError("embedding count does not match document count")

    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        scores = self._embeddings @ self._encoder.encode_queries([query])[0]
        return top_k(zip(self._doc_ids, scores.tolist(), strict=True), k)
