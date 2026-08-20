"""
Rerank a list of Document objects using a BGE-Reranker model.
Model is loaded lazily on first use to avoid import-time overhead.
"""

from __future__ import annotations

import logging
import threading
from typing import List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils import best_device

# ---------------------------------------------------------------------------
# Lazy-loaded model singleton
# ---------------------------------------------------------------------------

_model = None
_tokenizer = None
_device = None
# RLock so _ensure_model() can safely call _get_device() (which takes the
# same lock) while already holding it.
_model_lock = threading.RLock()
_model_name = "BAAI/bge-reranker-base"
_RERANK_BATCH_SIZE = 16


def _get_device():
    """Return the best inference device, resolving it once per process."""
    global _device
    with _model_lock:
        if _device is None:
            _device = best_device()
    return _device


def _ensure_model():
    """Load the reranker model on first use (lazy initialization)."""
    global _model, _tokenizer
    with _model_lock:
        if _model is not None:
            return
        logging.info("Loading reranker model '%s'...", _model_name)
        _tokenizer = AutoTokenizer.from_pretrained(_model_name)
        _model = AutoModelForSequenceClassification.from_pretrained(_model_name)
        _model.eval()
        device = _get_device()
        if device != "cpu":
            _model = _model.to(device)
        logging.info("Reranker model ready on %s.", device)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_pairs(query: str, texts: List[str]) -> List[float]:
    """Compute relevance scores for a batch of query-text pairs using a cross-encoder.
    Assumes _ensure_model() has already been called.
    """
    if not texts:
        return []

    pairs = [[query, text] for text in texts]
    batch_size = _RERANK_BATCH_SIZE
    scores = []

    device = _get_device()

    for i in range(0, len(pairs), batch_size):
        sub_pairs = pairs[i : i + batch_size]
        inputs = _tokenizer(sub_pairs, return_tensors="pt", padding=True, truncation=True, max_length=512)
        if device != "cpu":
            inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = _model(**inputs)
            logits = outputs.logits
            if len(logits.shape) > 1:
                logits = logits.squeeze(-1)
            if len(logits.shape) == 0:
                sub_scores = [float(logits.item())]
            else:
                sub_scores = logits.tolist()
            scores.extend(sub_scores)

    return scores


def _score_pair(query: str, text: str) -> float:
    """Compute relevance score between query and text using a cross-encoder.
    Assumes _ensure_model() has already been called.
    """
    return _score_pairs(query, [text])[0]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def rerank_chunks(query: str, docs: List[object], keep: int = 5) -> List[object]:
    """Score each candidate with the reranker and return the `keep` highest.
    `docs` is a list of Document objects (any class with `.page_content`).
    """
    if not docs:
        return []
    _ensure_model()  # Load model once before scoring all documents
    texts = [doc.page_content for doc in docs]
    scores = _score_pairs(query, texts)
    scored = list(zip(docs, scores))
    scored.sort(key=lambda x: -x[1])
    return [doc for doc, _ in scored[:keep]]

