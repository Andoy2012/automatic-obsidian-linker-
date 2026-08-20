"""
Shared utility functions for the Obsidian Linker project.
Centralizes common logic to avoid duplication across modules.
"""

import logging
import threading

log = logging.getLogger("obsidian_linker")


def best_device():
    """Return the best available torch device for inference.

    Priority: CUDA > Apple MPS > DirectML (AMD/Intel on Windows) > CPU.
    Returns a torch.device when using DirectML, a plain str otherwise.
    """
    try:
        import torch
        if torch.cuda.is_available():
            log.info("GPU detected (CUDA): %s", torch.cuda.get_device_name(0))
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            log.info("Apple Silicon GPU (MPS) detected.")
            return "mps"
        # DirectML — AMD/Intel integrated & discrete GPUs on Windows
        try:
            import torch_directml  # type: ignore
            dml_device = torch_directml.device()
            gpu_name = torch_directml.device_name(torch_directml.default_device())
            log.info("DirectML GPU detected: '%s'", gpu_name)
            return dml_device
        except Exception:
            pass
    except ImportError:
        pass
    log.info("No GPU found — using CPU.")
    return "cpu"


# ---------------------------------------------------------------------------
# Cached SentenceTransformer loader
# ---------------------------------------------------------------------------

_model_cache: dict = {}
_model_cache_lock = threading.Lock()


def load_embedding_model(model_name: str, device=None):
    """Load a SentenceTransformer model, caching it process-wide.

    The model is loaded once per process and reused on every call, which
    avoids paying the (expensive) model-load cost once per query in the
    MCP server and hybrid search.

    Falls back to a network download only when the model is not already
    present on disk.
    """
    with _model_cache_lock:
        cached = _model_cache.get(model_name)
        if cached is not None:
            return cached

        from sentence_transformers import SentenceTransformer

        if device is None:
            device = best_device()
        log.info("Loading embedding model '%s' on %s...", model_name, device)
        try:
            model = SentenceTransformer(model_name, device=device, local_files_only=True)
        except Exception:
            log.info("Model not found locally — downloading '%s'.", model_name)
            model = SentenceTransformer(model_name, device=device)

        _model_cache[model_name] = model
        return model
