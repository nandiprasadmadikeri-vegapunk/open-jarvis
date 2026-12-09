"""Local sentence embeddings for recall and vault search: all-MiniLM-L6-v2 (ONNX, 384-dim), CPU only.

No torch. onnxruntime runs the model and tokenizers does the WordPiece tokenising (both already pinned). The
model is fetched once by hand into ~/.jarvis/models/all-MiniLM-L6-v2 (see README.md) and never from a
service at runtime. The model loads lazily, on the first embed call, never at daemon start.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

HOME = Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis"))
MODEL_DIR = HOME / "models" / "all-MiniLM-L6-v2"
MAX_TOKENS = 256
DIM = 384


class EmbedError(RuntimeError):
    """The model is missing or could not run. Callers fall back to keyword search."""


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(batch, tokens, dim) -> (batch, dim), averaging over real tokens only, then L2-normalised."""
    m = mask[..., None].astype(np.float32)
    summed = (hidden * m).sum(axis=1)
    counts = np.clip(m.sum(axis=1), 1e-9, None)
    v = summed / counts
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


class Embedder:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self._lock = threading.Lock()
        self._sess = None
        self._tok = None
        self._inputs: set[str] = set()

    def _load(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            model = self.model_dir / "model.onnx"
            tok_file = self.model_dir / "tokenizer.json"
            if not (model.is_file() and tok_file.is_file()):
                raise EmbedError("model files missing")
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                tok = Tokenizer.from_file(str(tok_file))
                tok.enable_truncation(MAX_TOKENS)
                tok.enable_padding(pad_id=0, pad_token="[PAD]")
                sess = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception as e:  # noqa: BLE001 - any load failure means keyword fallback
                raise EmbedError(f"model load failed: {type(e).__name__}") from e
            self._inputs = {i.name for i in sess.get_inputs()}
            self._tok, self._sess = tok, sess

    @property
    def loaded(self) -> bool:
        return self._sess is not None

    def embed(self, texts: list[str], batch: int = 32) -> np.ndarray:
        """Unit vectors, one row per text, float32. Empty input gives an empty (0, DIM) array."""
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        self._load()
        from core.usage import measure  # usage ledger (no-op when off)
        with measure("embeddings", "all-MiniLM-L6-v2", units=len(texts)):
            return self._embed(texts, batch)

    def _embed(self, texts: list[str], batch: int) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            encs = self._tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            try:
                hidden = self._sess.run(["last_hidden_state"], feed)[0]
            except Exception as e:  # noqa: BLE001
                raise EmbedError(f"inference failed: {type(e).__name__}") from e
            out.append(mean_pool(hidden, mask))
        return np.concatenate(out).astype(np.float32)


_shared: Embedder | None = None
_shared_lock = threading.Lock()


def get_embedder() -> Embedder:
    """The process-wide embedder. Creating it costs nothing; the model loads on first use."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Embedder()
        return _shared


def available() -> tuple[bool, str]:
    """Cheap check (no model load): is the model on disk?"""
    ok = (MODEL_DIR / "model.onnx").is_file() and (MODEL_DIR / "tokenizer.json").is_file()
    return ok, "model ready" if ok else "model missing"
