"""Local cross-encoder reranker: cross-encoder/ms-marco-MiniLM-L6-v2 (ONNX, CPU only, Apache-2.0).

Source: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 (onnx/model.onnx, tokenizer.json), fetched once
by hand into ~/.jarvis/models/ms-marco-MiniLM-L6-v2 (SOURCE.txt there records URL, license and sha256). Never
downloaded at runtime. Like core/embed.py the model loads lazily; retrieval only uses it once it has been loaded in
the background (`Retriever.warm`), so prompt submission never waits for a model load.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from core import embed

MODEL_NAME = "ms-marco-MiniLM-L6-v2"
MODEL_DIR = embed.HOME / "models" / MODEL_NAME
MAX_TOKENS = 96
MODEL_FILE = "model.onnx"  # fp32; model_quint8_avx2.onnx also on disk (see SOURCE.txt)


class RerankError(RuntimeError):
    """The model is missing or could not run. Callers keep the fused order."""


class Reranker:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self._lock = threading.Lock()
        self._sess = None
        self._tok = None
        self._inputs: set[str] = set()

    @property
    def loaded(self) -> bool:
        return self._sess is not None

    def load(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            model, tok_file = self.model_dir / MODEL_FILE, self.model_dir / "tokenizer.json"
            if not (model.is_file() and tok_file.is_file()):
                raise RerankError("model files missing")
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                opts.inter_op_num_threads = 1
                tok = Tokenizer.from_file(str(tok_file))
                tok.enable_truncation(MAX_TOKENS)
                tok.enable_padding(pad_id=0, pad_token="[PAD]")
                sess = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception as e:  # noqa: BLE001
                raise RerankError(f"model load failed: {type(e).__name__}") from e
            self._inputs = {i.name for i in sess.get_inputs()}
            self._tok, self._sess = tok, sess

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        """Relevance logits, one per text (higher is more relevant). Loads the model if needed."""
        if not texts:
            return np.zeros((0,), dtype=np.float32)
        self.load()
        from core.usage import measure  # usage ledger (no-op when off)
        with measure("rerank", MODEL_NAME, units=len(texts)):
            encs = self._tok.encode_batch([(query, t) for t in texts])
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64)}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            try:
                logits = self._sess.run(["logits"], feed)[0]
            except Exception as e:  # noqa: BLE001
                raise RerankError(f"inference failed: {type(e).__name__}") from e
        return np.asarray(logits, dtype=np.float32).reshape(len(texts), -1)[:, 0]


_shared: Reranker | None = None
_shared_lock = threading.Lock()


def get_reranker() -> Reranker:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Reranker()
        return _shared


def available() -> tuple[bool, str]:
    ok = (MODEL_DIR / MODEL_FILE).is_file() and (MODEL_DIR / "tokenizer.json").is_file()
    return ok, "model ready" if ok else "model missing"
