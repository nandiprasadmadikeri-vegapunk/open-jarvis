"""Speaker verification: whose voice is this? WeSpeaker ResNet34 (VoxCeleb, ONNX) over Kaldi fbank features.

Front end as WeSpeaker's own inference: 80 mel bins, 25 ms frames, 10 ms shift, hamming window, no dither,
16 kHz, audio in int16 range, per-utterance mean removed. The profile is the L2-normalised mean of the
enrolment embeddings, kept with its calibrated threshold in ~/.jarvis/voice/speaker.npz (0600). A score is
the cosine between an utterance's embedding and the profile. Voice ID is not authentication.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from core.jarvisd import HOME

MODEL = HOME / "models" / "voxceleb_resnet34.onnx"
PROFILE = HOME / "voice" / "speaker.npz"
RATE = 16000
MIN_S = 0.5  # shorter than this has too few frames for a meaningful embedding


def _as_int16_range(pcm) -> np.ndarray:
    """bytes (s16le) or an int16 array -> float32 in int16 range; a float array in [-1, 1] is scaled x32768."""
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        b = bytes(pcm)
        return np.frombuffer(b[: len(b) - len(b) % 2], "<i2").astype(np.float32)
    a = np.asarray(pcm)
    if a.dtype.kind == "f":
        return a.astype(np.float32) * 32768.0
    return a.astype(np.float32)


def fbank(pcm) -> np.ndarray:
    """[T, 80] log-mel features with the per-utterance mean removed (CMN)."""
    import kaldi_native_fbank as knf
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = RATE
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = 80
    f = knf.OnlineFbank(opts)
    f.accept_waveform(RATE, _as_int16_range(pcm).tolist())
    f.input_finished()
    n = f.num_frames_ready
    if not n:
        return np.zeros((0, 80), np.float32)
    feats = np.stack([f.get_frame(i) for i in range(n)]).astype(np.float32)
    return feats - feats.mean(axis=0, keepdims=True)


def l2(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def score(emb: np.ndarray, profile: np.ndarray) -> float:
    """Cosine similarity, -1..1. A 2-D profile (mean + centroids, one per row) scores the best-matching row."""
    e = l2(np.asarray(emb, np.float32))
    p = np.asarray(profile, np.float32)
    if p.ndim == 1:
        return float(np.dot(e, l2(p)))
    return float(max(np.dot(e, l2(r)) for r in p))


def kmeans(embs: list[np.ndarray], k: int = 3, iters: int = 25, min_per: int = 4) -> np.ndarray:
    """Spherical k-means over L2-normalised embeddings -> [k', D] unit centroids (k' <= k; fewer when there are
    too few points for each centroid to have `min_per`). Deterministic: farthest-point initialisation."""
    x = np.stack([l2(np.asarray(e, np.float32)) for e in embs])
    k = max(1, min(k, len(x) // min_per))
    c = [l2(x.mean(axis=0))]
    while len(c) < k:
        c.append(x[int(np.argmin(np.max(x @ np.stack(c).T, axis=1)))])
    c = np.stack(c)
    for _ in range(iters):
        lab = np.argmax(x @ c.T, axis=1)
        new = np.stack([l2(x[lab == j].mean(axis=0)) if np.any(lab == j) else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c.astype(np.float32)


def suggest_threshold(impostor: list[float], own_p5: float) -> float:
    """Midpoint between the impostor's 95th percentile and the owner's 5th percentile."""
    return float((np.percentile(impostor, 95) + own_p5) / 2)


class Embedder:
    """The ONNX model, loaded once. `embed(pcm)` -> a 256-dim embedding (not normalised)."""

    def __init__(self, path: Path = MODEL):
        if not path.is_file():
            raise RuntimeError(f"speaker model missing: {path}")
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = 2, 1  # leave the other cores to Whisper and the UI
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def embed(self, pcm) -> np.ndarray:
        feats = fbank(pcm)
        if feats.shape[0] < MIN_S * 100:
            raise ValueError("too short to embed")
        from core.usage import measure  # usage ledger: wall/CPU/energy of this model call (no-op when off)
        with measure("speaker_id", "voxceleb_resnet34", units=feats.shape[0] / 100):
            return self.sess.run(["embs"], {"feats": feats[None]})[0][0].astype(np.float32)


def windows(clip: np.ndarray, win_s: float = 2.5, hop_s: float = 1.25, min_s: float = 1.5) -> list[np.ndarray]:
    """Overlapping windows of a clip (int16 array); a clip shorter than win_s is one window if >= min_s."""
    w, h = int(win_s * RATE), int(hop_s * RATE)
    if clip.size < w:
        return [clip] if clip.size >= min_s * RATE else []
    return [clip[k:k + w] for k in range(0, clip.size - w + 1, h)]


def pick_threshold(own: list[float], margin: float = 0.05, lo: float = 0.30, hi: float = 0.75) -> float:
    """From the spread of the user's own window scores: the lower 5th percentile, less a margin, clamped."""
    return float(np.clip(np.percentile(own, 5) - margin, lo, hi))


def save_profile(embs: list[np.ndarray], threshold: float, path: Path = PROFILE, centroids: np.ndarray | None = None,
                 keep_embs: bool = False, **stats) -> np.ndarray:
    """`profile` (the mean) and `threshold` stay as before, so older readers still work; `centroids` [k, D] and
    `embs` [N, D] (embeddings only, never audio, so a later enrolment can append) are optional extra keys."""
    profile = l2(np.mean([l2(e) for e in embs], axis=0)).astype(np.float32)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_name(path.stem + ".tmp.npz")
    extra = {}
    if centroids is not None:
        extra["centroids"] = np.asarray(centroids, np.float32)
    if keep_embs:
        extra["embs"] = np.stack([l2(e) for e in embs]).astype(np.float32)
    np.savez(tmp, profile=profile, threshold=np.float32(threshold), n=len(embs), **extra,
             **{k: np.float32(v) for k, v in stats.items()})
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return profile


def load_profile(path: Path = PROFILE) -> tuple[np.ndarray, float] | None:
    """(profile, threshold). A profile with centroids comes back as a [1 + k, D] stack (mean first), which
    `score` handles as the max over rows; an older file gives the 1-D mean as before."""
    if not path.is_file():
        return None
    with np.load(path) as z:
        p = z["profile"].astype(np.float32)
        if "centroids" in z.files:
            p = np.vstack([p[None], z["centroids"].astype(np.float32)])
        return p, float(z["threshold"])


def load_extra(path: Path = PROFILE) -> dict:
    """The optional keys: `embs` (earlier enrolment embeddings) and float stats such as own_p5."""
    if not path.is_file():
        return {}
    with np.load(path) as z:
        out = {k: z[k] for k in z.files if k not in ("profile", "threshold", "centroids")}
        if "embs" not in out:  # an older profile: its mean stands in for the earlier enrolment
            out["legacy_mean"] = z["profile"].astype(np.float32)
        return out


class Verifier:
    """Scores PCM against the saved profile."""

    def __init__(self, embedder: Embedder, profile: np.ndarray, threshold: float):
        self.embedder, self.profile, self.threshold = embedder, profile, threshold

    def score(self, pcm) -> float:
        try:
            return score(self.embedder.embed(pcm), self.profile)
        except ValueError:
            return -1.0  # too short: never the owner
