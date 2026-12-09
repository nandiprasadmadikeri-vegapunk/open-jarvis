"""Custom plain "Jarvis" wake word: record -> train -> eval, all local (`jarvis wake record|train|eval|status`).

openWakeWord API, checked in the installed package (openwakeword 0.6.0, model.py / custom_verifier_model.py):
  * `custom_verifier_models={model_name: path_to_pickle}` loads a pickled scikit-learn pipeline
    (`train_verifier_model`: flatten -> StandardScaler -> LogisticRegression(C=0.001)). It is NOT a standalone
    detector: `Model.predict` calls it only for a frame where the PARENT wake model already scored
    >= `custom_verifier_threshold`, and replaces that score with `predict_proba(get_features(n))[0][-1]`.
    `jarvis train-voice` uses exactly this on top of hey_jarvis_v0.1.
  * A standalone model is an ONNX/tflite file passed in `wakeword_models`, input (1, 16, 96) embeddings.
    The `onnx` package (needed to write such a graph) is not installed in this venv.
So a hey_jarvis verifier can never fire on plain "Jarvis" (the parent model scores low without "hey"). This
module trains a standalone logistic classifier over the SAME openWakeWord embedding features (16 x 96 window from
`AudioFeatures.get_features(16)`, melspectrogram.onnx + embedding_model.onnx) and stores it as a plain .npz
(weights + scaler, no pickle, so loading runs no code). At runtime `features.wake_word.Detector` scores it on the
preprocessor features the base model already computed, and takes the max with hey_jarvis.

Data: ~/.jarvis/wake-data/{positive,negative}/*.wav (16 kHz mono int16, files 0600, dirs 0700).
Model: ~/.jarvis/models/jarvis_custom.npz (+ jarvis_custom.json: held-out split, eval result, model hash).
Enabled only when `wake_word.custom_jarvis` is set true in config AND the stored eval passed for this exact model.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
import wave
from pathlib import Path

import numpy as np

from core.jarvisd import HOME

DATA = HOME / "wake-data"
MODELS = HOME / "models"
MODEL = MODELS / "jarvis_custom.npz"
META = MODELS / "jarvis_custom.json"
SR, FRAME, WIN = 16000, 1280, 16
CLIP_S = 1.5
PASS_FRR, PASS_FA = 0.10, 0.05  # held-out false-reject rate and false-accept rate per negative clip
MIN_HELD_POS, MIN_HELD_NEG = 4, 4
THRESHOLD = 0.5
HELD_OUT = 0.25
SEED = 20261209


# ---- storage --------------------------------------------------------------------------------------------
def _private_dir(p: Path) -> Path:
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(p, 0o700)
    return p


def save_wav(path: Path, pcm: np.ndarray) -> None:
    _private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh, wave.open(fh, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    os.chmod(path, 0o600)


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: need 16 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").copy()


def clips(kind: str, data: Path | None = None) -> list[Path]:
    return sorted(((data or DATA) / kind).glob("*.wav"))


# ---- features (identical to the streaming path the detector runs) ---------------------------------------
def audio_features(models: Path | None = None):
    from openwakeword.utils import AudioFeatures
    m = models or MODELS
    return AudioFeatures(melspec_model_path=str(m / "melspectrogram.onnx"),
                         embedding_model_path=str(m / "embedding_model.onnx"), inference_framework="onnx")


def windows(pre, clip: np.ndarray) -> np.ndarray:
    """Stream a clip (1 s silence lead-in, 0.5 s tail) frame by frame; one (16, 96) window per 80 ms frame
    from the point the window holds only real audio. Shape (n, 16*96)."""
    np.random.seed(SEED)  # AudioFeatures.reset() seeds its buffer with random noise
    pre.reset()
    audio = np.concatenate([np.zeros(SR, np.int16), clip.astype(np.int16), np.zeros(SR // 2, np.int16)])
    out = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        pre(audio[i:i + FRAME])
        if i >= SR - FRAME * 4:  # skip frames whose window is mostly the random warm-up buffer
            out.append(pre.get_features(WIN)[0].reshape(-1))
    return np.asarray(out, dtype=np.float32)


# ---- model -----------------------------------------------------------------------------------------------
class Classifier:
    def __init__(self, w: np.ndarray, b: float, mean: np.ndarray, scale: np.ndarray):
        self.w, self.b, self.mean, self.scale = w, float(b), mean, scale

    def proba(self, x: np.ndarray) -> np.ndarray:
        z = ((np.asarray(x, np.float32).reshape(len(x), -1) - self.mean) / self.scale) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    def score(self, feats: np.ndarray) -> float:
        """`feats` as `AudioFeatures.get_features(16)` returns it: (1, 16, 96)."""
        return float(self.proba(feats.reshape(1, -1))[0])

    def clip_peak(self, pre, clip: np.ndarray) -> float:
        f = windows(pre, clip)
        return float(self.proba(f).max()) if len(f) else 0.0

    def save(self, path: Path) -> str:
        _private_dir(path.parent)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, w=self.w, b=np.array([self.b]), mean=self.mean, scale=self.scale)
        os.chmod(tmp, 0o600)
        tmp.replace(path)
        return file_hash(path)

    @classmethod
    def load(cls, path: Path) -> "Classifier":
        z = np.load(path, allow_pickle=False)
        return cls(z["w"], float(z["b"][0]), z["mean"], z["scale"])


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit(pos: np.ndarray, neg: np.ndarray) -> Classifier:
    from sklearn.linear_model import LogisticRegression
    x = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1.0
    clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced", random_state=0)
    clf.fit((x - mean) / scale, y)
    return Classifier(clf.coef_[0].astype(np.float32), float(clf.intercept_[0]), mean.astype(np.float32),
                      scale.astype(np.float32))


def _positive_windows(pre, clip: np.ndarray) -> np.ndarray:
    """The windows right after the word, where the detector sees all of it (the top 3 by energy-centred position),
    plus a quieter and a louder copy of the clip."""
    rows = []
    for gain in (1.0, 0.5, 1.6):
        f = windows(pre, np.clip(clip.astype(np.float32) * gain, -32768, 32767).astype(np.int16))
        end = _word_end_frame(clip)
        rows.append(f[max(0, end):end + 4])
    return np.vstack([r for r in rows if len(r)])


def _word_end_frame(clip: np.ndarray) -> int:
    """Index into `windows()` output of the frame just after the loudest stretch of the clip ends."""
    lv = [float(np.sqrt(np.mean((clip[i:i + FRAME].astype(np.float32) / 32768) ** 2)))
          for i in range(0, max(1, len(clip) - FRAME + 1), FRAME)]
    loud = [i for i, v in enumerate(lv) if v >= 0.3 * max(lv)] if lv and max(lv) > 0 else [len(lv) - 1]
    return loud[-1] + 4 + 1  # +4: windows() starts 4 frames before the clip, +1: the frame after


def split(paths: list[Path], rng: np.random.Generator) -> tuple[list[Path], list[Path]]:
    p = list(paths)
    rng.shuffle(p)
    k = max(1, round(len(p) * HELD_OUT)) if len(p) >= 4 else 0
    return sorted(p[k:]), sorted(p[:k])


def train(data: Path | None = None, out: Path | None = None, models: Path | None = None) -> dict:
    data, out = data or DATA, out or MODEL
    pos_p, neg_p = clips("positive", data), clips("negative", data)
    if len(pos_p) < 8 or len(neg_p) < 4:
        raise RuntimeError(f"need >= 8 positive and >= 4 negative clips, have {len(pos_p)} / {len(neg_p)} "
                           "(run `jarvis wake record`)")
    rng = np.random.default_rng(SEED)
    (pos_fit, pos_held), (neg_fit, neg_held) = split(pos_p, rng), split(neg_p, rng)
    pre = audio_features(models)
    pos = np.vstack([_positive_windows(pre, load_wav(p)) for p in pos_fit])
    neg = np.vstack([windows(pre, load_wav(p)) for p in neg_fit]
                    + [windows(pre, np.zeros(int(SR * CLIP_S), np.int16))])
    clf = fit(pos, neg)
    digest = clf.save(out)
    meta = {"model": out.name, "sha256": digest, "trained": time.time(), "threshold": THRESHOLD,
            "fit": {"positive": [p.name for p in pos_fit], "negative": [p.name for p in neg_fit]},
            "held_out": {"positive": [p.name for p in pos_held], "negative": [p.name for p in neg_held]},
            "eval": None}
    _write_meta(out, meta)
    return meta


def meta_path(model: Path) -> Path:
    return model.with_suffix(".json")


def _write_meta(model: Path, meta: dict) -> None:
    p = meta_path(model)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(meta, fh, indent=2)


def evaluate(data: Path | None = None, model: Path | None = None, models: Path | None = None) -> dict:
    data, model = data or DATA, model or MODEL
    meta = json.loads(meta_path(model).read_text())
    if meta.get("sha256") != file_hash(model):
        raise RuntimeError("model file changed since training; run `jarvis wake train` again")
    clf, pre, t = Classifier.load(model), audio_features(models), float(meta.get("threshold", THRESHOLD))
    held = meta["held_out"]
    pos = [clf.clip_peak(pre, load_wav(data / "positive" / n)) for n in held["positive"]]
    neg = [clf.clip_peak(pre, load_wav(data / "negative" / n)) for n in held["negative"]]
    frr = sum(s < t for s in pos) / len(pos) if pos else 1.0
    far = sum(s >= t for s in neg) / len(neg) if neg else 1.0
    enough = len(pos) >= MIN_HELD_POS and len(neg) >= MIN_HELD_NEG
    res = {"held_positive": len(pos), "held_negative": len(neg), "false_reject_rate": round(frr, 3),
           "false_accept_rate": round(far, 3), "threshold": t, "pass_frr": PASS_FRR, "pass_far": PASS_FA,
           "enough_data": enough, "passed": bool(enough and frr <= PASS_FRR and far <= PASS_FA),
           "positive_scores": [round(s, 3) for s in pos], "negative_scores": [round(s, 3) for s in neg],
           "sha256": meta["sha256"], "at": time.time()}
    meta["eval"] = res
    _write_meta(model, meta)
    return res


def load_enabled(model: Path | None = None) -> Classifier | None:
    """The classifier, only if its stored eval passed for this exact file. Called only when
    `wake_word.custom_jarvis` is true in config."""
    model = model or MODEL
    try:
        meta = json.loads(meta_path(model).read_text())
        ev = meta.get("eval") or {}
        if not ev.get("passed") or ev.get("sha256") != file_hash(model):
            return None
        return Classifier.load(model)
    except (OSError, ValueError, KeyError):
        return None


# ---- recording (only ever from `jarvis wake record`) ---------------------------------------------------
async def _capture(frames, seconds: float) -> np.ndarray:
    got = []
    async for f in frames:
        got.append(f)
        if len(got) * FRAME / SR >= seconds:
            break
    return np.concatenate(got) if got else np.zeros(0, np.int16)


async def record(n_pos: int, n_neg: int, frames_factory=None, data: Path | None = None, ask=input,
                 say=print) -> tuple[int, int]:
    """Guided capture. Each take waits for Enter, so nothing is recorded without the user pressing it."""
    data = data or DATA
    if frames_factory is None:
        import features.wake_word as wake
        frames_factory = wake.mic_frames
    stamp = time.strftime("%Y%m%d-%H%M%S")
    say(f"Recording {n_pos} takes of \"Jarvis\" ({CLIP_S} s each) and {n_neg} ambient clips into {data} (0600).")
    say("Stop jarvisd's listeners first if the mic is busy. Ctrl-C at any prompt stops; nothing else is recorded.")
    pos = neg = 0
    for kind, n, prompt in (("positive", n_pos, "say just \"Jarvis\" once, normally"),
                            ("negative", n_neg, "stay quiet or talk/type normally WITHOUT saying Jarvis")):
        for k in range(n):
            ask(f"[{kind} {k + 1}/{n}] Press Enter, then {prompt} (recording {CLIP_S} s)... ")
            frames = frames_factory()
            try:
                pcm = await _capture(frames, CLIP_S)
            finally:
                await frames.aclose()
            save_wav(data / kind / f"{stamp}-{k:03d}.wav", pcm)
            pos, neg = (pos + 1, neg) if kind == "positive" else (pos, neg + 1)
    say(f"Saved {pos} positive and {neg} negative clips. Next: jarvis wake train")
    return pos, neg


# ---- CLI --------------------------------------------------------------------------------------------------
def cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="jarvis wake")
    sub = ap.add_subparsers(dest="action", required=True)
    r = sub.add_parser("record", help="guided capture of \"Jarvis\" takes and ambient negatives")
    r.add_argument("--positives", type=int, default=30)
    r.add_argument("--negatives", type=int, default=15)
    sub.add_parser("train", help="train the plain-\"Jarvis\" classifier on openWakeWord embeddings")
    sub.add_parser("eval", help="false accept / reject rates on the held-out clips")
    sub.add_parser("status")
    sub.add_parser("adaptive", help="replay the adaptive-threshold shadow log against wake outcomes")
    a = ap.parse_args(argv)
    try:
        if a.action == "record":
            asyncio.run(record(a.positives, a.negatives))
        elif a.action == "train":
            m = train()
            print(f"trained {m['model']}: fit {len(m['fit']['positive'])}+/{len(m['fit']['negative'])}-, "
                  f"held out {len(m['held_out']['positive'])}+/{len(m['held_out']['negative'])}-. "
                  "Next: jarvis wake eval")
        elif a.action == "eval":
            res = evaluate()
            print(json.dumps({k: v for k, v in res.items() if not k.endswith("_scores")}, indent=2))
            print("PASSED: to use it, set wake_word.settings.custom_jarvis = true in config/features.json and "
                  "restart jarvisd." if res["passed"] else "NOT passed: record more takes, retrain, re-evaluate.")
            return 0 if res["passed"] else 2
        elif a.action == "status":
            meta = json.loads(META.read_text()) if META.is_file() else None
            print(json.dumps({"positives": len(clips("positive")), "negatives": len(clips("negative")),
                              "model": MODEL.is_file(), "eval": (meta or {}).get("eval") and
                              {k: meta["eval"][k] for k in ("passed", "false_reject_rate", "false_accept_rate")},
                              "usable": load_enabled() is not None}, indent=2))
        elif a.action == "adaptive":
            from core import traces
            from features import adaptive_wake
            db = traces.db_path()
            sig = traces.store(db).signals(time.time() - traces.RETENTION_DAYS * 86400) if db.exists() else []
            print(json.dumps(adaptive_wake.report(sig), indent=2))
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"jarvis wake {a.action}: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nstopped")
        return 130
    return 0
