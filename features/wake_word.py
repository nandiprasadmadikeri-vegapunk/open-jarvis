"""F6 Wake word: "Hey Jarvis" starts listening hands-free; the command ends at a pause and is sent like Talk.

Detection runs locally (openWakeWord, ONNX) on the microphone stream; no audio leaves the machine until the
wake word fires. Listening is suspended while Jarvis speaks or Talk is recording, plus a cooldown after.
"""
import asyncio
import time
from collections import deque
from pathlib import Path

import numpy as np
from openwakeword.model import Model  # imported here, on the main thread: a worker-thread import races

from core import self_echo, traces
from core.audio import REC_ARGV
from core.endpoint import SmartEnd
from core.jarvisd import HOME, Feature
from core.speech import FFPLAY, PcmPlayer
from core.usage import measure

MODELS = HOME / "models"
VOICE = HOME / "voice"  # the user's own takes and the filter trained on them (`jarvis train-voice`)
VERIFIER = VOICE / "verifier.pkl"
GATE = 0.05  # base score from which the voice filter decides instead (the user's real tries scored 0.07-0.43)
WAKE = "hey_jarvis_v0.1"
FRAME = 1280  # 80 ms at 16 kHz: the detector's native step
FRAME_S = FRAME / 16000
SPOKEN = 19  # frames (1.5 s): the score appears after the words, so their loudness is looked for this far back
# Raw samples openWakeWord keeps for its streaming melspectrogram: a frame needs only itself plus 480 samples.
# The library keeps 10 s and copies all of it into a list on every frame (audit 2026-11-28, docs/ARCHITECTURE.md).
STREAM_KEEP = 4 * FRAME


def level(frame: np.ndarray) -> float:
    a = frame.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean((a - a.mean()) ** 2)))  # without the mic's DC offset, as in core.audio


def model_kwargs() -> dict:
    return dict(wakeword_models=[str(MODELS / f"{WAKE}.onnx")], inference_framework="onnx",
                melspec_model_path=str(MODELS / "melspectrogram.onnx"),
                embedding_model_path=str(MODELS / "embedding_model.onnx"))


class Detector:
    """openWakeWord over the three ONNX files in ~/.jarvis/models (see README.md for their sources),
    plus the user's voice filter when one has been trained."""

    def __init__(self, verifier: Path | None = None, custom: bool = False):
        missing = [n for n in ("melspectrogram", "embedding_model", WAKE) if not (MODELS / f"{n}.onnx").is_file()]
        if missing:
            raise RuntimeError(f"wake-word models missing in {MODELS}: {', '.join(missing)}")
        extra = {}
        if verifier is not None and verifier.is_file():
            extra = {"custom_verifier_models": {WAKE: str(verifier)}, "custom_verifier_threshold": GATE}
        self.filtered = bool(extra)
        self.model = Model(**model_kwargs(), **extra)
        trim_stream_buffer(self.model)
        self.custom = None  # plain "Jarvis" (features/custom_wake.py): only with custom_jarvis=true and a passed eval
        if custom:
            from features import custom_wake
            self.custom = custom_wake.load_enabled()

    def score(self, frame: np.ndarray) -> float:
        """One 80 ms frame (FRAME samples), as the mic delivers it."""
        with measure("wake_word", "hey_jarvis_v0.1", units=0.08, energy=False):  # no RAPL read 12x a second
            score = float(self.model.predict(frame)[WAKE])
        if self.custom is not None:  # same embeddings the base model just computed, no extra audio pass
            score = max(score, self.custom.score(self.model.preprocessor.get_features(16)))
        return score

    def reset(self) -> None:
        self.model.reset()


def trim_stream_buffer(model) -> None:
    """openWakeWord 0.6.0 keeps 10 s of raw audio in a deque and turns all 160,000 samples into a list on every
    frame (`list(raw_data_buffer)[-n-480:]`), only to use the last 1,760: 5 ms of the ~9 ms each 80 ms frame cost,
    on jarvisd's event loop. Fed one frame at a time it never reads further back, so a short buffer scores
    identically (tests/test_wake.py). Any other library layout is left alone."""
    pre = getattr(model, "preprocessor", None)
    buf = getattr(pre, "raw_data_buffer", None)
    if isinstance(buf, deque) and (buf.maxlen is None or buf.maxlen > STREAM_KEEP):
        pre.raw_data_buffer = deque(buf, maxlen=STREAM_KEEP)


async def mic_frames():
    from core import aec
    proc = await asyncio.create_subprocess_exec(*aec.rec_argv(REC_ARGV), stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.DEVNULL)
    try:
        while True:
            yield np.frombuffer(await proc.stdout.readexactly(FRAME * 2), "<i2")
    except asyncio.IncompleteReadError:
        return  # the microphone went away; jarvisd restarts this loop later
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def command(frames, floor: float, silence_s: float, cap_s: float, start_s: float = 8.0,
                  settle_s: float = 0.5, ender=None) -> bytes:
    """Record what follows the wake word until a pause of `silence_s` after speech, or `cap_s` in all.

    Gives up after `start_s` if no speech starts at all. `silence_s` is long enough (1.8 s by default) that a
    thinking pause mid-sentence doesn't end the recording.

    The first `settle_s` is recorded but not judged, so the chime and the tail of "Jarvis" can't end it.
    With `ender` (a core.endpoint.SmartEnd), each pause is judged by its words instead of `silence_s` alone.
    """
    gate, buf, quiet, heard = max(0.01, floor * 2.5), [], 0.0, False
    pcm = lambda: np.concatenate(buf).astype("<i2").tobytes()  # noqa: E731
    try:
        while len(buf) * FRAME_S < cap_s and (frame := await anext(frames, None)) is not None:
            buf.append(frame)
            if len(buf) * FRAME_S <= settle_s:
                continue
            if level(frame) > gate:
                heard, quiet = True, 0.0
            else:
                quiet += FRAME_S
            if heard and (ender.should_stop(quiet, pcm) if ender else quiet >= silence_s):
                break
            if not heard and len(buf) * FRAME_S >= start_s:
                break
    finally:
        if ender:
            ender.close()
    return pcm() if buf else b""


async def listen(j, frames, detector, chime=lambda: None) -> None:
    s = j.registry.settings("wake_word")
    threshold, hold_frames = float(s["threshold"]), round(float(s["cooldown_s"]) / FRAME_S)
    hold, recent = 0, []
    from features import adaptive_wake
    amode, shadow = adaptive_wake.mode_of(s), adaptive_wake.ShadowLog()
    adapt = adaptive_wake.AdaptiveThreshold.from_settings(threshold, s)
    miss, since = (0.0, 0.0), 0  # best (score, mic level) that fell short, and frames since it
    j.wake_stats["running"] = True
    async for frame in frames:
        if getattr(j, "mic_owner", None):  # always_listen owns the mic and runs the wake word itself
            j.wake_stats["running"], j.wake_stats["standby"] = False, j.mic_owner
            return
        j.wake_stats["frames"] += 1
        why = ("recording" if j.audio.recording else "speaking" if j.speech.busy() or PcmPlayer.active
               else "echo-tail" if self_echo.quiet_for() < self_echo.TAIL_S
               else j.state if j.state in ("listening", "transcribing") else "")
        j.wake_stats["suspended"] = why
        if why:
            hold = hold_frames  # suspended: never hear Jarvis's own voice or interrupt Talk
            continue
        if hold:
            hold -= 1
            continue
        recent = (recent + [level(frame)])[-25:]
        score = detector.score(frame)
        j.wake_stats["peak"] = round(max(j.wake_stats["peak"], score), 3)
        accept = score >= threshold
        if amode != "off":
            d = adapt.observe(score, recent[-1])
            accept = d.adaptive_accept if amode == "on" else accept
            j.wake_stats["adaptive_threshold"] = round(d.effective, 3)
            done = shadow.push(d)
            if accept:  # recording starts now: log this utterance before the loop leaves
                done = shadow.flush()
            if done is not None:
                adaptive_wake.note(j, done, "wake_word", amode)
        if not accept:
            if score >= 0.1:
                miss, since = (max(miss[0], score), max(miss[1], *recent[-SPOKEN:])), 0
            elif miss[0]:
                since += 1
                if since * FRAME_S >= 1.0:  # one line per utterance, once it has passed
                    j.log.info("wake near miss score=%.3f level=%.3f (threshold %.2f)", *miss, threshold)
                    traces.note(j, "wake_near_miss", score=miss[0], threshold=threshold, source="wake_word")
                    miss = (0.0, 0.0)
            continue
        detector.reset()
        miss = (0.0, 0.0)
        j.log.info("wake word heard score=%.3f level=%.3f", score, max(recent[-SPOKEN:]))
        traces.note(j, "wake", score=score, source="wake_word")
        j.set_state("listening")
        chime()
        t0 = time.monotonic()
        from core.vad import make_ender
        ender = make_ender(j, source="wake", feature="wake_word", fs=s, silence_s=float(s["silence_s"]),
                           cloud_stt=j.stt, log=j.log, short_replies=j.expects_confirmation(j.active_session))
        try:
            pcm = await command(frames, float(np.percentile(recent, 20)), float(s["silence_s"]),
                                float(s["max_seconds"]), float(s["start_timeout_s"]), ender=ender)
        except BaseException:
            # Cut off mid-command (the feature switched off, a CLI voice tool pausing it, jarvisd stopping): never
            # leave "listening" behind, which deafens always_listen and this loop until something speaks.
            if j.state == "listening":
                j.set_state("idle")
            raise
        j.spawn(j.hear(pcm, j.active_session, "wake", (time.monotonic() - t0) * 1000, text=ender.ready_text(),
                       prefix=ender.prefix(),
                       started=t0))
        hold = hold_frames


async def calibrate(frames, detector, seconds: float = 15.0) -> list[dict]:
    """What the detector makes of your voice: one entry per utterance that scored at all (nothing is kept)."""
    hits, n, last, recent = [], 0, -100, []
    async for frame in frames:
        score = detector.score(frame)
        recent = (recent + [level(frame)])[-SPOKEN:]
        if score >= 0.02:
            if (n - last) * FRAME_S > 1.0:
                hits.append({"at": round(n * FRAME_S, 1), "score": 0.0, "level": 0.0})
            last = n
            hits[-1]["score"] = round(max(hits[-1]["score"], score), 3)
            hits[-1]["level"] = round(max(hits[-1]["level"], *recent), 3)
        n += 1
        if n * FRAME_S >= seconds:
            break
    return hits


def _chime_pcm() -> bytes:
    t = np.arange(int(0.07 * 16000)) / 16000
    notes = [np.sin(2 * np.pi * f * t) * np.hanning(t.size) for f in (880, 1320)]
    return (0.25 * np.concatenate(notes) * 32767).astype("<i2").tobytes()


async def _chime() -> None:
    from core import aec
    proc = await asyncio.create_subprocess_exec(*FFPLAY, "-ar", "16000", "-i", "pipe:0", env=aec.play_env(),
                                                stdin=asyncio.subprocess.PIPE,
                                                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await proc.communicate(_chime_pcm())


async def run(j) -> None:
    detector = await asyncio.to_thread(Detector, VERIFIER, bool(j.registry.settings("wake_word").get("custom_jarvis")))  # model loading blocks; keep the event loop free
    j.wake_stats["voice_filter"] = detector.filtered
    while True:
        while getattr(j, "mic_owner", None):  # stand down: one mic reader, one wake word, never two commands
            j.wake_stats["running"], j.wake_stats["standby"] = False, j.mic_owner
            await asyncio.sleep(1)
        j.wake_stats["standby"] = ""
        frames = mic_frames()
        try:
            await listen(j, frames, detector, chime=lambda: j.spawn(_chime()))
        finally:
            await frames.aclose()
        if not getattr(j, "mic_owner", None):
            return  # the microphone went away; jarvisd restarts this loop later


async def self_test(j):
    try:
        await asyncio.to_thread(Detector)
    except Exception as exc:
        return False, str(exc)
    return True, f"{WAKE} loaded"


FEATURE = Feature(
    id="wake_word", label="Hey Jarvis", enabled_by_default=True, run=run, self_test=self_test,
    description="Always on: say \"Hey Jarvis\" any time, even while I'm working (local detection; mic stays open)",
    settings={"threshold": 0.7, "cooldown_s": 1.5, "silence_s": 1.8, "start_timeout_s": 8.0, "max_seconds": 60,
              "smart_end": True, "quick_s": 0.7, "long_s": 4.0, "max_checks": 4,
              "adaptive": "shadow", "adaptive_max_up": 0.15, "adaptive_max_down": 0.1, "adaptive_z_min": 4.0,
              "custom_jarvis": False},
)


# --- the user's voice filter (`jarvis train-voice`) ---------------------------------------------------------

def clip_peak(model, clip: np.ndarray) -> float:
    """Best score over one clip, padded with silence: the model warms up on the lead-in and scores after the words."""
    pad = np.zeros(16000, np.int16)
    audio = np.concatenate([pad, clip.astype(np.int16), pad])
    model.reset()
    return max(float(model.predict(audio[i:i + FRAME])[WAKE]) for i in range(0, len(audio) - FRAME, FRAME))


def train_verifier(positives: list[np.ndarray], negatives: list[np.ndarray], out: Path) -> int:
    """Fit openWakeWord's verifier on the user's takes. Returns how many takes the base model scored at all.

    The library's own trainer keeps only frames scoring 0.5 or more, which drops exactly the takes it misses;
    this keeps frames from GATE up instead."""
    import pickle
    from openwakeword.custom_verifier_model import get_reference_clip_features, train_verifier_model
    base = Model(**model_kwargs())
    pad = np.zeros(16000, np.int16)
    pos, used = [], 0
    for clip in positives:
        base.reset()
        f = get_reference_clip_features(np.concatenate([pad, clip, pad]), base, WAKE, threshold=GATE, N=5)
        if len(f):
            pos.append(f)
            used += 1
    if not pos:
        raise RuntimeError("the wake-word model didn't score any take at all, so there is nothing to train on")
    neg = []
    for clip in negatives:
        base.reset()
        neg.append(get_reference_clip_features(np.concatenate([pad, clip, pad]), base, WAKE, threshold=0.0, N=1))
    p, n = np.vstack(pos), np.vstack(neg)
    clf = train_verifier_model(np.vstack((p, n)), np.array([1] * len(p) + [0] * len(n)))
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(clf, fh)
    tmp.replace(out)
    return used
