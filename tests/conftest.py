import asyncio
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
# Before core.jarvisd is imported: never touch the real ~/.jarvis or config/features.json.
_TMP = Path(tempfile.mkdtemp(prefix="jarvis-test-"))
os.environ["JARVIS_HOME"] = str(_TMP / "home")
os.environ["JARVIS_CONFIG"] = str(_TMP / "features.json")


def _copy_config(dest):
    """Copy the live config, but pin speak_typed to its default (off): the HUD toggle writes the live file."""
    import json
    data = json.loads((ROOT / "config" / "features.json").read_text())
    data["features"].setdefault("speak_typed", {})["enabled"] = False
    # The older recorder tests exercise the Scribe word checks; tests/test_vad_endpoint.py sets "vad" itself.
    data["endpointing"] = {**data.get("endpointing", {}), "engine": "scribe"}
    Path(dest).write_text(json.dumps(data, indent=2))


_copy_config(_TMP / "features.json")

from core.jarvisd import Jarvis, Registry  # noqa: E402


class FakeQueue:
    def __init__(self):
        self.requests, self.stopped = [], 0

    def request(self, text, priority="reply", meta=None):
        self.requests.append((text, priority, meta))

    async def stop_all(self):
        self.stopped += 1

    def busy(self):
        return False


class FakeRecorder:
    def __init__(self, pcm=b""):
        self.pcm, self.recording, self.max_bytes, self.on_cap, self.starts = pcm, False, 0, None, 0

    async def start(self):
        self.recording, self.starts = True, self.starts + 1

    async def stop(self):
        self.recording = False
        return self.pcm

    def elapsed_ms(self):
        return 1500.0


class FakeStt:
    def __init__(self, text=""):
        self.text, self.calls = text, 0

    async def transcribe(self, pcm):
        self.calls += 1
        return self.text


def tone(seconds=0.6, amp=0.3, rate=16000, lead_silence=0.3):
    """PCM s16le: a little silence, then a tone burst (a stand-in for speech)."""
    t = np.arange(int(seconds * rate)) / rate
    burst = amp * np.sin(2 * np.pi * 220 * t)
    sig = np.concatenate([np.zeros(int(lead_silence * rate)), burst, np.zeros(int(0.2 * rate))])
    return (sig * 32767).astype("<i2").tobytes()


@pytest.fixture(autouse=True)
def _fresh_self_echo():
    """core/self_echo.py is process-wide state: every test starts with nothing played or spoken."""
    from core import self_echo
    self_echo.reset()
    yield
    self_echo.reset()


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "features.json"
    _copy_config(path)
    return path


@pytest.fixture
def jv(cfg):
    j = Jarvis(Registry(cfg), env={})
    j.speech, j.audio, j.stt = FakeQueue(), FakeRecorder(), FakeStt()
    j.settle_delay = 0.01
    return j


async def drain(j):
    for _ in range(20):
        if not j.tasks:
            return
        await asyncio.gather(*list(j.tasks), return_exceptions=True)


def attach_queue(j, sid="S1"):
    q = asyncio.Queue()
    j.attach(sid, q)
    return q


def events(q):
    import json
    out = []
    while not q.empty():
        out.append(json.loads(q.get_nowait()))
    return out
