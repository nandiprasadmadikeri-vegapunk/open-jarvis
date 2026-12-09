import asyncio

import pytest

from core.speech import FFPLAY, PcmPlayer, SpeechQueue, normalize_for_speech


@pytest.mark.parametrize("raw, spoken", [
    ("**Done.** Tests pass.", "Done. Tests pass."),
    ("Fixed `parse()` in ~/app/core/x.py today.", "Fixed in today."),
    ("See [the docs](https://example.com/a) and https://x.io/y now.", "See the docs and now."),
    ("Edited src/app/main.tsx and README.md.", "Edited and."),
    ("Coverage is 95% & rising -> good", "Coverage is 95 percent and rising to good"),
    ("# Heading\n- item one", "Heading item one"),
    ("Before\n```py\nprint(1)\n```\nAfter", "Before After"),
    ("Linked [[Project Plan|the plan]] and [[Notes]].", "Linked the plan and Notes."),
    ("It is ~3 GB, about #2 of 5.", "It is about 3 GB, about number 2 of 5."),
    ("Room is 21°C.", "Room is 21 degrees Celsius."),
])
def test_normaliser(raw, spoken):
    assert normalize_for_speech(raw) == spoken


class FakePlayer:
    def __init__(self, log):
        self.log = log

    async def start(self):
        pass

    async def write(self, chunk):
        self.log.append(("write", chunk))

    async def finish(self):
        self.log.append(("finish",))

    def kill(self):
        self.log.append(("kill",))


def make_queue(stale_s=5.0, chunk_delay=0.02, chunks=5):
    log, spoken, speaking = [], [], []

    async def synth(text, meta):
        for i in range(chunks):
            await asyncio.sleep(chunk_delay)
            yield f"{text}:{i}".encode()

    q = SpeechQueue(synth, lambda: FakePlayer(log), on_speaking=speaking.append,
                    on_spoken=lambda text, meta, stages: spoken.append(text), stale_s=stale_s)
    return q, log, spoken, speaking


async def run_until_idle(q, task, timeout=2.0):
    for _ in range(int(timeout / 0.01)):
        await asyncio.sleep(0.01)
        if not q.busy():
            return
    raise AssertionError("queue never went idle")


async def test_reply_cuts_narration_and_guard_jumps_the_queue():
    q, log, spoken, _ = make_queue()
    task = asyncio.ensure_future(q.run())
    q.request("narration", "narration")
    await asyncio.sleep(0.03)  # narration is mid-stream
    q.request("reply B", "reply")
    q.request("later narration", "narration")
    q.request("guard question", "guard")
    await run_until_idle(q, task)
    task.cancel()
    assert ("kill",) in log  # narration was cut, not finished
    assert spoken == ["guard question", "reply B", "later narration"]


async def test_stop_all_is_barge_in():
    q, log, spoken, speaking = make_queue(chunk_delay=0.05)
    task = asyncio.ensure_future(q.run())
    q.request("a long reply")
    q.request("queued reply")
    await asyncio.sleep(0.07)
    await q.stop_all()
    assert ("kill",) in log and spoken == [] and not q.busy()
    q.request("after barge-in")
    await run_until_idle(q, task)
    task.cancel()
    assert spoken == ["after barge-in"]
    assert speaking[-1] is False


async def test_stale_narration_is_dropped():
    q, _, spoken, _ = make_queue(stale_s=0.05)
    task = asyncio.ensure_future(q.run())
    q.request("reply first")  # 5 x 20 ms: the narration below waits past 50 ms
    q.request("old narration", "narration")
    await run_until_idle(q, task)
    task.cancel()
    assert spoken == ["reply first"]


def test_ffplay_flags_use_ch_layout():
    # FFmpeg 9 dropped `-ac` for the raw demuxer ("Option not found"); see docs/ARCHITECTURE.md.
    assert "-ac" not in FFPLAY and FFPLAY[FFPLAY.index("-ch_layout") + 1] == "mono"


async def test_player_keeps_samples_whole_across_odd_chunks(tmp_path):
    out = tmp_path / "pcm"
    p = PcmPlayer(16000, argv=["sh", "-c", f"cat > {out}"])
    await p.start()
    data = bytes(range(256)) * 25
    await p.write(data[:3])  # an HTTP chunk boundary inside a sample
    await p.write(data[3:])
    await p.finish()
    assert out.read_bytes() == data


async def test_levels_follow_playback_and_end_at_zero():
    # Regression: the closing 0 came before level timers still due, so the HUD bars stayed up after speech.
    levels = []
    p = PcmPlayer(16000, on_level=levels.append, argv=["sh", "-c", "cat > /dev/null; sleep 0.3"])  # plays ~0.3 s
    p.LEAD_S = 0
    await p.start()
    await p.write(b"\xff\x3f" * 8000)  # 0.5 s of loud audio: some levels fall due after the player ends
    await p.finish()
    n = len(levels)
    assert n >= 4 and levels[-1] == 0.0 and max(levels) > 0.5
    await asyncio.sleep(0.4)
    assert len(levels) == n  # nothing lands after the closing 0
