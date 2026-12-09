"""core/aec.py: the echo-cancel module's command builder, load/adopt/unload, and the fallback when it fails."""
import logging

import pytest

from core import aec
from core.audio import REC_ARGV

LOG = logging.getLogger("test-aec")
SOURCES_OK = "5781\tjarvis_aec_source\tPipeWire\tfloat32le 2ch 48000Hz\tSUSPENDED\n"


@pytest.fixture(autouse=True)
def clean():
    aec.state.update(on=False, module=None, adopted=False, error=None)
    yield
    aec.state.update(on=False, module=None, adopted=False, error=None)


class Pactl:
    def __init__(self, modules="", load=(0, "536870916"), sources=SOURCES_OK):
        self.modules, self.load, self.sources, self.calls = modules, load, sources, []

    async def __call__(self, argv):
        self.calls.append(argv)
        if argv[1:3] == ["list", "short"]:
            return 0, self.modules if argv[3] == "modules" else self.sources
        if argv[1] == "load-module":
            return self.load
        return 0, ""


def test_command_builder():
    assert aec.load_argv() == ["pactl", "load-module", "module-echo-cancel", "aec_method=webrtc",
                               "source_name=jarvis_aec_source", "sink_name=jarvis_aec_sink"]
    assert aec.unload_argv(536870916) == ["pactl", "unload-module", "536870916"]
    with pytest.raises(ValueError):
        aec.unload_argv("1; rm -rf ~")


def test_routing_only_while_on():
    assert aec.rec_argv(REC_ARGV) == REC_ARGV and aec.play_env() is None
    aec.state["on"] = True
    argv = aec.rec_argv(REC_ARGV)
    assert argv[-3:] == ["--target", "jarvis_aec_source", "-"] and argv[:-3] == REC_ARGV[:-1]
    assert aec.play_env()["PIPEWIRE_PROPS"] == "{ target.object = jarvis_aec_sink }"


async def test_load_then_unload_never_touches_defaults():
    p = Pactl()
    assert await aec.start(LOG, p) and aec.status() == {"on": True, "module": 536870916, "error": None}
    await aec.stop(LOG, p)
    assert p.calls[-1] == ["pactl", "unload-module", "536870916"] and not aec.state["on"]
    assert not any("set-default" in " ".join(c) for c in p.calls)


async def test_adopts_a_module_left_loaded():
    p = Pactl(modules="7\tmodule-echo-cancel\taec_method=webrtc source_name=jarvis_aec_source sink_name=x\t\n")
    assert await aec.start(LOG, p) and aec.state["module"] == 7
    assert not any(c[1] == "load-module" for c in p.calls)


@pytest.mark.parametrize("pactl", [Pactl(load=(1, "Failure: Module initialization failed")),
                                   Pactl(sources="55\talsa_input\n")])
async def test_falls_back_when_unavailable(pactl, caplog):
    assert not await aec.start(LOG, pactl)
    assert not aec.state["on"] and aec.state["error"] and aec.play_env() is None
    assert aec.rec_argv(REC_ARGV) == REC_ARGV and "aec unavailable" in caplog.text


async def test_falls_back_when_pactl_is_missing():
    async def missing(argv):
        raise FileNotFoundError("pactl")
    assert not await aec.start(LOG, missing) and aec.state["error"] == "pactl"


async def test_recorder_and_player_follow_the_state(monkeypatch):
    import asyncio
    from core.audio import Recorder
    from core.speech import PcmPlayer
    seen = []

    async def fake_exec(*argv, **kw):
        seen.append((argv, kw.get("env")))
        raise RuntimeError("stop here")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    aec.state["on"] = True
    for start in (Recorder().start, PcmPlayer(16000).start):
        with pytest.raises(RuntimeError):
            await start()
    assert "jarvis_aec_source" in seen[0][0]
    assert seen[1][1]["PIPEWIRE_PROPS"].endswith("jarvis_aec_sink }")
