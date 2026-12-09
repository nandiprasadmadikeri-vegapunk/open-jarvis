"""Echo cancellation: PipeWire's echo-cancel module (WebRTC), loaded at runtime by jarvisd and unloaded on exit.

`pactl load-module module-echo-cancel` adds a source and a sink without touching the system defaults and
without restarting PipeWire. jarvisd records from the source (`pw-record --target`) and plays TTS into the sink,
so the canceller knows what is being played and removes it from what the mic hears. Config: top-level `"aec"`
in features.json (default true). Any failure leaves `state["on"]` False and everything works as before.

Routing note (2026-11-27): ffplay plays through SDL's PipeWire backend, which ignores `PULSE_SINK`; the
stream only reaches our sink with `PIPEWIRE_PROPS='{ target.object = jarvis_aec_sink }'`.
"""
from __future__ import annotations

import asyncio
import os

SOURCE, SINK = "jarvis_aec_source", "jarvis_aec_sink"
ARGS = ("aec_method=webrtc", f"source_name={SOURCE}", f"sink_name={SINK}")
state: dict = {"on": False, "module": None, "adopted": False, "error": None}


def load_argv() -> list[str]:
    return ["pactl", "load-module", "module-echo-cancel", *ARGS]


def unload_argv(module: int | str) -> list[str]:
    return ["pactl", "unload-module", str(int(module))]


def find_module(listing: str) -> int | None:
    """Our module's id in `pactl list short modules`, if one is already loaded (say, after a crash)."""
    for line in listing.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[1] == "module-echo-cancel" and f"source_name={SOURCE}" in parts[2]:
            return int(parts[0])
    return None


async def _run(argv: list[str]) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.STDOUT)
    out, _ = await asyncio.wait_for(proc.communicate(), 10)
    return proc.returncode, out.decode(errors="replace").strip()


async def start(log, run=_run) -> bool:
    """Load (or adopt) the module and check the source exists. False, logged, on any failure."""
    state.update(on=False, module=None, adopted=False, error=None)
    try:
        rc, out = await run(["pactl", "list", "short", "modules"])
        mid = find_module(out) if rc == 0 else None
        if mid is None:
            rc, out = await run(load_argv())
            if rc != 0 or not out.strip().isdigit():
                raise RuntimeError(f"load-module failed: {out[:120]}")
            mid = int(out.strip())
        else:
            state["adopted"] = True
        state["module"] = mid
        rc, out = await run(["pactl", "list", "short", "sources"])
        if rc != 0 or SOURCE not in out:
            raise RuntimeError("echo-cancel source did not appear")
    except Exception as exc:
        state["error"] = str(exc) or type(exc).__name__
        log.warning("aec unavailable, using the plain mic and speaker: %s", state["error"])
        if state["module"] is not None:
            await stop(log, run)
        return False
    state["on"] = True
    log.info("aec on module=%s adopted=%s", state["module"], state["adopted"])
    return True


async def stop(log, run=_run) -> None:
    mid, state["module"] = state["module"], None
    state["on"] = False
    if mid is None:
        return
    try:
        rc, out = await run(unload_argv(mid))
        log.info("aec off module=%s rc=%s", mid, rc)
    except Exception as exc:
        log.warning("aec unload failed: %s", exc)


def rec_argv(base: list[str]) -> list[str]:
    """pw-record's argv, aimed at the echo-cancelled source while AEC is on."""
    if not state["on"] or "--target" in base:
        return list(base)
    return [*base[:-1], "--target", SOURCE, base[-1]]


def play_env() -> dict | None:
    """The environment for ffplay: into the echo-cancel sink while AEC is on, else the default (None)."""
    if not state["on"]:
        return None
    return {**os.environ, "PIPEWIRE_PROPS": f"{{ target.object = {SINK} }}", "PULSE_SINK": SINK}


def status() -> dict:
    return {"on": state["on"], "module": state["module"], "error": state["error"]}
