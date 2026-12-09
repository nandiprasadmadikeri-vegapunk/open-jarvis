"""Jarvis's eyes: one screenshot (GNOME portal) or one camera frame (ffmpeg v4l2), saved where Claude can Read it.

    python -m helpers.eyes screen|camera [--out FILE]   -> prints the image path, or `error: ...` and exits 1

Captures live in ~/.jarvis/run/eyes (0700) and are deleted after KEEP_S, so pictures of the screen or the room
don't pile up. Nothing is uploaded here; Claude reads the file only when the user asked to look.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

EYES = Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis")) / "run" / "eyes"
KEEP_S = 600
CAMERA = os.environ.get("JARVIS_CAMERA", "/dev/video0")
CAMERA_TIMEOUT_S = 10.0
WARMUP_FRAMES = 15  # the first frames of a UVC camera are dark while its exposure settles


class EyesError(Exception):
    pass


def _target(kind: str, ext: str) -> Path:
    EYES.mkdir(parents=True, exist_ok=True)
    os.chmod(EYES, 0o700)
    now = time.time()
    for old in EYES.iterdir():
        if now - old.stat().st_mtime > KEEP_S:
            old.unlink(missing_ok=True)
    return EYES / f"{kind}-{time.strftime('%H%M%S')}.{ext}"


def screen(out: Path, timeout: float = 30.0) -> Path:
    """xdg-desktop-portal Screenshot, non-interactive. On Wayland, X11 grabbers return black frames."""
    from jeepney import DBusAddress, MatchRule, message_bus, new_method_call
    from jeepney.io.blocking import Proxy, open_dbus_connection

    with open_dbus_connection(bus="SESSION") as conn:
        token = f"jarvis{os.getpid()}"
        handle = f"/org/freedesktop/portal/desktop/request/{conn.unique_name[1:].replace('.', '_')}/{token}"
        rule = MatchRule(type="signal", interface="org.freedesktop.portal.Request", member="Response", path=handle)
        Proxy(message_bus, conn).AddMatch(rule)
        with conn.filter(rule) as queue:
            portal = DBusAddress("/org/freedesktop/portal/desktop", bus_name="org.freedesktop.portal.Desktop",
                                 interface="org.freedesktop.portal.Screenshot")
            conn.send_and_get_reply(new_method_call(portal, "Screenshot", "sa{sv}", (
                "", {"handle_token": ("s", token), "interactive": ("b", False)})))
            try:
                code, results = conn.recv_until_filtered(queue, timeout=timeout).body
            except TimeoutError:
                raise EyesError("the screenshot portal did not answer (a permission dialog may be open)") from None
    if code != 0:
        raise EyesError("screenshot refused: allow it in Settings > Apps > Screenshots, then ask again")
    src = Path(urllib.parse.unquote(urllib.parse.urlparse(results["uri"][1]).path))
    shutil.move(src, out)  # the portal always saves into ~/Pictures; never leave a copy there
    return out


def camera(out: Path, device: str = CAMERA, timeout: float = CAMERA_TIMEOUT_S) -> Path:
    argv = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "v4l2",
            "-input_format", "mjpeg", "-video_size", "1280x720", "-i", device,  # sharp enough; default is 640x480
            "-vf", f"select=gte(n\\,{WARMUP_FRAMES})", "-frames:v", "1", "-q:v", "3", str(out)]
    try:
        run = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:  # a camera held by another app can hang forever: never wait past this
        raise EyesError(f"the camera did not deliver a frame within {timeout:.0f} s (is another app using it?)") from None
    if run.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise EyesError(f"camera capture failed: {(run.stderr or 'no frame').strip().splitlines()[-1][:160]}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis eyes")
    ap.add_argument("what", choices=["screen", "camera"])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    out = a.out or _target(a.what, "png" if a.what == "screen" else "jpg")
    try:
        print((screen if a.what == "screen" else camera)(out))
    except EyesError as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
