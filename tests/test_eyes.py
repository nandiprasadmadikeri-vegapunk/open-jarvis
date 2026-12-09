import os
import subprocess
import time

import pytest

import helpers.eyes as eyes


def test_a_hung_camera_fails_fast(tmp_path, monkeypatch):
    # A camera held by another app can block forever; capture must give up at its timeout with a clear reason.
    real_run = subprocess.run
    monkeypatch.setattr(eyes.subprocess, "run", lambda argv, **kw: real_run(["sleep", "5"], timeout=kw["timeout"]))
    t0 = time.monotonic()
    with pytest.raises(eyes.EyesError, match="did not deliver a frame"):
        eyes.camera(tmp_path / "x.jpg", timeout=0.3)
    assert time.monotonic() - t0 < 2


def test_camera_failure_reports_ffmpegs_reason(tmp_path):
    with pytest.raises(eyes.EyesError, match="camera capture failed"):
        eyes.camera(tmp_path / "x.jpg", device=str(tmp_path / "no-such-video"), timeout=5)


def test_old_captures_are_deleted_and_folder_is_private(tmp_path, monkeypatch):
    monkeypatch.setattr(eyes, "EYES", tmp_path / "eyes")
    old = eyes._target("screen", "png")
    old.write_bytes(b"x")
    os.utime(old, (time.time() - eyes.KEEP_S - 5,) * 2)
    fresh = eyes._target("camera", "jpg")
    assert not old.exists() and fresh.parent == tmp_path / "eyes"
    assert (tmp_path / "eyes").stat().st_mode & 0o777 == 0o700


def test_instructions_only_look_when_asked(jv):
    system = jv.instructions()["system"]
    assert "jarvis eyes screen" in system and "jarvis eyes camera" in system and "Look only when I ask" in system
