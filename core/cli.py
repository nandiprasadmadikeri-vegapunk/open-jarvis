"""`jarvis` command line. `attach` is what the Claude Code mod runs; the rest are for you."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys

import aiohttp

from core.jarvisd import CONFIG, LOGS, ROOT, SOCK, Jarvis, Registry, event, load_env, setup_logging


def _client(timeout: float | None = 5) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(SOCK)),
                                 timeout=aiohttp.ClientTimeout(total=timeout))


async def health() -> dict | None:
    try:
        async with _client(1) as c, c.get("http://jarvis/health") as r:
            return await r.json()
    except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
        return None


async def ensure_daemon(wait_s: float = 8) -> bool:
    if await health():
        return True
    LOGS.mkdir(parents=True, exist_ok=True)
    subprocess.Popen([sys.executable, "-m", "core.jarvisd"], cwd=ROOT, start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(int(wait_s * 10)):
        await asyncio.sleep(0.1)
        if await health():
            return True
    return False


async def call(method: str, path: str, body: dict | None = None, timeout: float | None = 5) -> dict:
    async with _client(timeout) as c, c.request(method, f"http://jarvis{path}", json=body) as r:
        return await r.json()


def _out(ev: dict) -> None:
    sys.stdout.write(json.dumps(ev) + "\n")
    sys.stdout.flush()


async def attach(session: str) -> None:
    """Stream jarvisd's events for this session to stdout as ndjson, for the mod. Reconnects; exits with
    its parent, so a crashed Claude Code never keeps jarvisd alive."""
    parent = os.getppid()

    async def orphan_watch():
        while os.getppid() == parent:
            await asyncio.sleep(2)
        os._exit(0)

    asyncio.ensure_future(orphan_watch())
    delay = 0.5
    while True:
        if await ensure_daemon():
            try:
                async with _client(None) as c, c.get("http://jarvis/events", params={"session": session}) as r:
                    delay = 0.5
                    async for line in r.content:
                        sys.stdout.write(line.decode())
                        sys.stdout.flush()
            except (aiohttp.ClientError, OSError):
                pass
        _out(event("state.change", {"state": "error", "reason": "jarvisd down", "down": True}, session=session))
        await asyncio.sleep(delay)
        delay = min(delay * 2, 10)


async def orb() -> int:
    """Open the HD orb window: a detached local server that opens a Chrome app window and stops with it."""
    if not await health():
        print("jarvisd is not running: start a Claude Code session first (the orb only watches).")
        return 1
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "orb.log", "ab") as log:
        subprocess.Popen([sys.executable, "-m", "orb.server", "--launch"], cwd=ROOT, start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    print("Orb window opening. Close the window to stop it.")
    print("Press Super+← in the terminal to snap it left.")
    return 0


def vault() -> int:
    """Open the read-only 3D notes map: a detached local server that opens a Chrome app window and stops with it."""
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "vault.log", "ab") as log:
        subprocess.Popen([sys.executable, "-m", "vault.server", "--launch"], cwd=ROOT, start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    print("Vault window opening (read-only). Close the window to stop it.")
    return 0


def app_cmd(a) -> int:
    """Generate Expo app starters without starting jarvisd."""
    from pathlib import Path
    from core.app_builder import ExpoAppBuilder, load_spec, template_spec, validate_spec

    config = json.loads(CONFIG.read_text())
    roots = config.get("features", {}).get("app_builder", {}).get("settings", {}).get(
        "project_roots", [str(ROOT.parent)],
    )
    if a.action == "template":
        if a.output:
            path = Path(a.output)
            if path.exists():
                raise ValueError("template output already exists")
            path.write_text(json.dumps(template_spec(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps({"ok": True, "path": str(path)}))
        else:
            print(json.dumps(template_spec(), indent=2, ensure_ascii=False))
        return 0
    if a.action == "validate":
        report = validate_spec(load_spec(Path(a.spec)))
        print(json.dumps({"ok": report["valid"], **report}))
        return 0 if report["valid"] else 1
    if a.action == "build":
        result = ExpoAppBuilder(roots).build(load_spec(Path(a.spec)), Path(a.output))
        print(json.dumps({"ok": True, **result}))
        return 0
    raise ValueError(f"unknown app action: {a.action}")


def website_cmd(a) -> int:
    """Generate and preview static restaurant sites without starting jarvisd."""
    from pathlib import Path
    from core.website_builder import RestaurantSiteBuilder, load_spec, template_spec, validate_spec, _inside

    config = json.loads(CONFIG.read_text())
    roots = config.get("features", {}).get("website_builder", {}).get("settings", {}).get(
        "project_roots", [str(ROOT.parent)],
    )
    builder = RestaurantSiteBuilder(roots)
    if a.action == "template":
        if a.output:
            path = builder.write_template(Path(a.output))
            print(json.dumps({"ok": True, "path": str(path)}))
        else:
            print(json.dumps(template_spec(), indent=2, ensure_ascii=False))
        return 0
    if a.action == "validate":
        report = validate_spec(load_spec(Path(a.spec)))
        print(json.dumps({"ok": report["valid"] and (report["publish_ready"] or not a.strict), **report}))
        return 0 if report["valid"] and (report["publish_ready"] or not a.strict) else 1
    if a.action == "build":
        spec_path = Path(a.spec).resolve()
        result = builder.build(load_spec(spec_path), Path(a.output), spec_dir=spec_path.parent)
        print(json.dumps({"ok": True, **result}))
        return 0
    if a.action == "preview":
        site = Path(a.site).resolve()
        if not _inside(site, [Path(root).resolve() for root in roots]):
            raise ValueError("website preview is outside the project allowlist")
        if not (site / "index.html").is_file() or not (site / "site-manifest.json").is_file():
            raise ValueError("preview root is not a generated Jarvis website")
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(LOGS / "website-preview.log", "ab") as log:
            subprocess.Popen(
                [sys.executable, "-m", "website.preview", "--root", str(site)], cwd=ROOT,
                start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            )
        print(f"Website preview opening for {site}. Close the browser window to stop it.")
        return 0
    raise ValueError(f"unknown website action: {a.action}")


def _print_doctor(report: dict) -> None:
    for c in report["checks"]:
        print(f"  {'ok  ' if c['ok'] else 'FAIL'}  {c['name']}: {c['detail']}")
    if report.get("timings"):
        print("  timings (ms): " + ", ".join(f"{k} {v}" for k, v in report["timings"].items()))
    print("doctor passed" if report["ok"] else "doctor FAILED")


async def doctor() -> int:
    if await health():
        report = await call("POST", "/doctor", {"full": True}, timeout=60)
    else:  # run in-process: starting the daemon would also run its own start-up doctor
        from core.doctor import run_doctor
        j = Jarvis()
        setup_logging([j.key(), j.backup_key(), j.third_key(), j.fourth_key()])
        await j.start()
        try:
            report = await run_doctor(j, full=True)
        finally:
            await j.close()
    _print_doctor(report)
    return 0 if report["ok"] else 1


# ---- voice audition --------------------------------------------------------------
SAMPLE = ("Good evening, sir. All systems are online and the diagnostics came back clean. "
          "I have queued the morning reports for your review. Shall we begin?")
WANT = ("calm", "deep", "warm", "confident", "sophisticated", "mature", "middle", "crisp", "authoritative",
        "narrat", "conversational", "soft")


def _score(v: dict) -> int:
    labels = {k: str(x).lower() for k, x in (v.get("labels") or {}).items()}
    text = " ".join([*labels.values(), str(v.get("description") or "").lower()])
    return (4 * ("brit" in labels.get("accent", "") or "english" in labels.get("accent", ""))
            + 3 * (labels.get("gender") == "male") + sum(w in text for w in WANT))


def _play(audio: bytes, rate: int = 24000, text: str = "") -> None:
    from core import self_echo
    self_echo.announce(text, len(audio) / (2 * rate))  # so a running jarvisd never hears this as a command
    subprocess.run(["ffplay", "-nodisp", "-autoexit", "-hide_banner", "-nostats", "-loglevel", "error",
                    "-f", "s16le", "-ch_layout", "mono", "-ar", str(rate), "-i", "pipe:0"], input=audio, check=False)


async def voices(count: int) -> int:
    """Play SAMPLE in the best-matching premade voices, then save the one picked by ear."""
    from core.eleven import ElevenLabs
    key = load_env().get("ELEVENLABS_API_KEY", "")
    if not key:
        print("No ELEVENLABS_API_KEY in jarvis/.env.local")
        return 1
    reg = Registry()
    reg.load()
    model = reg.settings("voice_out").get("model_id", "eleven_flash_v2_5")
    async with aiohttp.ClientSession() as http:
        el = ElevenLabs(key, http)
        options = []
        for v in sorted(await el.voices("premade"), key=_score, reverse=True)[:count]:
            labels = ", ".join(f"{k} {x}" for k, x in (v.get("labels") or {}).items())
            pcm = b"".join([c async for c in el.tts(SAMPLE, v["voice_id"], model, "pcm_24000")])
            options.append((f"{v['name']} ({labels})", v["voice_id"], pcm))
    play = range(len(options))
    while True:
        for i in play:
            print(f"[{i + 1}] {options[i][0]}", flush=True)
            _play(options[i][2], text=SAMPLE)
        try:
            pick = input("Pick a voice by number; r replays all, r2 replays one; q quits: ").strip().lower()
        except EOFError:
            print("No input to pick from: run `jarvis voices` in a terminal.")
            return 1
        n = pick.lstrip("r").strip()
        if pick == "q":
            return 0
        if not (n.isdigit() and 1 <= int(n) <= len(options)):
            play = range(len(options)) if pick == "r" else []
        elif pick.startswith("r"):
            play = [int(n) - 1]
        else:
            name, voice_id, _ = options[int(n) - 1]
            reg.update("voice_out", settings={"voice_id": voice_id})
            print(f"Voice set: {name}. jarvisd picks it up on its own.")
            return 0


async def _record(seconds: float):
    import numpy as np
    import features.wake_word as wake
    frames, got = wake.mic_frames(), []
    try:
        async for f in frames:
            got.append(f)
            if len(got) * wake.FRAME_S >= seconds:
                break
    finally:
        await frames.aclose()
    return np.concatenate(got).astype(np.int16)


async def _ready(prompt: str) -> None:
    """Enter when there is a keyboard; otherwise (Claude Code's `!` has no stdin) a short countdown."""
    if sys.stdin.isatty():
        input(f"{prompt} Press Enter when ready. ")
        return
    print(prompt, end=" ", flush=True)
    for n in (3, 2, 1):
        print(f"{n}…", end=" ", flush=True)
        await asyncio.sleep(1)
    print(flush=True)


async def train_voice(takes: int, talk_s: float) -> int:
    """Record the user's "Hey Jarvis" and some ordinary speech, and train the voice filter on them, locally."""
    import wave
    import numpy as np
    import features.wake_word as wake
    reg = Registry()
    reg.load()
    voice = wake.VOICE
    voice.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(voice, 0o700)

    def save(name, clip):
        with wave.open(str(voice / name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(clip.tobytes())
        os.chmod(voice / name, 0o600)

    pos, neg, paused = [], [], []
    try:
        paused = await _pause_listeners(reg)
        print(f"Recording stays on this machine, in {voice}. Delete that folder to forget it.\n")
        check = wake.Model(**wake.model_kwargs())
        for i in range(takes):
            for attempt in range(3):
                await _ready(f"Take {i + 1}/{takes}: after the chime, say \"Hey Jarvis\" once.")
                _play(wake._chime_pcm(), 16000)
                clip = await _record(2.5)
                score = wake.clip_peak(check, clip)
                if score >= wake.GATE or attempt == 2:
                    break
                print(f"  I didn't catch that one (score {score:.3f}). Once more, a little closer to the laptop.")
            print(f"  score {score:.3f}")
            save(f"hey_jarvis_{i + 1:02d}.wav", clip)
            pos.append(clip)
        await _ready(f"\nNow, after the chime, talk normally for {talk_s:.0f} s about anything, without saying Jarvis.")
        _play(wake._chime_pcm(), 16000)
        talk = await _record(talk_s)
        _play(wake._chime_pcm(), 16000)
        save("other_speech.wav", talk)
        neg = [talk[k:k + 32000] for k in range(0, len(talk) - 16000, 32000)]
        fixture = ROOT / "tests" / "fixtures" / "near_miss.pcm"
        if fixture.is_file():
            neg.append(np.frombuffer(fixture.read_bytes(), "<i2"))
    finally:
        _resume_listeners(reg, paused)

    try:
        return await _train(wake, reg, voice, pos, neg, takes)
    except RuntimeError as e:
        print(f"\nNo filter made: {e}. Your recordings are in {voice}; run it again whenever you like.")
        return 1


async def _train(wake, reg, voice, pos, neg, takes) -> int:
    print("\nTraining (a minute or so)...", flush=True)
    held = max(1, takes // 4)
    trial = voice / "trial.pkl"
    await asyncio.to_thread(wake.train_verifier, pos[:-held], neg[:-1] if len(neg) > 2 else neg, trial)
    base = wake.Model(**wake.model_kwargs())
    filt = wake.Model(**wake.model_kwargs(), custom_verifier_models={wake.WAKE: str(trial)},
                      custom_verifier_threshold=wake.GATE)
    threshold = float(reg.settings("wake_word").get("threshold", 0.5))
    print(f"Takes it never saw in training (threshold {threshold}):")
    for k, clip in enumerate(pos[-held:], takes - held + 1):
        b, f = wake.clip_peak(base, clip), wake.clip_peak(filt, clip)
        print(f"  take {k}: before {b:.3f} -> with your filter {f:.3f}{'  wakes' if f >= threshold else ''}")
    other = neg[-1]  # the near-miss fixture ("Hey Travis") when present, held out of the trial
    print(f"  near miss (\"Hey Travis\"): before {wake.clip_peak(base, other):.3f} -> with your filter "
          f"{wake.clip_peak(filt, other):.3f} (should stay below the threshold)")
    trial.unlink(missing_ok=True)
    used = await asyncio.to_thread(wake.train_verifier, pos, neg, wake.VERIFIER)
    os.chmod(wake.VERIFIER, 0o600)
    print(f"\nSaved your filter from {used} of {takes} takes. jarvisd picks it up on its next start "
          f"(`jarvis shutdown`). To remove it: rm {wake.VERIFIER}")
    return 0


LISTENERS = ("wake_word", "always_listen")  # every feature that reads the mic in the daemon


async def _pause_listeners(reg) -> list[str]:
    """Turn the daemon's mic readers off (it notices within a second); returns those to turn back on."""
    paused = [f for f in LISTENERS if f in reg.features and reg.enabled(f)]
    for f in paused:
        reg.update(f, enabled=False)
    if paused:
        await asyncio.sleep(1.5)
    return paused


def _resume_listeners(reg, paused: list[str]) -> None:
    for f in paused:
        reg.update(f, enabled=True)


def _read_wav(path):
    import wave
    import numpy as np
    with wave.open(str(path)) as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            return None
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


ENROL_PROMPTS = ("talk calmly about your day", "read something aloud", "talk a bit louder", "ask me a question",
                 "talk quicker", "give me an instruction", "talk calmly, as if tired", "ask me another question",
                 "read something aloud, louder", "describe the room", "talk quickly and naturally",
                 "ask me a question, then answer it")


async def enroll_voice(takes: int, seconds: float) -> int:
    """Record the user's ordinary speech and make the speaker profile always_listen checks every voice against."""
    import numpy as np
    import features.wake_word as wake
    from core import speaker
    try:
        emb = await asyncio.to_thread(speaker.Embedder)
    except RuntimeError as e:
        print(f"{e}. See README.md (Install) for the download.")
        return 1
    reg = Registry()
    reg.load()
    print(f"Your voice profile stays on this machine, in {speaker.PROFILE}. Delete it to forget it.\n"
          "Talk normally: read something aloud, or describe your day. Don't worry about the words.\n")
    print("Vary it from take to take: calm, louder, quicker, and some questions.\n")
    clips = []
    paused = await _pause_listeners(reg)
    try:
        for i in range(takes):
            await _ready(f"Take {i + 1}/{takes}: {ENROL_PROMPTS[i % len(ENROL_PROMPTS)]}, "
                         f"{seconds:.0f} s after the chime.")
            _play(wake._chime_pcm(), 16000)
            clips.append(await _record(seconds))
            _play(wake._chime_pcm(), 16000)
    finally:
        _resume_listeners(reg, paused)
    from core.audio import has_speech
    clips = [c for c in clips if has_speech(c.tobytes())]
    if not clips:
        print("I heard no speech in those takes: check the microphone with `jarvis doctor`, then run it again.")
        return 1
    prev = speaker.load_extra()  # append to the earlier enrolment rather than replace it
    prior = [e for e in prev.get("embs", [])]
    old = []
    if not prior:  # first multi-centroid enrolment: the earlier recordings on disk, and an older profile's mean
        extra = sorted(wake.VOICE.glob("hey_jarvis_*.wav")) + [wake.VOICE / "other_speech.wav"]
        old = [c for p in extra if p.is_file() and (c := _read_wav(p)) is not None]
        if "legacy_mean" in prev:
            prior = [prev["legacy_mean"]]
    print("\nMaking your profile...", flush=True)
    held = clips[-1]  # the last new take is held out for the self-check
    train = [w for c in clips[:-1] + old for w in speaker.windows(c)] if len(clips) > 1 else \
        [w for c in clips + old for w in speaker.windows(c)]
    embs = prior + await asyncio.to_thread(lambda: [emb.embed(w) for w in train])

    def stack(es):
        return np.vstack([speaker.l2(np.mean([speaker.l2(e) for e in es], axis=0))[None], speaker.kmeans(es)])
    trial = stack(embs)
    own = [speaker.score(e, trial) for e in embs]
    threshold = speaker.pick_threshold(own)
    held_scores = [speaker.score(emb.embed(w), trial) for w in speaker.windows(held)] if len(clips) > 1 else []
    fixture = ROOT / "tests" / "fixtures" / "near_miss.pcm"
    other = (speaker.score(emb.embed(np.frombuffer(fixture.read_bytes(), "<i2")), trial)
             if fixture.is_file() else None)
    every = embs + (await asyncio.to_thread(lambda: [emb.embed(w) for w in speaker.windows(held)])
                    if len(clips) > 1 else [])
    cents = speaker.kmeans(every)
    speaker.save_profile(every, threshold, centroids=cents, keep_embs=True,
                         own_p5=float(np.percentile(own, 5)), own_mean=float(np.mean(own)))
    print(f"  {len(every)} windows: {len(clips)} new takes, {len(prior)} from the earlier profile, "
          f"{len(old)} earlier recordings; {len(cents)} centroids plus the mean")
    print(f"  your windows: mean {np.mean(own):.3f}, lowest 5% {np.percentile(own, 5):.3f}, min {min(own):.3f}")
    print(f"  threshold: {threshold:.3f} (lowest 5% less 0.05, kept within 0.30-0.75; "
          "the `margin` setting overrides it)")
    if held_scores:
        ok = sum(x >= threshold for x in held_scores)
        print(f"  self-check, a take it never saw: {ok} of {len(held_scores)} windows pass "
              f"(min {min(held_scores):.3f}, mean {np.mean(held_scores):.3f})")
    if other is not None:
        print(f"  a different voice (the \"Hey Travis\" test clip): {other:.3f} (should be well below)")
    print(f"\nSaved {speaker.PROFILE}. jarvisd starts listening for your voice within a few seconds.\n"
          "Say \"go to sleep\" to pause it and \"Hey Jarvis\" to resume. To remove it: "
          f"rm {speaker.PROFILE}")
    return 0


def voice_report(scores: list[float], bar: float, own_p5: float | None) -> list[str]:
    """The lines voice-check prints for another person's window scores (pure, for the tests)."""
    import numpy as np
    s = np.asarray(scores, float)
    out = [f"  their windows: {len(s)}; min {s.min():.3f}, median {np.median(s):.3f}, max {s.max():.3f}",
           f"  above your bar ({bar:.3f}): {np.mean(s >= bar):.0%}"]
    if own_p5 is None:
        out.append("  no owner 5th percentile in the profile: re-enrol to get a suggested bar")
        return out
    from core import speaker
    sug = speaker.suggest_threshold(list(s), own_p5)
    out += [f"  suggested bar: {sug:.3f} (midway between their 95th percentile {np.percentile(s, 95):.3f} "
            f"and your 5th percentile {own_p5:.3f}); not applied",
            f"  to apply it: jarvis set-margin {sug:.3f}"]
    if np.percentile(s, 95) >= own_p5:
        out.append("  warning: their voice overlaps yours; any bar trades your rejections for their accepts")
    return out


async def voice_check(seconds: float) -> int:
    """Score another person's voice against the profile. Their audio stays in memory and is never written."""
    import numpy as np
    import features.wake_word as wake
    from core import speaker
    prof = speaker.load_profile()
    if prof is None:
        print("No voice profile yet: run `jarvis enroll-voice` first.")
        return 1
    try:
        emb = await asyncio.to_thread(speaker.Embedder)
    except RuntimeError as e:
        print(f"{e}. See README.md (Install) for the download.")
        return 1
    reg = Registry()
    reg.load()
    m = reg.settings("always_listen").get("margin")
    bar = float(m) if m is not None else prof[1]
    print("Someone else talks now (with their consent). Their audio is scored in memory and never saved.\n")
    paused = await _pause_listeners(reg)
    try:
        await _ready(f"After the chime, the other person talks for {seconds:.0f} s.")
        _play(wake._chime_pcm(), 16000)
        clip = await _record(seconds)
        _play(wake._chime_pcm(), 16000)
    finally:
        _resume_listeners(reg, paused)
    wins = speaker.windows(clip)
    del clip
    scores = await asyncio.to_thread(lambda: [speaker.score(emb.embed(w), prof[0]) for w in wins])
    del wins
    if not scores:
        print("Too little audio to score: try again with more seconds.")
        return 1
    p5 = speaker.load_extra().get("own_p5")
    print("\n".join(voice_report(scores, bar, float(p5) if p5 is not None else None)))
    return 0


def set_margin(value: float) -> int:
    """Set always_listen's `margin` (the effective speaker bar; hot-reloaded by jarvisd)."""
    reg = Registry()
    reg.load()
    reg.update("always_listen", settings={"margin": round(float(value), 3)})
    print(f"always_listen margin = {value:.3f}")
    return 0


async def wake_test(seconds: float) -> int:
    """Score your own "Hey Jarvis" on the live mic. The daemon's listener is paused meanwhile."""
    import features.wake_word as wake
    reg = Registry()
    reg.load()
    threshold = float(reg.settings("wake_word").get("threshold", 0.5))
    detector = wake.Detector(wake.VERIFIER)
    print(f"voice filter: {'on' if detector.filtered else 'off (run `jarvis train-voice`)'}")
    paused = []
    try:
        paused = await _pause_listeners(reg)  # jarvisd notices within a second
        _play(wake._chime_pcm(), 16000)
        print(f'After the chime: say "Hey Jarvis" three times, a few seconds apart ({seconds:.0f} s).', flush=True)
        frames = wake.mic_frames()
        try:
            hits = await wake.calibrate(frames, detector, seconds)
        finally:
            await frames.aclose()
        _play(wake._chime_pcm(), 16000)
    finally:
        _resume_listeners(reg, paused)
    for h in hits:
        print(f"  at {h['at']:5.1f} s: score {h['score']:.3f} (mic level {h['level']:.3f})"
              f"{'  <- would wake' if h['score'] >= threshold else ''}")
    print(f"{sum(h['score'] >= threshold for h in hits)} of {len(hits)} would wake at threshold {threshold}" if hits
          else "The detector scored nothing: check the microphone with `jarvis doctor`.")
    return 0


async def vault_search_cmd(query: str) -> dict:
    """Ask jarvisd's loopback /vault/search. Returns JSON with line1 for speech."""
    from core.jarvisd import VAULT_SEARCH_FILE
    if not await ensure_daemon():
        return {"ok": False, "line1": "Jarvis is not running, so I cannot search your notes."}
    try:
        info = json.loads(VAULT_SEARCH_FILE.read_text())
        port, token = int(info["port"]), str(info["token"])
    except (OSError, ValueError, KeyError, TypeError):
        return {"ok": False, "line1": "The vault search is not available right now."}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as c:
            async with c.get(f"http://127.0.0.1:{port}/vault/search", params={"q": query},
                             headers={"Authorization": f"Bearer {token}"}) as r:
                return await r.json()
    except (aiohttp.ClientError, OSError, asyncio.TimeoutError, ValueError):
        return {"ok": False, "line1": "The vault search is not available right now."}


async def memory_cmd(a) -> dict:
    """remind / remember / recall / forget: one jarvisd call each; the reply JSON carries line1."""
    from urllib.parse import quote
    from core import memory as M
    if a.cmd == "remind":
        if a.action == "add":
            return await call("POST", "/reminders", {"when": a.when, "text": a.text})
        if a.action == "list":
            return await call("GET", "/reminders")
        return await call("DELETE", "/reminders", {"query": a.query})
    if a.cmd == "remember":
        body = {"confirm": a.confirm} if a.confirm else {
            "text": a.text, "kind": a.kind, **({"supersedes": a.supersedes} if a.supersedes else {}),
        }
        return await call("POST", "/memory", body)
    if a.cmd == "recall":
        return await call("GET", f"/memory?q={quote(a.query)}")
    if a.cmd == "memory":
        if a.action == "list":
            return await call("GET", "/memory")
        if a.action == "stats":
            return await call("GET", "/memory/stats")
        return await call("POST", "/memory/rebuild")
    if a.cmd == "projects":
        return await call("GET", "/projects")
    if a.cmd == "priorities":
        return await call("GET", "/priorities")
    if a.confirm:
        return await call("DELETE", "/memory", {"id": a.confirm})
    # no --confirm: find the entry and echo it; nothing is deleted
    res = await call("GET", f"/memory?mode=literal&q={quote(a.query)}")
    matches = res.get("matches", [])
    if not a.query.strip() or not matches:
        return {"ok": False, "line1": M.line_nothing(), "matches": []}
    exact = next((r for r in matches if r["id"] == a.query.strip()), None)
    if exact is None and len(matches) > 1:
        return {"ok": False, "line1": "Which note should I forget?", "matches": matches}
    hit = exact or matches[0]
    return {"ok": True, "line1": M.line_echo(hit["text"]), "match": hit,
            "next": f"jarvis forget --confirm {hit['id']}"}


async def ops_cmd(a) -> dict:
    """Structured local operations controls. Mutations are explicit CLI actions; providers remain unconfigured."""
    from urllib.parse import quote
    action = a.action
    if action == "stats":
        return await call("GET", "/ops/stats")
    if action == "projects":
        return await call("GET", "/ops/projects")
    if action == "project-scan":
        return await call("POST", "/ops/projects", {"root": a.root})
    if action == "goals":
        return await call("GET", "/ops/goals" + ("?all=1" if a.all else ""))
    if action == "goal-add":
        return await call("POST", "/ops/goals", {
            "title": a.title, "priority": a.priority, "project_id": a.project_id,
        })
    if action == "tasks":
        return await call("GET", "/ops/tasks" + ("?all=1" if a.all else ""))
    if action == "task-add":
        return await call("POST", "/ops/tasks", {
            "title": a.title, "priority": a.priority, "goal_id": a.goal_id,
            "project_id": a.project_id, "suggested": a.suggested,
        })
    if action == "task-set":
        return await call("POST", "/ops/tasks", {"id": a.id, "status": a.status, "evidence": a.evidence})
    if action == "depend":
        return await call("POST", "/ops/dependencies", {"task_id": a.task_id, "depends_on": a.depends_on})
    if action == "next":
        return await call("GET", "/ops/next" + (f"?project_id={quote(a.project_id)}" if a.project_id else ""))
    if action == "relations":
        return await call("GET", f"/ops/relations?q={quote(a.query)}")
    if action == "relation-add":
        return await call("POST", "/ops/relations", {
            "subject": a.subject, "predicate": a.predicate, "object": a.object,
            "confidence": a.confidence, "confirmed": a.confirmed,
        })
    if action == "feedback":
        return await call("GET", "/ops/feedback")
    if action == "feedback-add":
        return await call("POST", "/ops/feedback", {
            "kind": a.kind, "text": a.text, "durable": a.durable, "confirmed": a.confirmed,
        })
    if action == "plan-create":
        return await call("POST", "/ops/plans", {"objective": a.objective, "risk": a.risk})
    if action == "plan-step":
        return await call("POST", "/ops/plans", {
            "plan_id": a.plan_id, "title": a.title, "risk": a.risk,
            "requires_approval": a.requires_approval, "precondition": a.precondition,
            "expected": a.expected, "rollback": a.rollback, "action": a.executor,
            "inputs": json.loads(a.inputs),
        })
    if action == "plan-show":
        return await call("GET", f"/ops/plans?id={quote(a.id)}")
    if action == "plan-approve":
        return await call("POST", "/ops/plans", {
            "operation": "approve", "plan_id": a.id, "confirmed": a.confirm,
        })
    if action == "plan-preview":
        return await call("POST", "/ops/plans", {"operation": "preview", "plan_id": a.id})
    if action == "plan-execute":
        return await call("POST", "/ops/plans", {
            "operation": "execute", "plan_id": a.id, "approved_steps": a.approve_step,
            "rollback_on_failure": not a.no_rollback,
        })
    if action == "situation":
        return await call("GET", f"/ops/situation?session={quote(a.session)}")
    if action == "situation-set":
        fields = {name: getattr(a, name) for name in
                  ("workspace", "application", "active_file", "selection", "error")
                  if getattr(a, name) is not None}
        return await call("POST", "/ops/situation", {"session": a.session, "source": "cli", **fields})
    if action == "situation-clear":
        return await call("DELETE", f"/ops/situation?session={quote(a.session)}")
    if action == "monitors":
        return await call("GET", "/ops/monitors")
    if action == "monitor-add":
        return await call("POST", "/ops/monitors", {
            "name": a.name, "kind": a.kind, "target": a.target, "interval_s": a.interval,
        })
    if action == "monitor-run":
        return await call("POST", "/ops/monitors", {"action": "run"})
    if action == "permissions":
        return await call("GET", "/ops/permissions")
    if action == "permission-set":
        return await call("PUT", "/ops/permissions", {"capability": a.capability, "mode": a.mode})
    if action == "brief":
        return await call("GET", "/ops/briefing")
    if action == "offline":
        return await call("POST", "/ops/offline", {"text": a.text})
    if action == "meeting-analyze":
        return await call("POST", "/ops/meeting", {"transcript": a.transcript})
    raise ValueError(f"unknown operations action: {action}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("attach").add_argument("--session", required=True)
    sub.add_parser("talk").add_argument("action", nargs="?", default="toggle", choices=["toggle", "start", "stop"])
    sub.add_parser("stop")
    sub.add_parser("say").add_argument("text")
    sub.add_parser("status")
    sub.add_parser("doctor")
    v = sub.add_parser("voices")
    v.add_argument("--count", type=int, default=3)
    sub.add_parser("eyes", add_help=False).add_argument("rest", nargs=argparse.REMAINDER)
    sub.add_parser("wake-test").add_argument("--seconds", type=float, default=15.0)
    sub.add_parser("wake", add_help=False).add_argument("rest", nargs=argparse.REMAINDER)  # features/custom_wake.py
    tv = sub.add_parser("train-voice")
    tv.add_argument("--takes", type=int, default=10)
    tv.add_argument("--talk-seconds", type=float, default=20.0)
    ev = sub.add_parser("enroll-voice")
    ev.add_argument("--minutes", type=float, default=2.0)
    ev.add_argument("--seconds", type=float, default=10.0)
    sub.add_parser("voice-check").add_argument("--seconds", type=float, default=10.0)
    sub.add_parser("set-margin").add_argument("value", type=float)
    sub.add_parser("instructions")
    sub.add_parser("shutdown")
    sub.add_parser("orb")
    sub.add_parser("vault-search").add_argument("query")
    sub.add_parser("vault")
    sub.add_parser("routines", add_help=False).add_argument("rest", nargs=argparse.REMAINDER)  # core/routines.py
    for name in ("improve", "feedback"):  # self-improvement loop (core/improve.py); parsed there
        sub.add_parser(name, add_help=False).add_argument("rest", nargs=argparse.REMAINDER)
    website =sub.add_parser("website").add_subparsers(dest="action", required=True)
    website_template = website.add_parser("template")
    website_template.add_argument("--output")
    website_validate = website.add_parser("validate")
    website_validate.add_argument("spec")
    website_validate.add_argument("--strict", action="store_true", help="require verified publish-ready research")
    website_build = website.add_parser("build")
    website_build.add_argument("spec")
    website_build.add_argument("output")
    website_preview = website.add_parser("preview")
    website_preview.add_argument("site")
    app = sub.add_parser("app").add_subparsers(dest="action", required=True)
    app_template = app.add_parser("template")
    app_template.add_argument("--output")
    app_validate = app.add_parser("validate")
    app_validate.add_argument("spec")
    app_build = app.add_parser("build")
    app_build.add_argument("spec")
    app_build.add_argument("output")
    pb = sub.add_parser("played", help="before a script plays audio: tell jarvisd so it never obeys it")
    pb.add_argument("--seconds", type=float, required=True)
    pb.add_argument("--text", default="")
    rm = sub.add_parser("remind").add_subparsers(dest="action", required=True)
    ra = rm.add_parser("add")
    ra.add_argument("when")
    ra.add_argument("text", nargs="?", default="")
    rm.add_parser("list")
    rm.add_parser("cancel").add_argument("query")
    remember = sub.add_parser("remember")
    remember.add_argument("text", nargs="?", default="")
    remember.add_argument("--kind", choices=("note", "preference", "communication_preference", "interest", "project",
                                                   "priority", "decision", "constraint", "fact", "task"), default="note")
    remember.add_argument("--confirm", metavar="ID")
    remember.add_argument("--supersedes", metavar="ID")
    sub.add_parser("recall").add_argument("query")
    fg = sub.add_parser("forget")
    fg.add_argument("query", nargs="?", default="")
    fg.add_argument("--confirm", metavar="ID")
    memory = sub.add_parser("memory").add_subparsers(dest="action", required=True)
    memory.add_parser("list")
    memory.add_parser("stats")
    memory.add_parser("rebuild")
    sub.add_parser("projects")
    sub.add_parser("priorities")
    usage = sub.add_parser("usage", help="per-query tokens, cost and local energy (core/usage.py)")
    usage.add_argument("period", nargs="?", default="today", choices=["today", "week", "last", "anomalies"])
    usage.add_argument("--json", action="store_true")
    usage.add_argument("--days", type=float, default=7, help="anomalies: look back N days")
    usage.add_argument("--limit", type=int, default=10)
    router = sub.add_parser("router", help="model router learning (core/router_learn.py)")
    router.add_argument("action", choices=["report", "retrain"])
    router.add_argument("--json", action="store_true")
    ops = sub.add_parser("ops").add_subparsers(dest="action", required=True)
    ops.add_parser("stats")
    ops.add_parser("projects")
    project_scan = ops.add_parser("project-scan")
    project_scan.add_argument("root")
    goals = ops.add_parser("goals")
    goals.add_argument("--all", action="store_true")
    goal_add = ops.add_parser("goal-add")
    goal_add.add_argument("title")
    goal_add.add_argument("--priority", type=int, default=50)
    goal_add.add_argument("--project-id")
    tasks = ops.add_parser("tasks")
    tasks.add_argument("--all", action="store_true")
    task_add = ops.add_parser("task-add")
    task_add.add_argument("title")
    task_add.add_argument("--priority", type=int, default=50)
    task_add.add_argument("--goal-id")
    task_add.add_argument("--project-id")
    task_add.add_argument("--suggested", action="store_true")
    task_set = ops.add_parser("task-set")
    task_set.add_argument("id")
    task_set.add_argument("status", choices=("suggested", "ready", "blocked", "active", "done", "cancelled"))
    task_set.add_argument("--evidence", default="")
    depend = ops.add_parser("depend")
    depend.add_argument("task_id")
    depend.add_argument("depends_on")
    next_task = ops.add_parser("next")
    next_task.add_argument("--project-id")
    relations = ops.add_parser("relations")
    relations.add_argument("query", nargs="?", default="")
    relation_add = ops.add_parser("relation-add")
    relation_add.add_argument("subject")
    relation_add.add_argument("predicate")
    relation_add.add_argument("object")
    relation_add.add_argument("--confidence", type=float, default=1.0)
    relation_add.add_argument("--confirmed", action="store_true")
    ops.add_parser("feedback")
    feedback_add = ops.add_parser("feedback-add")
    feedback_add.add_argument("kind", choices=("correction", "style", "negative", "positive", "exclusion"))
    feedback_add.add_argument("text")
    feedback_add.add_argument("--durable", action="store_true")
    feedback_add.add_argument("--confirmed", action="store_true")
    plan_create = ops.add_parser("plan-create")
    plan_create.add_argument("objective")
    plan_create.add_argument("--risk", choices=("low", "medium", "high", "irreversible"), default="low")
    plan_step = ops.add_parser("plan-step")
    plan_step.add_argument("plan_id")
    plan_step.add_argument("title")
    plan_step.add_argument("--risk", choices=("low", "medium", "high", "irreversible"), default="low")
    plan_step.add_argument("--requires-approval", action="store_true")
    plan_step.add_argument("--precondition", default="")
    plan_step.add_argument("--expected", default="")
    plan_step.add_argument("--rollback", default="")
    plan_step.add_argument("--executor", default="manual", help="registered local action name")
    plan_step.add_argument("--inputs", default="{}", help="JSON object passed to the registered action")
    plan_show = ops.add_parser("plan-show")
    plan_show.add_argument("id")
    plan_approve = ops.add_parser("plan-approve")
    plan_approve.add_argument("id")
    plan_approve.add_argument("--confirm", action="store_true", required=True)
    plan_preview = ops.add_parser("plan-preview")
    plan_preview.add_argument("id")
    plan_execute = ops.add_parser("plan-execute")
    plan_execute.add_argument("id")
    plan_execute.add_argument("--approve-step", action="append", default=[])
    plan_execute.add_argument("--no-rollback", action="store_true")
    situation = ops.add_parser("situation")
    situation.add_argument("session")
    situation_set = ops.add_parser("situation-set")
    situation_set.add_argument("session")
    situation_set.add_argument("--workspace")
    situation_set.add_argument("--application")
    situation_set.add_argument("--active-file")
    situation_set.add_argument("--selection")
    situation_set.add_argument("--error")
    situation_clear = ops.add_parser("situation-clear")
    situation_clear.add_argument("session")
    ops.add_parser("monitors")
    monitor_add = ops.add_parser("monitor-add")
    monitor_add.add_argument("name")
    monitor_add.add_argument("kind", choices=("file", "git", "service", "task", "calendar"))
    monitor_add.add_argument("target")
    monitor_add.add_argument("--interval", type=int, default=60)
    ops.add_parser("monitor-run")
    ops.add_parser("permissions")
    permission_set = ops.add_parser("permission-set")
    permission_set.add_argument("capability")
    permission_set.add_argument("mode", choices=("deny", "read", "draft", "confirm", "allow"))
    ops.add_parser("brief")
    offline = ops.add_parser("offline")
    offline.add_argument("text")
    meeting = ops.add_parser("meeting-analyze")
    meeting.add_argument("transcript")
    # improve/feedback are parsed by core/improve.py. A leading option such as `--help` or `--min-evidence`
    # is not captured by REMAINDER, so forward any leftovers to the inner parser instead of rejecting them.
    a, extra = ap.parse_known_args(argv)
    if extra:
        if a.cmd not in ("improve", "feedback", "routines", "wake"):
            ap.error(f"unrecognized arguments: {' '.join(extra)}")
        a.rest = extra + a.rest

    async def run() -> int:
        if a.cmd == "attach":
            await attach(a.session)
        elif a.cmd == "orb":
            return await orb()
        elif a.cmd == "vault":
            return vault()
        elif a.cmd == "vault-search":
            res = await vault_search_cmd(a.query)
            print(json.dumps(res))
            return 0 if res.get("ok") else 1
        elif a.cmd == "website":
            return website_cmd(a)
        elif a.cmd == "app":
            return app_cmd(a)
        elif a.cmd == "doctor":
            return await doctor()
        elif a.cmd == "voices":
            return await voices(a.count)
        elif a.cmd == "eyes":
            from helpers.eyes import main as eyes
            return eyes(a.rest)
        elif a.cmd == "train-voice":
            return await train_voice(a.takes, a.talk_seconds)
        elif a.cmd == "enroll-voice":
            return await enroll_voice(max(2, round(a.minutes * 60 / a.seconds)), a.seconds)
        elif a.cmd == "voice-check":
            return await voice_check(a.seconds)
        elif a.cmd == "set-margin":
            return set_margin(a.value)
        elif a.cmd == "wake":
            from features.custom_wake import cli as wake_cli
            return await asyncio.to_thread(wake_cli, a.rest)
        elif a.cmd == "wake-test":
            return await wake_test(a.seconds)
        elif a.cmd == "instructions":
            Jarvis(env={}).write_instructions()
        elif a.cmd == "played":
            from core import self_echo
            return 0 if self_echo.announce(a.text, a.seconds) else 1
        elif a.cmd == "router":
            from core.router_learn import cli as router_cli
            return router_cli(a.action, as_json=a.json)
        elif a.cmd == "usage":
            if a.period == "anomalies":
                from core.anomaly import cli as anomaly_cli
                return anomaly_cli(a.days, a.json)
            from core.usage import cli as usage_cli
            return usage_cli(a.period, a.json, a.limit)
        elif a.cmd == "routines":
            from core.routines import cli as routines_cli
            return routines_cli(a.rest)
        elif a.cmd in ("improve", "feedback"):
            from core.improve import cli as improve_cli
            return improve_cli(a.cmd, a.rest)
        elif a.cmd == "status":
            h = await health()
            print(json.dumps(h, indent=2) if h else "jarvisd is not running")
        elif a.cmd == "shutdown":
            print("stopping jarvisd" if await health() and await call("POST", "/shutdown") else "not running")
        elif not await ensure_daemon():
            print("jarvisd did not start; see ~/.jarvis/logs/jarvisd.log")
            return 1
        elif a.cmd == "talk":
            await call("POST", "/talk", {"action": a.action})
        elif a.cmd == "stop":
            await call("POST", "/stop")
        elif a.cmd == "say":
            await call("POST", "/speak", {"text": a.text})
        elif a.cmd == "ops":
            res = await ops_cmd(a)
            print(json.dumps(res))
            return 0 if res.get("ok") else 1
        elif a.cmd in ("remind", "remember", "recall", "forget", "memory", "projects", "priorities"):
            res = await memory_cmd(a)
            print(json.dumps(res))
            return 0 if res.get("ok") else 1
        return 0

    try:
        return asyncio.run(run())
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
