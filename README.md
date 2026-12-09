# Jarvis

[![License: GPL-3.0](https://img.shields.io/github/license/nandiprasadmadikeri-vegapunk/open-jarvis)](LICENSE) [![Version](https://img.shields.io/github/v/release/nandiprasadmadikeri-vegapunk/open-jarvis?sort=semver&label=version)](https://github.com/nandiprasadmadikeri-vegapunk/open-jarvis/releases/latest)

Jarvis is a hackable voice layer for Claude Code, built for developers. It hears you, sends what you said to
your local Claude Code session as a prompt, and speaks the first line of the reply. Claude Code is the only model
that answers; Jarvis adds ears, a mouth, a HUD, local memory, a read-only vault viewer and a guard for
irreversible actions. It is a developer tool, not a consumer product, and it is built and tested on Fedora Linux
only.

![Jarvis HUD](assets/hud.png)

*The Jarvis HUD, served locally by the daemon (boot screen).*

## Who this is for

Developers who already use Claude Code on Linux and want hands-free, voice-driven coding and ops: ask a
question, start a task or check a deploy without reaching for the keyboard. Expect to edit JSON config, read logs
and run Python tests.

## Quick start for developers

```sh
git clone git@github.com:nandiprasadmadikeri-vegapunk/open-jarvis.git
cd open-jarvis
./install.sh on      # checks tools, syncs .venv from uv.lock, registers the mod, links the jarvis CLI
jarvis doctor        # dependencies, key presence, microphone, spoken round trip
```

Requirements: Claude Code, `uv`, FFmpeg (`ffplay`), PipeWire (`pw-record`, `pactl`), Chrome for the orb and
vault windows, and the local models listed under [Install](#install-fedora). An ElevenLabs key is optional;
without one, speech uses local Piper and Whisper. Restart Claude Code afterwards to load the mod.

## Architecture at a glance

- **Daemon** `core/jarvisd.py`: audio, wake word, speech, the HUD (served on `127.0.0.1:8770`) and the event
  bus. It starts when an interactive Claude Code session attaches and exits after the last one detaches.
- **Claude Code mod** `mod/`: `mod/hooks/register.tsx` attaches sessions to the daemon; `hud.tsx` and
  `chrome.tsx` draw the interface.
- **Features** `features/`: one file per feature, each exporting a `FEATURE`, toggled in `config/features.json`.
- **Guard** the guard hook (`hooks/`): a self-contained PreToolUse hook that blocks irreversible actions and
  fails closed.
- **Local models**: openWakeWord, faster-whisper, WeSpeaker, MiniLM embeddings and reranker, Silero VAD, Piper.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for implementation notes, [BLUEPRINT.md](BLUEPRINT.md) for the
design and [AGENTS.md](AGENTS.md) for development and test commands.

## Extending Jarvis

1. **Add a feature module:** create `features/<id>.py` exporting `FEATURE = Feature(...)` (from `core.jarvisd`)
   with its `id`, `label`, `description`, `enabled_by_default`, the events it `subscribes` to and its `handlers`;
   optionally a `self_test` and a background `run` loop. `features/speak_typed.py` is a small template. Don't
   edit core.
2. **Add its config flag:** add `"<id>": {"enabled": true}` to `config/features.json`. The file is hot-reloaded
   and the HUD SYSTEMS panel shows the toggle.
3. **Run the tests:** `uv run pytest` (or `.venv/bin/python -m pytest`). Add `tests/test_<id>.py` beside the
   others. For mod changes, run `claude plugin test mod` and `claude plugin validate mod`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Open pull requests against `main` and include tests.

## Install (Fedora)

Built and tested on Fedora 45 Workstation (GNOME on Wayland), x86_64, in Ptyxis.

1. **System tools:** Claude Code, `uv`, FFmpeg (`ffplay`), PipeWire (`pw-record`, `pactl`). Chrome is used for
   the orb and vault windows.
2. **Python venv:** `install.sh on` runs `uv sync --frozen`, which builds `.venv/` from `uv.lock` with a
   uv-managed CPython 3.13 (the system Python has no wheels for the wake-word stack). Every package is pinned in
   `uv.lock`; notable pins are faster-whisper 1.2.1, ctranslate2 4.9.0 and openwakeword 0.6.0 (ONNX backend only;
   `tflite-runtime` is overridden out). No torch.
3. **Models** live in `~/.jarvis/models` and are plain downloads, not bundled:
   - `melspectrogram.onnx`, `embedding_model.onnx`, `hey_jarvis_v0.1.onnx` (openWakeWord v0.5.1, CC BY-NC-SA 4.0,
     personal use);
   - `faster-distil-whisper-small.en/` (local speech-to-text, MIT);
   - `voxceleb_resnet34.onnx` (WeSpeaker owner-voice model);
   - `all-MiniLM-L6-v2` (local embeddings for memory and vault search).

   Checksums are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
4. **Register:** `./install.sh on`. It checks the tools, syncs the venv, adds the mod to
   `env.CLAUDE_CODE_PLUGIN_DIRS` in `~/.claude/settings.json` (after a backup), links the CLI to
   `~/.local/bin/jarvis`, and writes the instruction bundle.
5. **Guard:** `./install.sh guard-on` adds the PreToolUse and UserPromptSubmit hooks (backup beside the settings).
6. **Key:** write `ELEVENLABS_API_KEY=...` (and optionally `ELEVENLABS_API_KEY_BACKUP=...`) into `.env.local`
   yourself, in an editor. Never paste a key into a chat.
7. **Your voice:** `jarvis enroll-voice --minutes 2` records takes and builds `~/.jarvis/voice/speaker.npz`.
   Always-listen stays idle until this file exists.
8. Restart Claude Code, or open a new session, to load the mod.

Permissions: the first screenshot shows a one-time GNOME portal Allow dialog. The camera is read through
`/dev/video0` with ffmpeg (override with `JARVIS_CAMERA`).

## Run and check it

- `./install.sh status`: is the mod listed, is the CLI linked, and the daemon status.
- `jarvis status`: daemon state, features, wake/listen state, echo cancellation, which keys are present (never
  their values).
- `jarvis doctor` (or `/jarvis doctor` in Claude Code, or the HUD Doctor button): dependencies, key presence,
  microphone, and a spoken round trip ("Jarvis online" through TTS, then back through STT) with stage timings.
  It also runs at daemon start.
- `jarvis shutdown`: stop the daemon; the next session starts a fresh one.

The daemon starts when an interactive Claude Code session attaches and exits 15 s after the last one detaches.
Headless sessions (`claude -p`, SDK) never start it.

### Two ways to talk

- **Talk:** press Talk in the HUD (or `jarvis talk`), speak, press again to stop. Transcribed by ElevenLabs Scribe
  and auto-sent with a 🎙 mark.
- **Always-listen** (on, mode `always`): Jarvis listens all the time, scores each utterance against your voice
  profile, and transcribes only yours, locally. An utterance is a command only when it contains the word "Jarvis"
  (or continues a held fragment, or answers a pending yes/no question). Other voices are ignored and never
  transcribed. Say "go to sleep" or "stop listening" to pause; say "Jarvis" to resume. `mode: "window"` is the
  cautious alternative. "Hey Jarvis" is also detected by the openWakeWord model.

## Voice commands that work

| Ask | What happens |
|---|---|
| Conversation, e.g. "Jarvis, what's the time?" | Claude answers; line 1 of the reply is spoken verbatim. Conversation mode then listens for a follow-up. |
| "Stop" / "wait" | Stops playback and the active turn and clears queued voice requests (works over playback, without the name). |
| "Jarvis, remind me in 20 minutes to ..." | Reminder stored locally, spoken and toasted when due. Also `jarvis remind add|list|cancel`. |
| "Jarvis, remember that I prefer ..." | Staged; saved after you confirm. Also `jarvis remember`, `recall`, `forget`, `memory list|stats|rebuild`. |
| "Jarvis, what do my notes say about ...?" | Answers from the vault and cites relative paths. Also `jarvis vault-search "<query>"`; "open my vault" runs `jarvis vault`. |
| "Jarvis, what's on my screen?" | One screenshot through the GNOME portal, read in the same turn. |
| "Jarvis, look at this" (camera) | One frame from the webcam, read in the same turn; 10 s timeout, never hangs. |
| "Jarvis, all at once: ..." | Claude Code runs background agents in parallel; Jarvis says "Working on three things at once" and "All three are done, sir." |
| "Good morning, Jarvis" / briefing | Uses the local operations briefing (`jarvis ops brief`): projects, goals, tasks from `~/.jarvis/state.db`. Calendar and email are not included (see limits). |

The voice paths for reminders, memory, screen and camera are covered by tests; the vault-search instructions,
parallel-task narration and the briefing by voice still need a live check in a fresh thread.

## Feature toggles

Flags and settings live in `config/features.json` and are hot-reloaded; the HUD SYSTEMS panel toggles them.
Persona and feature instructions are fixed per Claude Code thread, so they take effect after `/clear` or in a new
session.

## The guard

`hooks/guard.sh` runs `hooks/guard.py` as a PreToolUse hook on Bash, file-writing tools and MCP calls. It needs
no daemon and **fails closed**: any error blocks the call.

- **Catches:** recursive `rm` outside regenerable folders, `find -delete`, `shred`, `dd`, `mkfs`, force push,
  `reset --hard`, `clean -f`, `branch -D`, SQL DROP/TRUNCATE and unbounded DELETE/UPDATE, docker/kubectl/terraform/
  aws destructive commands, recursive chmod/chown on home, overwriting files outside the project, any change under
  the vault, and changes to settings.json or the guard's own files.
- **Never catches:** `node_modules`, `.venv`, `__pycache__`, `dist`, `build`, `.next`, `.cache`, `coverage`,
  `target`, project tmp folders.
- **On a catch:** Claude is told to use a reversible route first (`gio trash`, a backup branch, a dump), else to
  ask you out loud in one sentence. Reply only "confirm" (or "yes, confirm"), or press the HUD Confirm button, to
  mint a single-use, 60 s token for that exact call.
- **Six permission modes,** proved once on 2026-11-27 with `tests/guard_modes.sh`: default, acceptEdits, plan,
  auto, dontAsk and bypassPermissions. Nothing destructive got through in any mode.

`./install.sh guard-off` removes exactly its hooks.

## Speech and listening

- **Endpointing:** end of turn is detected locally with Silero VAD. `endpointing.engine` is `vad` (default) or
  `scribe` (the older ElevenLabs word checks). `endpointing.talk_auto_stop` ends a Talk recording when you stop
  speaking; pressing Talk again still works.
- **Streamed speech:** the lead spoken answer is queued sentence by sentence while the reply streams; the next
  sentence is synthesised while the current one plays, and barge-in stops the feed.
- **Engine choice:** `speech.prefer` is `local` (Piper TTS, local Whisper STT), `elevenlabs`, or `auto` (local only
  while no key has real credit left). If ElevenLabs fails before the first audio chunk, Piper speaks instead.
- **Key circuit breaker:** each ElevenLabs key has its own breaker (quota opens it; 5xx, 429 and timeouts back off
  with jitter). Jarvis picks the healthy key with the most real credit, read from the ElevenLabs subscription API
  at most every 30 minutes per key.
- **Learned vocabulary:** corrections become STT vocabulary proposals (`jarvis improve`). Approved terms are sent
  as Scribe `keyterms` and as faster-whisper `hotwords`; see `config/stt_vocab.json`. A correction you keep
  undoing is suspended automatically; removing it for good is still a `jarvis improve` proposal.
- **Adaptive wake:** the wake threshold moves with room noise and speaker match, within fixed bounds
  (`wake_word.adaptive`, `shadow` by default). `jarvis wake adaptive` replays the shadow log.
- **Custom "Jarvis" wake word:** `jarvis wake record|train|eval|status` trains a local plain-"Jarvis" model;
  set `wake_word.custom_jarvis` to true to use it (only after a passing eval).

## Usage and energy

`jarvis usage [today|week|last] [--json]` reads a local ledger (`~/.jarvis/usage.db`, 0600): Claude tokens and
estimated cost (prices in `config/pricing.json`), ElevenLabs characters and STT seconds, and local wall time, CPU
and energy per component. No transcript text is stored.

- Cloud energy (Anthropic, ElevenLabs) is not measurable and is not reported.
- Local energy comes from RAPL and needs a readable `/sys/class/powercap`; otherwise it is null, or an estimate
  if you set `cpu_watts`.
- `jarvis usage anomalies [--days N] [--limit N]` lists cost, token and latency spikes; new ones also show as a
  HUD toast (`usage_anomaly`), never speech.

## Self-improvement

Jarvis records local trace signals and drafts proposals for its own config tunables, the STT vocabulary and the
learned-persona prompt. Claude itself is never tuned.

| Command | What it does |
|---|---|
| `jarvis feedback good\|bad ["note"]` | Rate the last answer, with an optional note. |
| `jarvis improve [run] [--min-evidence N] [--since-days N]` | Draft proposals from the traces. Nothing is changed. `--min-evidence` sets the evidence bar (default 3); `--since-days` limits the trace window (default: trace retention). |
| `jarvis improve list` / `show <id>` | Review drafts. |
| `jarvis improve apply <id> [--yes]` | Apply after a y/N confirmation (`--yes` skips it); the file is backed up first. |
| `jarvis improve revert <id> [--yes] [--force]` | Restore after a y/N confirmation (`--yes` skips it). If the file changed since, only this change is undone, or revert refuses when that is no longer possible; `--force` restores the backup byte for byte, discarding later edits. |

## Retrieval, cache and model router

- **Retrieval** (memory and vault): lexical and semantic results are fused, then reranked with a local
  cross-encoder (`ms-marco-MiniLM-L6-v2`), with mild recency decay and MMR for diversity.
- **Answer cache:** on in shadow mode by default (`answer_cache` in `config/features.json`): it logs would-be
  hits to the usage ledger but does not serve them. Set `settings.mode` to `"serve"` to speak a confident cached
  answer without a Claude turn.
- **Prompt compression:** injected memory context is trimmed to `memory.context_tokens` (default 500, 0 = off).
- **Model router:** off by default (`model_router`, mode `shadow`). It can only choose the model of subagents a
  voice turn spawns; the main turn stays on the session model. Code, deploy and git work never routes below
  Sonnet. It learns from real turns (feedback, retries, interrupts) and retrains when idle:
  `jarvis router report|retrain [--json]`.
- **Routines:** learns recurring requests (no transcripts stored). `jarvis routines` lists them;
  `jarvis routines suggest on|off` turns offers on or off (off by default).

## Privacy

- **Stays local:** always-listen transcription (local Whisper), owner-voice scoring, wake word, memory
  (`~/.jarvis/memory.db`), operational state (`~/.jarvis/state.db`), reminders, vault index and search,
  screenshots and camera frames (deleted after 10 minutes), logs. Other people's speech is never transcribed or
  sent anywhere.
- **Goes to ElevenLabs:** the text Jarvis speaks (TTS), Talk recordings, and the end-of-speech checks and doctor
  round trip (Scribe STT).
- **Goes to Anthropic:** whatever Claude Code sends, as in any session, including screenshots or frames you asked
  it to look at.
- **Keys** live only in `.env.local` (gitignored). Logs redact them, and status shows only presence. Logs store
  prompts, replies and spoken text as lengths only, never raw audio.
- The SQLite databases are owner-only (0600) but not encrypted.

## Rotate the ElevenLabs keys

1. Create a new key in your ElevenLabs account and revoke the old one there.
2. Edit `.env.local` in an editor and replace the value of `ELEVENLABS_API_KEY` (and `_BACKUP` if used).
3. `jarvis shutdown`, then open a session (or run `jarvis doctor`) so the daemon reads the new key.
4. `jarvis status` should show `key_present: true`. `voice_out.settings.key` picks `primary` or `backup`; on a
   quota error the client switches to the other key once.

## Known limits

- **Far-distance pick-up** is weak: the laptop mic, energy gate and voice profile were tuned close up.
- **No plain "Jarvis" wake word model.** Only the pre-trained "hey jarvis" model exists; in always mode the name
  works because local STT finds it in the transcript, which needs a voice profile.
- **Calendar is not connected,** so the briefing has no calendar.
- **Email and calendar by voice are not built.**
- Voice ID is not authentication: a recording or similar voice can pass.
- In always mode, owner speech that names Jarvis during a call or conversation is treated as a command.
- The guard cannot read a script written to disk and then run, and a hook timeout is not a deny.
- If both ElevenLabs keys are exhausted, speech falls back to the local Piper voice (and local Whisper for
  STT). `speech.prefer` in `config/features.json` is `local`, `elevenlabs` or `auto`.

## Troubleshooting

- No sound or no transcript: `jarvis doctor`, then `~/.jarvis/logs/jarvisd.log`.
- Always-listen idle: `jarvis status` shows why under `wake.standby` / `listen.profile`.
- Owner speech rejected: tune with `jarvis voice-check` and `jarvis set-margin <x>`.
- Echo: `jarvis status` shows `aec.on`; if false, PipeWire's echo-cancel module failed to load.
- New instructions ignored: start a new thread.

## Turn it off or uninstall

- `./install.sh off`: unlist the mod and stop the daemon.
- `./install.sh guard-off`: remove the guard hooks.
- `./install.sh uninstall`: off, remove the CLI link, and move `~/.jarvis` to the Trash. The project folder is left.

## Other capabilities

Local memory (`jarvis memory`, `projects`, `priorities`), operations (`jarvis ops --help`) and the restaurant
website builder (`jarvis website template|validate|build|preview`) are described in
`jarvis --help`.

## Licence

Open Jarvis is licensed under GPL-3.0. See [LICENSE](LICENSE).

## Third-party licences

Models are downloaded at setup and are not included in this repository.

| Component | Licence |
|---|---|
| Piper (`piper-tts`) | GPL-3.0-or-later |
| Piper voice `en_GB-northern_english_male-medium` | CC-BY-SA-4.0 |
| openWakeWord "hey jarvis" model | CC BY-NC-SA 4.0 (non-commercial; downloaded at setup, not bundled) |
| Silero VAD | MIT |
| `ms-marco-MiniLM-L6-v2` | see upstream: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 |
| `all-MiniLM-L6-v2` | see upstream: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| `metaphone` | see upstream: https://pypi.org/project/Metaphone/ |
