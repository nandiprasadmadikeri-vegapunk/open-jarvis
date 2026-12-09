# Jarvis architecture

A short technical overview. [BLUEPRINT.md](../BLUEPRINT.md) has the component map; this page collects the
implementation notes the source comments point to. Cross-check details against the current source.

## Components

- `core/jarvisd.py`: the local daemon. The Claude Code mod (`mod/hooks/`) talks to it over a Unix socket (HTTP).
  Events have a small fixed set of base types; features add their own types.
- `features/`: one file per feature, toggled in `config/features.json`. Feature settings declared in code are
  defaults; any `settings` block in `config/features.json` overrides them key by key.
- `hooks/guard.py`: a fail-closed PreToolUse hook that asks before irreversible actions, configured by
  `config/guard.json`.
- `vault/`, `orb/`, `hud/`: loopback-only web views (random port, per-launch token, exact Host check).

## Configuration

| Setting | Default | Override |
|---|---|---|
| Notes vault (read-only) | `~/notes` | `VAULT_PATH` env var; `vault_path` in `config/guard.json` |
| Memory / operations project roots | the Jarvis checkout | `JARVIS_PROJECT_ROOT`, or `project_roots` in `config/features.json` |
| App / website builder output roots | the checkout's parent folder | `JARVIS_PROJECTS_DIR`, or `project_roots` in `config/features.json` |
| ElevenLabs voice | a premade library voice | `jarvis voices` |

Runtime state (databases, logs, models, voice profile) lives under the per-user Jarvis state folder in the home
directory and is never part of the repo.

## Models

All models are plain downloads into the Jarvis models folder; none are bundled.

- openWakeWord v0.5.1 (CC BY-NC-SA 4.0, non-commercial), sha256:
  - `melspectrogram.onnx` ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f
  - `embedding_model.onnx` 70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f
  - `hey_jarvis_v0.1.onnx` 94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb
- `faster-distil-whisper-small.en/` from `Systran/faster-distil-whisper-small.en` at revision
  `ef77d90526ccd62cde3808ee70626a01e5cf83e4` (MIT). sha256 of `model.bin`:
  1187de3982cdcf962a2fb8f797e429fb4651b875b18fe9ce50b58b52fc9072b7
- `voxceleb_resnet34.onnx` (WeSpeaker), sha256 9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1.
  Licence: the model hub says Apache-2.0, WeSpeaker's docs say CC BY 4.0 for VoxCeleb models.
- `all-MiniLM-L6-v2` for local embeddings (memory and vault search).
- Silero VAD v5.1.2 (`silero_vad.onnx`, MIT).

## Speech output

ElevenLabs streaming TTS (PCM) is the default. The local fallback is Piper (`piper-tts`, GPL-3.0-or-later, ONNX
on CPU) with the `en_GB-northern_english_male-medium` voice, from
https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_GB/northern_english_male/medium. It runs at
22.05 kHz and is resampled to 24 kHz. When cloud credit runs out, TTS goes to Piper and STT to local Whisper.

## Speech input

- Local STT uses a short-context encode: at least 10 s of (padded) audio; shorter contexts hurt accuracy.
- A rolling endpoint transcribes while the user is still speaking, so end-of-speech to text stays small.
- Barge-in: speech that scores as the owner's voice while Jarvis is talking stops playback.
- Echo cancellation uses PipeWire's `module-echo-cancel`.
- Jarvis's own spoken lines are kept in memory only (never logged) so they are not heard back as commands.

## Model routing

Hard tasks are delegated to background tasks; the main turn stays on the session model.

## Safety

- The hook fails closed, asks before irreversible actions, and protects its own confirmation-token state.
- The vault server has no write route; the hook asks before any change under the vault path.
- The daemon socket is owner-only; SQLite databases are 0600 (not encrypted).

## Debugging lessons

- FFmpeg 9 dropped `-ac` for the raw demuxer; use `-ch_layout mono`.
- `pw-record` without `--raw` writes a Sun AU header (big-endian); read as PCM it is noise.
- A DC offset on the mic hid speech; remove each frame's mean before measuring energy, and don't let loudness
  raise the noise floor until speech no longer clears it.
- Streams that end early can leave HUD bars up; drop pending level frames before the closing 0.
- openWakeWord keeps 10 s of audio and copies it every frame; trim its buffer.
- aiohttp does not cancel handlers on disconnect; end streams yourself.
- Hot-reloaded features can load against older core code; features must tolerate missing attributes.
- Tests must not inherit the user's live toggles.
