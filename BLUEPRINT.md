# Jarvis blueprint

What Jarvis is made of, where its state lives, and the boundaries that keep it safe. Cross-check details against
the current source; implementation notes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Shape

```
 Claude Code session (interactive)
   └─ mod/hooks/register.tsx ── spawns `jarvis attach` (ndjson events) ── jarvisd
        hud.tsx / chrome.tsx (HUD)        commands over Unix socket ──────►  │
   └─ classic hooks: hooks/guard.sh pre | prompt   (no jarvisd dependency)  │
                                                                             ├─ features/*.py (registry)
 bin/jarvis ── core/cli.py ─────────────── Unix socket ───────────────────►  ├─ mic, speech queue, state
 orb/server.py, vault/server.py (127.0.0.1, token)                           └─ vault search listener
```

Claude Code is the only model. Jarvis never rewrites a reply before speaking it.

## The daemon (`core/jarvisd.py`)

- One per user (`flock`), listening on `~/.jarvis/run/jarvisd.sock` (0600, folders 0700).
- Owns the microphone stream, the speech queue (priority guard 0, reminder 1, reply 2, narration 3; one voice at a
  time; barge-in), the state machine (idle, listening, transcribing, thinking, speaking, error) and feature loading.
- Hot-reloads `config/features.json`. Exits 15 s after the last session detaches.
- Starts PipeWire echo cancellation (`core/aec.py`, `module-echo-cancel`, webrtc) and unloads it on exit.
- Serves `/context` per turn (bounded, quoted memory and situation evidence, `core/retrieval.py`), `/memory`,
  `/reminders`, `/playback`, `/ops/*` and health.
- Starts a separate loopback listener for vault search (`GET /vault/search`, Bearer token + Host check); its port
  and token are in `~/.jarvis/run/vault_search.json` (0600, removed on shutdown).

Core modules: `audio.py` (pw-record, ffplay), `eleven.py` (TTS/STT, key failover), `local_stt.py`
(faster-whisper, short context), `endpoint.py` (SmartEnd, rolling transcription), `speaker.py` (owner voice),
`self_echo.py` (drops Jarvis's own lines), `speech.py` (normalising text for speech), `reminders.py`,
`memory_store.py` / `retrieval.py` / `embed.py` / `semantic.py` (local memory), `query_analysis.py` (QueryFrame),
`state_store.py` / `operations.py` / `planner.py` / `capabilities.py` / `situation.py` (operations),
`vault_search.py`, `website_builder.py`, `doctor.py`, `cli.py`.

## The mod (`mod/hooks/`)

- `register.tsx`: attaches interactive sessions only, carries the 🎙 voice flag from the prompt text through
  `turn.start` to `turn.end`, submits voice prompts, injects per-turn context, registers `/jarvis` commands and
  the Confirm control. `hud.tsx`, `chrome.tsx`, `ring.ts`, `theme.tsx` draw the HUD (reactor ring, SYSTEMS
  toggles from the registry, TELEMETRY).
- Loaded in every project through `env.CLAUDE_CODE_PLUGIN_DIRS` in `~/.claude/settings.json`.

## Features (`features/`, one file each, listed in `config/features.json`)

Each declares a `Feature(id, label, description, enabled_by_default, subscribes, handlers, ...)` plus optional
instructions and a self-test.

| Feature | Role |
|---|---|
| voice_out | ElevenLabs flash v2.5 streaming PCM into ffplay |
| voice_in | Talk: record, Scribe STT, auto-send |
| speakable_reply | line-1 contract; speaks the completed reply's spoken line |
| speak_typed | same for typed prompts (toggle) |
| persona | the Jarvis voice and "sir" |
| wake_word | openWakeWord "hey jarvis" |
| always_listen | owner-only, name-gated listening with local STT and barge-in |
| conversation | follow-up window after a reply plays |
| narration | short status lines, including parallel-task lines |
| reminders | timers and reminders |
| memory | local memory capture and context |
| operations | projects, goals, tasks, monitors, briefing |
| screen_eyes, camera_eyes | instructions to use `helpers/eyes.py` |
| skills_voice | voice turns use installed skills like typed turns |
| guard_voice | speaks pending guard questions, HUD Confirm |
| vault | answer from the vault, cite paths, search first |
| website_builder | research-first restaurant site workflow |

The earlier briefing and team feature files were archived in `.claude/archives/audit-unused-2026-11-28.tar.gz`;
parallel work now relies on Claude Code's own background agents plus narration.

## Helpers

- `helpers/eyes.py`: one screenshot through the GNOME portal, or one camera frame through ffmpeg v4l2, saved to
  `~/.jarvis/run/eyes` (0700) and deleted after 10 minutes; 10 s camera timeout. Run as `jarvis eyes screen|camera`.
- `helpers/query_bench.py`, `helpers/rag_bench.py`: local benchmarks.

## The guard (`hooks/guard.py`, `hooks/guard.sh`, `config/guard.json`)

A classic PreToolUse hook (Bash, Write/Edit/MultiEdit/NotebookEdit, Read/Grep/Glob, `mcp__.*`) and a
UserPromptSubmit hook. Standard library only, no daemon. Decisions: pass, ask (deny with a reversible route or a
spoken question), deny (self-protection). Confirmation tokens are single-use, 60 s, bound to the exact call and
minted only by the input path (the prompt hook or the HUD), never by tools. Every decision is logged without the
command. Any tool call touching the guard's state or files is denied.

## The vault and the orb

- `vault/index.py` parses wikilinks, markdown links and tags into a graph; `vault/server.py` serves it on
  127.0.0.1, random port, per-launch token, exact Host, GET/HEAD only, traversal and symlinks blocked, files opened
  `O_RDONLY|O_NOFOLLOW`, notes sanitised, CSP. `vault/static/` draws a 3D graph with vendored three.js.
  Vault path: `~/notes` by default (override with `VAULT_PATH`).
- `orb/server.py` + `orb/static/`: the HD orb window, same local-server model, its own Chrome profile.

## Data under `~/.jarvis`

| Path | Contents |
|---|---|
| `run/jarvisd.sock` | daemon socket (0600) |
| `run/vault_search.json` | vault search port and token (0600) |
| `run/eyes/` | temporary screenshots and frames |
| `logs/` | `jarvisd.log` (1 MB x 5), guard, orb and vault logs; no keys, no raw audio, text as lengths |
| `models/` | wake-word, Whisper, speaker and MiniLM models |
| `voice/` | enrolment WAVs and `speaker.npz` (owner profile) |
| `memory.db` | memory, 90-day turns, project chunks and vectors (SQLite, 0600, not encrypted) |
| `memory.jsonl` | legacy memory, kept for rollback |
| `state.db` | operational state (SQLite, 0600) |
| `reminders.json` | reminders (0600) |
| `index/` | vault search index |
| `guard/` | pending question and confirm tokens (guard only) |
| `orb-profile/`, `vault-profile/` | separate Chrome profiles (0700) |

Secrets are only in the repo's `.env.local` (gitignored).

## Boundaries

- **Hooks fail open.** Every mod call to jarvisd races a 200 ms budget; if the daemon is down or slow, the prompt
  goes through unchanged. Retrieval errors give an empty context block.
- **The guard fails closed.** Any exception, bad JSON, missing config or missing python3 exits 2 and blocks the
  call. Only its prompt mode always exits 0, because no token is the safe failure.
- **Owner gate.** Always-listen acts only on utterances that score as the owner's voice and name Jarvis; other
  voices are not transcribed. Memory writes need a typed turn or an owner voice turn whose prompt contains the text;
  Talk/wake memory writes wait for a typed yes. Voice ID is not authentication.
- **Read-only vault.** The server has no write route; the guard asks before any change under the vault path.
- **Local by default.** Network use is ElevenLabs (TTS, Talk STT, endpoint checks) and Claude Code itself.

## Debugging lessons

- FFmpeg 9 dropped `ffplay -ac`; use `-ch_layout mono`.
- `pw-record` without `--raw` writes a Sun AU header; read as PCM it is noise.
- aiohttp does not cancel handlers on disconnect and waits 60 s+ on shutdown; end streams yourself.
- A DC offset on the mic hid speech; remove each frame's mean before measuring energy.
- `PULSE_SINK` is ignored by ffplay's SDL PipeWire backend; route with `PIPEWIRE_PROPS`.
- Audio played by another process must be announced (`jarvis played`) or it can be heard as a command.
- A mod's own `$.prompt.submit` does not run that mod's prompt hooks, so the voice flag rides in the text.
- Hot-reloaded features can load against older core code; features must tolerate missing attributes.
- Tests must not inherit the user's live toggles.

## Rebuild prompt

Paste into a fresh Claude Code session on Fedora:

> Build "Jarvis", a voice layer for local Claude Code on Fedora (GNOME, PipeWire). Claude Code is the only model;
> never rewrite replies. Create a Python daemon `jarvisd` (uv venv, pinned deps) on a 0600 Unix socket under
> `~/.jarvis/run` that owns the mic (`pw-record --raw`), a priority speech queue with barge-in, state, and a
> hot-reloaded feature registry `config/features.json` with one file per feature. Add a Claude Code mod that
> attaches interactive sessions, marks voice prompts with 🎙, injects per-turn context within a 200 ms fail-open
> budget, and draws a HUD ring with feature toggles. Voice out: ElevenLabs lowest-latency streaming TTS as PCM into
> ffplay. Voice in: Talk button with ElevenLabs STT behind an interface, auto-send. Speak line 1 of the final reply
> verbatim. Add openWakeWord "hey jarvis" (ONNX), owner-voice always-listen with local faster-whisper and a
> WeSpeaker profile, name-gated commands, PipeWire echo cancellation, self-echo suppression, reminders, local
> SQLite memory with MiniLM retrieval, screen (GNOME portal) and camera (ffmpeg v4l2) capture, a read-only
> token-protected 127.0.0.1 vault graph server, and a self-contained fail-closed PreToolUse guard for irreversible
> actions with single-use confirm tokens minted only by the input path, proved in all six permission modes. Keys
> only in a gitignored `.env.local`; never log keys, raw audio or text. Keep a running notes file of decisions and
> every bug's root cause.
