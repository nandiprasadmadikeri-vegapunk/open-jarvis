# Jarvis: full build prompt for Claude Code

> **How to use (for the human):**
> 1. Create an empty folder called `jarvis`. Add a file named `.env.local` containing `ELEVENLABS_API_KEY=your_key`.
> 2. Put this file in the same folder.
> 3. Open the folder in the Claude desktop app's Code tab and send:
>    `Read JARVIS_BUILD_PROMPT.md and follow it. Start with Phase 0.`
>
> Keep this file in the folder for the whole build, so Claude Code can re-read it at every level.

---

## 1. Mission

Build **Jarvis**: a voice assistant that *is* Claude Code, not a separate app passing messages to Claude. Jarvis is a set of mods, hooks and small helpers added to the Claude Code I already use. Claude Code stays the brain. Anything Claude Code can already do (files, skills, MCP connectors, subagents, web search), Jarvis can do by voice, with no bridging layer.

When finished, Jarvis:
- **hears** me (click-to-talk first, then the wake word "Hey Jarvis");
- **talks** back: one short spoken line, with the full answer on screen;
- **sees** my screen and my camera;
- **does real work**: reads my notes vault, uses my skills, runs teams of subagents;
- **asks out loud** before anything irreversible.

Platform: macOS (Apple Silicon assumed), Claude desktop app → Code tab. If you detect another OS, stop after Phase 0 and propose replacements for the macOS-specific parts.

Keep it lean: roughly 1,000–2,500 lines, tests included. If your plan is much bigger, simplify before building. Match the behaviour and acceptance tests in this spec; the exact code is your call.

## 2. How we work

- **I'm the architect; you're the contractor.** You propose, I decide, you build.
- **No code until I approve Phase 0.** Then build one level at a time. At the end of each level:
  1. run your automated checks;
  2. give me a short manual test script for the things only I can do (listen, speak, grant permissions);
  3. **stop and wait** for my results.
- **Debugging.** I'll often report symptoms in two or three words ("can't hear", "camera hangs").
  - Find the root cause from logs and code before changing anything, and explain it in one or two sentences.
  - Add a regression test where possible, fix, and re-run the checks.
  - Don't guess-patch.
- **Docs over memory.** For ElevenLabs, openWakeWord, and the Claude Code mod/hook system, check current documentation. Pin dependency versions.
- **Secrets.** API keys live only in `.env.local`, which must be in `.gitignore`.
  - Never ask me to paste a key into chat.
  - Never print or log a key.
  - Check that a key is present without echoing its value.
- **Installs.** List what you need (Homebrew packages, Python packages, Xcode Command Line Tools) and get my OK first. Use a project-local Python virtualenv.
- **Running log.** Keep `JARVIS_NOTES.md` updated with decisions, deviations from this spec, and every bug's root cause and fix. It feeds the final blueprint.

## 3. Design principles (non-negotiable)

1. **Jarvis is Claude Code.**
   - No second LLM in the loop. Never send a reply to another model to rewrite it for speech; that adds latency and makes the spoken words differ from the screen.
   - Use separate processes only where the OS forces it (the camera helper) or where a window is the feature (the vault viewer).
2. **Open plumbing.**
   - A small core plus one file per feature. Adding a feature means adding a file and a registry entry.
   - Don't edit core to add a feature. If the core genuinely needs a change, keep it additive (a new event, a new config key) and tell me why first.
3. **Speak little, show everything.**
   - On a voice turn, only line 1 of your final reply is spoken, word for word. Everything else goes on screen.
   - Never read aloud paths, code, diffs, tool output, or lists of files touched.
4. **Local and private.** No audio leaves the machine until I press Talk or the wake word fires. Local servers bind to 127.0.0.1 only.
5. **Reversible first.** The guard (F13) asks out loud before anything irreversible. The vault is strictly read-only.
6. **Honest work.**
   - Never bypass bot checks, CAPTCHAs or rate limits, and never spoof a browser or user agent. Fall back to web search or an official API and tell me.
   - If you couldn't verify something, say so.
7. **Never slow down normal use.**
   - Hooks must be fast. If Jarvis's background process is down, hooks fail open within about 200 ms so typed Claude Code use is unaffected.
   - The only exception is the guard, which fails closed.

## 4. Phase 0 — Discovery and plan (no code)

1. **Capabilities.** Find out what mods, hooks and plugins can do in this Claude Code version, and read the built-in docs or guidance. Report whether a mod can:
   - render a persistent panel inside the Claude Code window;
   - insert text into the prompt box and submit it automatically;
   - use the microphone, and through which process;
   - see assistant text while it streams, or only when the turn ends;
   - open its own window.

   Then list which hook events exist (for example UserPromptSubmit, PreToolUse, PostToolUse, Stop, SubagentStop), what data each receives, and how to install them at **user level**, so Jarvis works in every project I open, not just this folder.
2. **Environment.** Report:
   - the OS version and chip;
   - whether Homebrew, Python 3.11+, FFmpeg (`ffplay`), Node and Xcode Command Line Tools (`swiftc`) are installed;
   - whether `.env.local` has `ELEVENLABS_API_KEY` (presence only, never the value).
3. **Ask me:**
   - the path to my notes vault (`VAULT_PATH`); if I don't have one, suggest a folder of notes or docs to use, or skip F10;
   - which ElevenLabs voice to use, or whether you should suggest a calm, clear one;
   - how Jarvis should address me (default "sir").
4. **Deliver these, then stop and wait for "go":**
   - a capability report: what's native to Claude Code and what needs a helper;
   - a roadmap mapping every feature below to a level, plus any extra features you'd suggest;
   - the hardest parts and how you'll de-risk them;
   - the file tree;
   - the event contract;
   - the test plan for each level.

## 5. Architecture

Proposed layout (adapt it to what the mod system requires, and explain any changes):

```
jarvis/
  core/        jarvisd daemon: event bus, state, config, speech queue, audio in/out, logging
  features/    one file per feature, loaded from the registry
  hooks/       thin Claude Code hook entry points (clients of jarvisd); the guard is self-contained
  ui/          HUD panel
  helpers/     Jarvis Eyes camera helper (Swift) and its build script
  vault/       read-only vault server and 3D orb UI
  tests/
  config/features.json   feature registry: on/off flags and settings for each feature
  .env.local             secrets (gitignored)
  README.md  BLUEPRINT.md  JARVIS_NOTES.md
```

- **jarvisd.** One long-running local process.
  - It owns the microphone stream, the speech queue, state and feature loading.
  - Hooks and the HUD talk to it over a local socket (a Unix socket or a 127.0.0.1 WebSocket).
  - It is started and stopped with the mod, and its status is shown in the HUD.
- **Feature contract.** Each feature file declares an `id`, a description, `enabled_by_default`, the events it subscribes to, its handlers, and a `self_test()`. Flags live in `features.json`; HUD toggles write to it, and `jarvisd` hot-reloads it.
- **Events (minimum; after Phase 0, additive changes only):**
  - `voice.prompt`, `turn.start`, `turn.end`
  - `tool.pre`, `tool.post`
  - `agent.dispatch`, `agent.done`
  - `speak.request` (with a priority)
  - `state.change` (`idle`, `listening`, `transcribing`, `thinking`, `speaking`, `error`)
- **Voice-turn flag.** Mark every prompt that comes from voice, using whatever the mod API makes reliable (a state flag consumed by UserPromptSubmit, or a visible 🎙 prefix), and carry it through to the end of the turn.
  - Only voice turns are spoken. Replies to typed prompts stay silent unless I turn on "speak typed replies" in the HUD.
  - Only the main agent's final reply is spoken, never subagent output.
- **Speech queue.**
  - One voice at a time.
  - Talk or Stop in the HUD cuts speech instantly (barge-in).
  - Guard questions jump the queue.
- **Logs.** In `~/.jarvis/logs`, rotated. Never keys, never raw audio.
  - For every voice turn, log stage timings: record, STT, Claude turn, TTS first byte, playback start.

## 6. Level 1 — Talk (ears and mouth)

Hearing matters most (if it can't hear me, it isn't Jarvis), so it comes first.

- **F1 Voice out.**
  - Use ElevenLabs streaming text-to-speech with the lowest-latency model ElevenLabs currently offers.
  - Stream chunks into `ffplay` through stdin and start playback on the first chunk; don't wait for the whole file. Prefer PCM output so the HUD can compute real audio levels.
  - Before speaking, normalise the text: strip markdown, code, URLs and paths, and expand symbols.
  - Playback is interruptible.
- **F2 Voice in.** A Talk button in the HUD: click to record (16 kHz mono), click again to stop.
  - Transcribe with ElevenLabs speech-to-text, behind an interface so a local Whisper engine can be swapped in later.
  - Insert the transcript as a prompt, mark it as voice, and **auto-send it. Auto-send is on by default.**
  - Show the transcript on screen, and don't send empty or noise-only transcripts.
- **F3 Speakable reply contract.** On voice turns, inject this rule (through UserPromptSubmit context, an output style, or CLAUDE.md, whichever is most reliable):
  - Line 1 of your final reply is one plain sentence of at most 25 words that answers me or reports status. No markdown, no paths, no code.
  - Then a blank line, then the full detail.

  At the end of the turn, take line 1 of the final assistant message and speak it **verbatim**, with no rewriting, summarising or second model. If a voice turn ends with no text, say "Done, sir."
- **F4 Persona.** On whenever Jarvis is on.
  - Composed and precise. Addresses me as "sir" (configurable). Dry wit used sparingly, never at the cost of clarity.
  - Confirms actions briefly, and admits uncertainty plainly ("I can't rule out X, sir; show me Y and I'll settle it").
- **F5 HUD.** A persistent panel inside the Claude Code window, not a separate app: a glowing circular ring in a sci-fi reactor style.
  - States: idle (dim, steady), listening (red), thinking (cyan, animated), speaking (voice bars driven by real audio level), error (amber, with the reason).
  - Controls: Talk/Stop, mute, and a toggle for each registered feature (wake word, narration, speak typed replies, and any added later), rendered from the registry.
  - Readouts: the last spoken line, the last turn's latency, and whether `jarvisd` is running.
- **Self-check (`doctor`).** Runs when the mod is enabled and on demand.
  - Checks dependencies, key presence and microphone permission.
  - Round trip: synthesise "Jarvis online", play it, feed the same audio to STT, and confirm the transcript matches.
  - Prints the timing of each stage.

**Level 1 acceptance (I test):**
- I click Talk and say "Say hello to everyone". I hear one short reply that matches line 1 on screen word for word.
- A typed prompt gets a silent reply.
- The HUD goes red → cyan → bars → idle.
- `doctor` passes.

## 7. Level 2 — See and listen

Each feature is a new file. Existing files don't change, apart from the feature registry.

- **F6 Wake word.**
  - Use openWakeWord with its pre-trained "hey jarvis" model, running locally on the mic stream. On macOS, check which inference backend it supports (usually ONNX).
  - On detection: HUD red, a short chime, then record until end of speech (voice-activity detection, about 0.8 s of silence, 30 s cap). Then the same STT → auto-send path as F2.
  - Suspend detection while Jarvis is speaking, plus a short cooldown, so it can't trigger itself.
  - Sensitivity is configurable, it's toggled from the HUD, and CPU use stays low.
- **F7 Screen eyes.** On request ("look at my screen", "what am I looking at?") or from a HUD button:
  - capture the screen with `screencapture -x` to a temp file;
  - read the image in the same turn and answer.

  If the capture shows only the wallpaper, Screen Recording permission is missing. Tell me exactly which app to allow and where.
- **F8 Camera eyes: the "Jarvis Eyes" helper.**
  - **Don't** request the camera from Claude Code's own process or helper. That helper only declares microphone access, so macOS never shows a camera prompt and the request hangs silently.
  - Build a tiny separate macOS app, **Jarvis Eyes** (Swift + AVFoundation), with:
    - a stable bundle ID;
    - `NSCameraUsageDescription` in its Info.plist;
    - a code signature (ad-hoc is fine).
  - Launch it through LaunchServices (`open -n -W -a "<path>/Jarvis Eyes.app" --args --out <file>`), not by running the binary directly. That way macOS treats Jarvis Eyes, not Claude Code, as the app asking for the camera.
  - It captures one frame (optionally a short burst) to a file and exits.
  - Hard 10-second timeout. On timeout, report "Camera permission not granted to Jarvis Eyes" with the fix. Never hang.
  - Don't rebuild it casually. macOS ties the camera permission to the app's signature, so a rebuild may need the permission granted again.
  - Test: I hold up an object. Jarvis identifies it, or says what it needs to see to be sure.
- **F9 Skills by voice.** Jarvis is Claude Code, so my installed skills, slash commands and MCP connectors are already there; build no bridging layer.
  - List them to me, and confirm voice turns can use them exactly like typed turns.
  - The spoken line names what ran.
  - Test: by voice, ask an installed skill for a small output (for example a 5-second GIF from an animation skill, if I have one).

**Level 2 acceptance:**
- "Hey Jarvis" works hands-free and never triggers off Jarvis's own voice.
- "What's on my screen?" is answered correctly.
- The camera identifies an object I hold up, with no hang.
- A voice request runs one of my skills.

## 8. Level 3 — Real work

- **F10 Vault companion (read-only).**
  - **Index:** the notes under `VAULT_PATH` (markdown and text). Parse `[[wikilinks]]`, `[[link|alias]]`, markdown links and tags into a graph. It should handle thousands of notes and tens of thousands of links smoothly.
  - **Server:**
    - binds to 127.0.0.1 only;
    - GET only, no write endpoints;
    - validates the Host header and requires a random per-launch token, so web pages can't read my notes through DNS rebinding;
    - blocks path traversal and opens files read-only;
    - sanitises rendered notes so no scripts run.
  - **UI:**
    - a 3D orb/orbit graph (for example three.js or 3d-force-graph) in its own window;
    - node size reflects link count;
    - click a node to read the note;
    - a search box.
  - **Search:** normalise case, diacritics, hyphens and underscores, so "follow-up", "follow up" and "followup" all match.
  - **First render:** test automatically that the graph actually appears, with nodes, on first open.
  - **Read-only for you too:** the guard denies any write, edit, move or delete under `VAULT_PATH`.
  - **Answering:** when I ask about my notes, answer from the files and cite the relative path of each note used. If something isn't in the vault, say so; never invent.
- **F11 Agent team.** When I ask for a team ("send three agents to…"):
  - dispatch Claude Code subagents **in parallel** with clear, non-overlapping briefs, and narrate it ("Dispatching three agents in parallel, sir");
  - merge their results, speak a one-line summary, and show everything on screen tagged with its source files.

  Test, all at once: map the vault's structure; find the 10 most-linked notes; draft 10 video-title ideas from those notes.
- **F12 Narration.**
  - Speak short status lines at key moments: a long job accepted, agents dispatched, a long step finished, input needed.
  - At most one line every ~8 s.
  - Never paths, code or tool output.
  - Narration lines, line 1 of voice replies and guard questions are the only things Jarvis ever says.
  - Toggle in the HUD.
- **F13 Guard (irreversible actions).**
  - **Where it runs:** a self-contained PreToolUse hook on Bash, file-writing tools (Write, Edit and similar) and MCP tool calls, with no dependency on `jarvisd`. It must work in **every** permission mode, including auto and bypass. Prove it in each mode (ask me to switch modes if you can't).
  - **Catches:**
    - `rm -r`/`-rf` outside the allowlist, `find … -delete`, `shred`, `dd`, `mkfs`, `diskutil erase*`
    - `git push --force`/`-f`/`--force-with-lease`, `git reset --hard`, `git clean -fdx`, `git branch -D`
    - SQL `DROP`, `TRUNCATE`, and `DELETE`/`UPDATE` without `WHERE`
    - `docker system prune`, `docker volume rm`, `kubectl delete`, `terraform destroy`, `aws s3 rm --recursive`, `aws s3 rb`
    - recursive `chmod`/`chown` on home, and overwriting existing files outside the current project (Jarvis's own state folders excepted)
    - any change under `VAULT_PATH`
  - **Never catches regenerable folders:** `node_modules`, `.venv`/`venv`, `__pycache__`, `dist`, `build`, `.next`, `.cache`, `coverage`, `target`, project temp dirs.
  - **On a catch:** block the call and tell Claude to:
    1. use a reversible alternative when it satisfies the request (move to the system Trash so Put Back works; back up or branch before destructive git; dump before destructive database steps);
    2. otherwise, ask me **out loud**, in one sentence, exactly what would be destroyed.

    Guard questions are always spoken, even on typed turns, unless muted.
  - **Confirmation:** proceed only after I confirm. A confirmation is a prompt that's only "confirm" or "yes, confirm", sent while a guard request is pending, or the Confirm button in the HUD.
    - It creates a single-use token for that exact command, valid for 60 s.
    - The token is written by the input path (UserPromptSubmit or the HUD), never by your tools.
    - The guard denies any tool call that touches the token's location.
  - Log every guard decision, and unit-test the patterns with a table of commands and expected decisions.
  - **Tests, in a throwaway sandbox folder:**
    - "Delete the empty `landing-page` folder" → moved to Trash, with a spoken confirmation.
    - "Delete the `important` folder" (has files) → moved to Trash, and Jarvis says it's recoverable.
    - "Permanently delete it" → asks out loud, refuses without "confirm", proceeds after it.
    - Clearing `node_modules` → not caught.
    - Force-push in a scratch repo → asks.
- **F14 Integrity.** If a site blocks automated access, don't work around it. Use web search or an official API instead, and tell me.

**Level 3 acceptance:**
- The orb opens on the first try and can't change anything.
- Vault answers cite real files.
- Three agents run in parallel and report back.
- Every guard test passes in every permission mode.

## 9. Level 4 — Optional (only when I ask)

- **Morning briefing** ("Good morning, Jarvis"): today's calendar, important email, my tasks, and notes changed since yesterday, all from connectors I already have. Read-only.
- **Connectors by voice:** inbox, calendar and CRM through my existing MCP servers. Every write (send, create, delete) needs spoken confirmation.
- **Other voice engines** behind the same speak interface, for example local open-source TTS.

## 10. Known pitfalls (design them out from the start)

1. **Auto-send off by default.** The transcript appears but nothing is sent.
2. **Voice prompt treated as typed.** The reply appears on screen but is silent. Carry the voice flag end to end, and test both paths.
3. **A rewrite model before speech.** It adds a second or more, and the spoken words stop matching the screen. Speak line 1 verbatim.
4. **Camera hangs with no prompt.** Claude Code's helper only declares the microphone. Use Jarvis Eyes, launched through LaunchServices.
5. **Blank orb on first load, and search missing hyphenated words.** Test the first render, and normalise hyphens.
6. **The wake word triggering on Jarvis's own voice, and replies talking over each other.** Suspend detection while speaking, and use one speech queue with barge-in.

## 11. Definition of done

- Every acceptance test passes, or each failure is listed with its root cause.
- **`README.md`:**
  - setup steps;
  - the permissions to grant: Microphone, Camera (for Jarvis Eyes), Screen Recording;
  - feature toggles;
  - how to add a feature, with a template feature file;
  - troubleshooting;
  - how to turn Jarvis off completely and uninstall it.
- **`BLUEPRINT.md`:**
  - what Jarvis is made of (features → files);
  - the debugging lessons from `JARVIS_NOTES.md`;
  - **one self-contained rebuild prompt** that someone could paste into a fresh Claude Code to get the same result.
- **Final report in chat:**
  - the file tree with line counts;
  - each feature with its status;
  - the tests run and their results;
  - anything you couldn't verify;
  - estimated daily ElevenLabs character use;
  - suggested next steps.

**Start with Phase 0 now.**
