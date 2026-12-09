# Working on Jarvis

## Where to work

- `bin/jarvis` invokes `core/cli.py`. `core/jarvisd.py` runs the local daemon, and `config/features.json` configures the modules under `features/`.
- `mod/hooks/register.tsx` attaches the daemon to interactive Claude Code sessions and registers the Jarvis controls. `mod/hooks/hud.tsx` and `mod/hooks/chrome.tsx` draw the interface.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [BLUEPRINT.md](BLUEPRINT.md) for the design, and [JARVIS_BUILD_PROMPT.md](JARVIS_BUILD_PROMPT.md) for the original spec.
- Keep secrets, private runtime data, and conversation transcripts out of source files.

## Verify changes

- From the Jarvis directory, run `.venv/bin/python -m pytest` for Python changes. Use a focused test file during iteration.
- For Claude Code mod changes, run `claude plugin test mod` and `claude plugin validate mod`.
- For changes to recording, spoken replies, or HUD rendering, include a live check in an interactive local Claude Code session when possible. Use `./install.sh status` and `/jarvis doctor`.
