#!/usr/bin/env bash
# Jarvis installer: ./install.sh on | off | uninstall | status
#   on         venv (pinned by uv.lock), ~/.jarvis, the mod listed in ~/.claude/settings.json, ~/.local/bin/jarvis
#   off        unlist the mod and stop jarvisd; files stay
#   uninstall  off, then remove the jarvis link and move ~/.jarvis to the Trash
#   guard-on   register the F13 guard (hooks/guard.sh) as PreToolUse + UserPromptSubmit hooks in settings.json
#   guard-off  remove exactly those two entries
# ~/.claude/settings.json is backed up beside itself before every edit.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
MOD="$ROOT/mod"
SETTINGS="$HOME/.claude/settings.json"
JHOME="${JARVIS_HOME:-$HOME/.jarvis}"
LINK="$HOME/.local/bin/jarvis"

plugin_dirs() {  # $1 = add | remove: edit env.CLAUDE_CODE_PLUGIN_DIRS (':'-separated) in place
  mkdir -p "$(dirname "$SETTINGS")"
  [ -f "$SETTINGS" ] || echo '{}' > "$SETTINGS"
  cp -p "$SETTINGS" "$SETTINGS.jarvis-backup-$(date +%Y%m%d-%H%M%S)"
  python3 -I - "$SETTINGS" "$MOD" "$1" <<'EOF'
import json, sys
path, mod, action = sys.argv[1:]
with open(path) as f:
    cfg = json.load(f)
env = cfg.setdefault("env", {})
dirs = [d for d in env.get("CLAUDE_CODE_PLUGIN_DIRS", "").split(":") if d and d != mod]
if action == "add":
    dirs.append(mod)
if dirs:
    env["CLAUDE_CODE_PLUGIN_DIRS"] = ":".join(dirs)
else:
    env.pop("CLAUDE_CODE_PLUGIN_DIRS", None)
if not env:
    cfg.pop("env")
with open(path, "w") as f:  # same file, so its permissions stay
    json.dump(cfg, f, indent=2)
    f.write("\n")
EOF
}

guard_hooks() {  # $1 = add | remove: the guard's entries in settings.json `hooks`, matched by command
  mkdir -p "$(dirname "$SETTINGS")"
  [ -f "$SETTINGS" ] || echo '{}' > "$SETTINGS"
  cp -p "$SETTINGS" "$SETTINGS.jarvis-backup-$(date +%Y%m%d-%H%M%S)"
  python3 -I - "$SETTINGS" "$ROOT/hooks/guard.sh" "$1" <<'EOF'
import json, sys
path, guard, action = sys.argv[1:]
with open(path) as f:
    cfg = json.load(f)
want = {
    "PreToolUse": {"matcher": "Bash|Write|Edit|MultiEdit|NotebookEdit|Read|Grep|Glob|mcp__.*",
                   "hooks": [{"type": "command", "command": f"{guard} pre", "timeout": 10}]},
    "UserPromptSubmit": {"hooks": [{"type": "command", "command": f"{guard} prompt", "timeout": 10}]},
}
hooks = cfg.setdefault("hooks", {})
for event, entry in want.items():
    kept = [e for e in hooks.get(event, []) if not any(h.get("command", "").startswith(guard) for h in e.get("hooks", []))]
    if action == "add":
        kept.append(entry)
    if kept:
        hooks[event] = kept
    else:
        hooks.pop(event, None)
if not hooks:
    cfg.pop("hooks")
with open(path, "w") as f:  # same file, so its permissions stay
    json.dump(cfg, f, indent=2)
    f.write("\n")
EOF
}

listed() {
  python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1])); sys.exit(sys.argv[2] not in c.get("env",{}).get("CLAUDE_CODE_PLUGIN_DIRS","").split(":"))' "$SETTINGS" "$MOD" 2>/dev/null
}

case "${1:-}" in
  on)
    for tool in uv ffplay pw-record; do command -v "$tool" >/dev/null || { echo "missing: $tool"; exit 1; }; done
    (cd "$ROOT" && uv sync --frozen --quiet)
    mkdir -p "$JHOME/run" "$JHOME/logs" && chmod 700 "$JHOME" "$JHOME/run"
    listed || plugin_dirs add
    mkdir -p "$(dirname "$LINK")" && ln -sfn "$ROOT/bin/jarvis" "$LINK"
    "$ROOT/bin/jarvis" instructions
    [ -f "$ROOT/.env.local" ] || echo "Next: write ELEVENLABS_API_KEY=... into $ROOT/.env.local yourself (never paste it into a chat)."
    echo "Jarvis is on. Restart Claude Code (or open a new session) to load it."
    ;;
  off)
    if listed; then plugin_dirs remove; fi
    "$ROOT/bin/jarvis" shutdown 2>/dev/null || true
    echo "Jarvis is off: the mod is unlisted and jarvisd stopped. Restart Claude Code to unload it."
    ;;
  uninstall)
    "$0" off
    [ -L "$LINK" ] && rm "$LINK"
    if [ -d "$JHOME" ]; then gio trash "$JHOME" 2>/dev/null || rm -rf "$JHOME"; fi
    echo "Uninstalled. The project folder $ROOT is untouched; delete it yourself if you like."
    ;;
  status)
    if listed; then echo "mod: listed in $SETTINGS"; else echo "mod: not listed"; fi
    [ -L "$LINK" ] && echo "cli: $LINK" || echo "cli: no link"
    "$ROOT/bin/jarvis" status || true
    ;;
  guard-on)
    chmod +x "$ROOT/hooks/guard.sh" "$ROOT/hooks/guard.py"
    guard_hooks add
    echo "Guard on: PreToolUse and UserPromptSubmit hooks added to $SETTINGS (backup beside it). New sessions use it."
    ;;
  guard-off)
    guard_hooks remove
    echo "Guard off: its hooks are removed from $SETTINGS (backup beside it)."
    ;;
  *)
    echo "usage: $0 on | off | uninstall | status | guard-on | guard-off"; exit 2 ;;
esac
