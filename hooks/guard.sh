#!/bin/sh
# Jarvis F13 guard wrapper. `guard.sh [pre]` is the PreToolUse hook and FAILS CLOSED: no python3, a crash, or
# any exit other than 0 blocks the call (exit 2). `guard.sh prompt` (UserPromptSubmit) never blocks typing.
# `guard.sh confirm HASH` is the mod's HUD/voice confirm.
DIR=${0%/*}
MODE=${1:-pre}
PY=$(command -v python3 2>/dev/null)
if [ -z "$PY" ] || [ ! -f "$DIR/guard.py" ]; then
  case "$MODE" in
    prompt) exit 0 ;;
    confirm) echo "guard unavailable" >&2; exit 1 ;;
    *) echo "Jarvis guard unavailable (python3 or guard.py missing), so this call is blocked." >&2; exit 2 ;;
  esac
fi
"$PY" -I "$DIR/guard.py" "$@"
rc=$?
case "$MODE" in
  prompt) exit 0 ;;
  confirm) exit $rc ;;
  *) [ "$rc" -eq 0 ] && exit 0
     [ "$rc" -eq 2 ] || echo "Jarvis guard crashed (exit $rc), so this call is blocked." >&2
     exit 2 ;;
esac
