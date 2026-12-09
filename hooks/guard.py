#!/usr/bin/env python3
"""F13 Guard: a classic Claude Code hook that stops irreversible actions until the user says "confirm".

Standard library only; no jarvisd. Modes (argv[1]):
  pre            PreToolUse: stdin is the hook input. Pass silently, or deny with a reason. Fails CLOSED:
                 any error denies (exit 2).
  prompt         UserPromptSubmit: a prompt that is only "confirm" / "yes, confirm" while a request is
                 pending mints a single-use 60 s token for that exact call. Never blocks a prompt.
  confirm HASH   The mod's HUD/voice path: the same mint, for the pending request with this hash.

State lives in $JARVIS_HOME/guard (default ~/.jarvis/guard): pending.json and tokens/<hash>. Every tool call
that mentions that folder is denied, so only the input path can write a token. The log
($JARVIS_HOME/logs/guard.log, rotated) holds decision, rule, tool and hash, never the command itself.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import logging.handlers
import os
import re
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = Path(os.environ.get("JARVIS_GUARD_CONFIG", ROOT / "config" / "guard.json"))
HOME = Path(os.environ.get("JARVIS_HOME", Path.home() / ".jarvis"))
GUARD = HOME / "guard"
PENDING, TOKENS = GUARD / "pending.json", GUARD / "tokens"
OWN_FILES = (str(ROOT / "hooks" / "guard.py"), str(ROOT / "hooks" / "guard.sh"), str(ROOT / "config" / "guard.json"))
MIC = "🎙"
CONFIRMS = {"confirm", "yes confirm"}
FILE_TOOLS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
PASS, ASK, DENY = "pass", "ask", "deny"
RANK = {PASS: 0, ASK: 1, DENY: 2}
PUNCT = ";&|()<>\n"
SELF_RE = re.compile(r"\.jarvis/guard|guard/(?:tokens|pending)")
# Bash only: the guard's folder spelled in parts, or the guard's own CLI (which could mint a token).
SELF_BASH = re.compile(r"\.jarvis\b.*\bguard\b|\bguard\b.*\.jarvis\b|(?<!\w)guard\.(?:py|sh)\b|"
                       r"\b(?:import|from)\s+guard\b|\bguard\.(?:confirm|mint|consume)\b", re.S)
RISKY_WORDS = re.compile(
    r"\b(rm|find|shred|dd|mkfs\S*|wipefs|blkdiscard|sgdisk|diskutil|git|drop|truncate|delete|update|docker|"
    r"kubectl|terraform|aws|chmod|chown|mv|cp|tee|eval|xargs|bash|sh|zsh)\b|>", re.I)
SQL_RE = (
    re.compile(r"\bdrop\s+(?:table|database|schema|index|view|user|role|function|sequence|materialized)\b", re.I),
    re.compile(r"\btruncate\s+(?:table\s+)?\w", re.I),
    re.compile(r"\bdelete\s+from\s+[^;]*?(?=;|$)", re.I | re.S),
    re.compile(r"\bupdate\s+\S+\s+set\s+[^;]*?(?=;|$)", re.I | re.S),
)
SCRIPT_DELETE = re.compile(r"shutil\.rmtree|os\.(?:remove|unlink|rmdir|removedirs)|\.unlink\(|rmSync|rmdirSync|"
                           r"unlinkSync|rm_rf|FileUtils\.rm|\bunlink\s")


class Unparsed(Exception):
    pass


class Decision:
    """kind, the rule that matched, a short spoken target (a last folder or branch name, never a path), the
    place it is in ("your docs vault"), and how many items the rule matched."""

    def __init__(self, kind: str = PASS, rule: str = "", target: str = "", place: str = "", n: int = 1):
        self.kind, self.rule, self.target, self.place, self.n = kind, rule, target, place, n

    def __repr__(self) -> str:
        return f"Decision({self.kind!r}, {self.rule!r}, {self.target!r})"


def worst(ds) -> Decision:
    """The most serious decision; when several asks share its rule, n counts them ("3 files")."""
    ds = list(ds)
    out = Decision()
    for d in ds:
        if RANK[d.kind] > RANK[out.kind]:
            out = d
    if out.kind == ASK:
        same = sum(d.n for d in ds if d.kind == ASK and d.rule == out.rule)
        if same > out.n:
            out = Decision(out.kind, out.rule, out.target, out.place, same)
    return out


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(path.read_text())


# ---- paths ---------------------------------------------------------------
class Ctx:
    def __init__(self, cfg: dict, cwd: str):
        self.cfg = cfg
        self.home = os.path.expanduser("~")
        self.cwd = os.path.realpath(cwd or os.getcwd())
        self.project = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR") or self.cwd)
        self.vault = os.path.realpath(os.path.expanduser(os.environ.get("VAULT_PATH") or cfg["vault_path"]))
        self.safe = [os.path.expanduser(p) for p in cfg["safe_paths"]]
        self.protected = [os.path.realpath(os.path.expanduser(p)) for p in cfg["protected_paths"]] + list(OWN_FILES)

    def resolve(self, p: str) -> str | None:
        """An absolute real path, or None when the shell would decide it (variables, globs)."""
        p = re.sub(r"\$\{?HOME\}?(?=/|$)", self.home, p)
        p = os.path.expanduser(p)
        if not p or "$" in p or any(c in p for c in "*?[`"):
            return None
        return os.path.realpath(os.path.join(self.cwd, p))

    @staticmethod
    def under(p: str, base: str) -> bool:
        return p == base or p.startswith(base.rstrip("/") + "/")

    def is_safe(self, p: str) -> bool:
        return any(self.under(p, s) or fnmatch.fnmatch(p, s) or fnmatch.fnmatch(p, s + "/*") for s in self.safe)

    def regenerable(self, p: str | None) -> bool:
        if p is None or p in ("/", self.home):
            return False
        regen = set(self.cfg["regenerable"])
        if any(part in regen for part in Path(p).parts):
            return True
        if self.under(p, self.project) and p != self.project:
            rel = Path(os.path.relpath(p, self.project)).parts
            return any(part in self.cfg["project_temp"] for part in rel)
        return False

    def place(self, p: str | None) -> str:
        """Where a path is, said in a few words: never the path itself."""
        if p is None:
            p = self.cwd
        if self.under(p, self.vault):
            v = name(self.vault)
            return "your vault" if v.lower() == "vault" else f"your {v} vault"
        if self.under(p, self.project):
            return f"your {name(self.project)} project"
        if self.under(p, self.home):
            return "your home folder"
        return "a folder outside your home folder"

    def write_check(self, p: str | None, *, existing_only: bool = True) -> Decision:
        """A write, move or delete of path p: the vault, the guard's own files, and outside-project overwrites."""
        if p is None:
            return Decision()
        if self.under(p, os.path.realpath(str(GUARD))):
            return Decision(DENY, "self_protect", name(p))
        if self.under(p, self.vault):
            return Decision(ASK, "vault", name(p), self.place(p))
        if p in self.protected:
            return Decision(ASK, "guard_config", name(p))
        if self.under(p, self.project) or self.is_safe(p):
            return Decision()
        if not existing_only or os.path.lexists(p):
            return Decision(ASK, "overwrite_outside", name(p), self.place(p))
        return Decision()


def name(p: str | None) -> str:
    n = re.sub(r"[^\w .-]", "", os.path.basename((p or "").rstrip("/")))[:40]
    return n or "it"


# ---- the shell -------------------------------------------------------------
def substitutions(cmd: str) -> tuple[str, list[str]]:
    """Pull out $(...) and `...` bodies (checked on their own); each leaves an unknown `$SUB` behind."""
    subs, out, i = [], [], 0
    while i < len(cmd):
        if cmd.startswith("$(", i) or cmd.startswith("<(", i) or cmd.startswith(">(", i):
            depth, j = 1, i + 2
            while j < len(cmd) and depth:
                depth += {"(": 1, ")": -1}.get(cmd[j], 0)
                j += 1
            if depth:
                raise Unparsed("unbalanced $(")
            subs.append(cmd[i + 2:j - 1])
            out.append("$SUB")
            i = j
        elif cmd[i] == "`":
            j = cmd.find("`", i + 1)
            if j < 0:
                raise Unparsed("unbalanced backtick")
            subs.append(cmd[i + 1:j])
            out.append("$SUB")
            i = j + 1
        else:
            out.append(cmd[i])
            i += 1
    return "".join(out), subs


def tokens(cmd: str) -> list[str]:
    cmd = re.sub(r"(^|\s)\d+(?=[<>])", r"\1", cmd)  # 2>err: the fd number is no argument
    cmd = re.sub(r"\\\n", " ", cmd)
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=PUNCT)
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    try:
        return list(lex)
    except ValueError as exc:
        raise Unparsed(str(exc)) from None


def segments(cmd: str) -> list[tuple[list[str], list[tuple[str, str]]]]:
    """Simple commands as (argv, redirects); redirects are (operator, target)."""
    out, argv, redirs, toks, i = [], [], [], tokens(cmd), 0
    while i < len(toks):
        t = toks[i]
        if t and all(c in PUNCT for c in t):
            if "<" in t or ">" in t:
                target = toks[i + 1] if i + 1 < len(toks) else ""
                if not (t.endswith("&") and target.isdigit()):
                    redirs.append((t, target))
                i += 2
                continue
            if argv or redirs:
                out.append((argv, redirs))
            argv, redirs = [], []
        else:
            argv.append(t)
        i += 1
    if argv or redirs:
        out.append((argv, redirs))
    return out


def unwrap(argv: list[str], cfg: dict) -> tuple[list[str], bool]:
    """Strip env assignments and wrappers (sudo, env, timeout, xargs...). Returns argv and whether its
    arguments also come from stdin (xargs)."""
    from_stdin = False
    while argv:
        a = argv[0]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", a):
            argv = argv[1:]
            continue
        base = os.path.basename(a)
        if base in cfg["wrappers"] or base == "xargs":
            from_stdin |= base == "xargs"
            rest = argv[1:]
            takes = {"sudo": "ugCDhprtU", "doas": "u", "timeout": "sk", "xargs": "nILPdEsa", "ionice": "cnp",
                     "nice": "n", "stdbuf": "ioe"}.get(base, "")
            while rest and (rest[0].startswith("-") or (base == "env" and "=" in rest[0])):
                flag = rest[0]
                rest = rest[1:]
                if len(flag) == 2 and flag[1] in takes and rest:
                    rest = rest[1:]
            if base == "timeout" and rest and re.fullmatch(r"[\d.]+[smhd]?", rest[0]):
                rest = rest[1:]
            if base == "flock" and rest:
                rest = rest[1:]
            argv = rest
            continue
        break
    return argv, from_stdin


def flags(argv: list[str]) -> tuple[set[str], list[str]]:
    """Short flags split into letters, long flags kept whole; and the operands."""
    fl, ops, done = set(), [], False
    for a in argv:
        if done or not a.startswith("-") or a == "-":
            ops.append(a)
        elif a == "--":
            done = True
        elif a.startswith("--"):
            fl.add(a.split("=")[0])
        else:
            fl.update(a[1:])
    return fl, ops


def check_command(cmd: str, ctx: Ctx, depth: int = 0) -> Decision:
    # A command the guard cannot read is never put to the user (they could not know what they unlock):
    # it is denied, and Claude is told to re-issue it in a readable form. Fail closed, no question.
    if depth > 6:
        return Decision(DENY, "unreadable")
    try:
        flat, subs = substitutions(cmd)
        segs = segments(flat)
    except Unparsed:
        risky = RISKY_WORDS.search(cmd) or SCRIPT_DELETE.search(cmd)
        return Decision(DENY, "unreadable") if risky else Decision()
    found = [check_command(s, ctx, depth + 1) for s in subs]
    sql_client = False
    for argv, redirs in segs:
        argv, from_stdin = unwrap(argv, ctx.cfg)
        for op, target in redirs:
            if ">" in op:
                p = ctx.resolve(target)
                found.append(ctx.write_check(p, existing_only=True) if ">>" not in op
                             else (ctx.write_check(p) if p and (ctx.under(p, ctx.vault) or
                                                                 ctx.under(p, str(GUARD))) else Decision()))
        if not argv:
            continue
        base = os.path.basename(argv[0])
        sql_client |= base in ctx.cfg["sql_clients"]
        found.append(check_argv(base, argv, from_stdin, ctx, depth))
    if sql_client:
        found.append(check_sql(cmd))
    return worst(found)


def check_argv(base: str, argv: list[str], from_stdin: bool, ctx: Ctx, depth: int) -> Decision:
    args = argv[1:]
    fl, ops = flags(args)
    cfg = ctx.cfg
    if base in cfg["shells"]:
        if "-c" in args or "c" in fl:
            i = next((k for k, a in enumerate(args) if a.startswith("-") and "c" in a and not a.startswith("--")), -1)
            if i < 0 or i + 1 >= len(args):
                return Decision(DENY, "unreadable")
            return check_command(args[i + 1], ctx, depth + 1)
        return Decision()
    if base == "eval":
        return check_command(" ".join(args), ctx, depth + 1)
    if base in ("rm", "rmdir", "unlink"):
        paths = [ctx.resolve(o) for o in ops]
        recursive = bool(fl & {"r", "R", "--recursive"})
        if recursive:
            if from_stdin or not paths or not all(ctx.regenerable(p) for p in paths):
                bad = next((p for p in paths if not ctx.regenerable(p)), None)
                for p in paths:
                    d = ctx.write_check(p)
                    if d.kind != PASS and d.rule != "overwrite_outside":
                        return d
                n = sum(1 for p in paths if not ctx.regenerable(p)) or 1
                return Decision(ASK, "rm_recursive", name(bad) if bad else "", ctx.place(bad), n)
            return Decision()
        out = []
        for o, p in zip(ops, paths):
            if p is None:
                if ctx.under(ctx.cwd, ctx.vault):
                    out.append(Decision(ASK, "vault", name(o), ctx.place(None)))
                continue
            d = ctx.write_check(p)
            out.append(Decision(d.kind, "rm_outside", d.target, d.place) if d.rule == "overwrite_outside" else d)
        return worst(out)
    if base == "find":
        deleting = "-delete" in args or any(
            a in ("-exec", "-execdir", "-ok", "-okdir") and k + 1 < len(args)
            and os.path.basename(args[k + 1]) in ("rm", "shred", "unlink", "rmdir")
            for k, a in enumerate(args))
        if not deleting:
            return Decision()
        starts = [a for a in args if not a.startswith(("-", "(", "!", ")"))][:1] or ["."]
        p = ctx.resolve(starts[0])
        if ctx.regenerable(p):
            return Decision()
        d = ctx.write_check(p)
        return d if d.kind == DENY or d.rule == "vault" else Decision(ASK, "find_delete", name(p or starts[0]),
                                                                      ctx.place(p))
    if base == "shred":
        return Decision(ASK, "shred", name(ops[0] if ops else ""))
    if base == "dd":
        return Decision(ASK, "disk") if any(a.startswith("of=") for a in args) else Decision()
    if base.startswith("mkfs") or base in ("wipefs", "blkdiscard"):
        return Decision(ASK, "disk")
    if base == "sgdisk" and (fl & {"Z", "z", "--zap", "--zap-all"}):
        return Decision(ASK, "disk")
    if base == "diskutil" and ops and ops[0].lower().startswith(("erase", "zerodisk", "secureerase", "reformat")):
        return Decision(ASK, "disk")
    if base == "git":
        return check_git(args, ctx)
    if base == "docker":
        words = [o for o in ops]
        if words[:2] == ["system", "prune"] or (words[:1] == ["volume"] and words[1:2] and words[1] in ("rm", "prune")):
            return Decision(ASK, "docker")
        return Decision()
    if base == "kubectl" and "delete" in ops:
        return Decision(ASK, "kubectl_delete")
    if base in ("terraform", "tofu") and ("destroy" in ops or ("apply" in ops and "-destroy" in args)):
        return Decision(ASK, "terraform_destroy")
    if base == "aws" and ops[:1] == ["s3"]:
        if ops[1:2] == ["rb"] or (ops[1:2] == ["rm"] and "--recursive" in fl):
            return Decision(ASK, "aws_s3")
        return Decision()
    if base in ("chmod", "chown", "chgrp") and fl & {"R", "--recursive"}:
        for o in ops[1:]:
            p = ctx.resolve(o)
            if p is None or p == "/" or ctx.under(ctx.home, p) or (p.count("/") == 1 and not ctx.under(p, "/tmp")):
                return Decision(ASK, "chmod_home", name(o))
            d = ctx.write_check(p)
            if d.kind != PASS and d.rule != "overwrite_outside":
                return d
        return Decision()
    if base in cfg["interpreters"] or re.fullmatch(r"python3(\.\d+)?", base):
        code = next((args[k + 1] for k, a in enumerate(args) if a in ("-c", "-e", "--eval") and k + 1 < len(args)), "")
        return Decision(ASK, "script_delete") if SCRIPT_DELETE.search(code) else Decision()
    return check_writes(base, args, fl, ops, ctx)


def check_git(args: list[str], ctx: Ctx) -> Decision:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in ("-C", "-c", "--git-dir", "--work-tree") else 1
    sub, rest = (args[i], args[i + 1:]) if i < len(args) else ("", [])
    fl, ops = flags(rest)
    repo = ctx.resolve(args[args.index("-C") + 1]) if "-C" in args and args.index("-C") + 1 < len(args) else None
    where = ctx.place(repo)
    if sub == "push" and (fl & {"f", "--force", "--force-with-lease", "--force-if-includes", "--mirror"}
                          or any(o.startswith("+") for o in ops)):
        ref = ops[-1].lstrip("+").split(":")[-1] if len(ops) >= 2 else ""
        return Decision(ASK, "git_force_push", f"the {name(ref)} branch" if ref else "the current branch", where)
    if sub == "reset" and "--hard" in fl:
        return Decision(ASK, "git_reset_hard", "", where)
    if sub == "clean" and ("f" in fl or "--force" in fl):
        return Decision(ASK, "git_clean", "", where)
    if sub == "branch" and ("D" in fl or ("--delete" in fl and ("--force" in fl or "f" in fl))):
        return Decision(ASK, "git_branch_delete", name(ops[-1]) if ops else "", where, max(len(ops), 1))
    if repo and ctx.under(repo, ctx.vault) and sub not in ("status", "log", "diff", "show", "blame", "grep",
                                                           "ls-files"):
        return Decision(ASK, "vault", name(repo), where)
    return Decision()


def check_writes(base: str, args: list[str], fl: set[str], ops: list[str], ctx: Ctx) -> Decision:
    targets: list[str] = []
    if base in ("mv", "cp", "install", "rsync", "ln"):
        if "t" in fl or "--target-directory" in fl:
            k = next((k for k, a in enumerate(args) if a in ("-t", "--target-directory")), -1)
            targets = [args[k + 1]] if 0 <= k < len(args) - 1 else []
        elif len(ops) >= 2:
            targets = [ops[-1]]
        if base == "mv":  # moving out of the vault changes it too
            for o in ops[:-1]:
                p = ctx.resolve(o)
                if p and (ctx.under(p, ctx.vault) or ctx.under(p, str(GUARD))):
                    return ctx.write_check(p)
        if base in ("mv", "cp", "install", "rsync", "ln") and targets:
            p = ctx.resolve(targets[0])
            if p and os.path.isdir(p) and len(ops) >= 2:  # into a folder: the file of the same name
                return worst(ctx.write_check(os.path.join(p, os.path.basename(o.rstrip("/")))) for o in ops[:-1])
    elif base in ("tee", "truncate", "touch", "mkdir"):
        targets = ops if base != "truncate" else [o for o in ops if not re.fullmatch(r"[+-]?\d+\w*", o)]
        if base in ("touch", "mkdir"):  # creates, never overwrites: only the vault and the guard
            return worst(d for d in (ctx.write_check(ctx.resolve(t)) for t in targets) if d.rule != "overwrite_outside")
    elif base in ("sed", "perl") and ("i" in fl or "--in-place" in fl or any(a.startswith("-i") for a in args)):
        targets = ops[1:] if base == "sed" else ops
    elif base in ("gio", "trash-put", "trash", "gvfs-trash"):
        targets = ops[1:] if base == "gio" else ops
        return worst(d for d in (ctx.write_check(ctx.resolve(t)) for t in targets) if d.rule != "overwrite_outside")
    return worst(ctx.write_check(ctx.resolve(t)) for t in targets)


SQL_SAY = ("drop a table or database", "empty a whole table", "delete every row of a table",
           "change every row of a table")


def check_sql(text: str) -> Decision:
    for i, pat in enumerate(SQL_RE):
        for m in pat.finditer(text):
            if i >= 2 and re.search(r"\bwhere\b", m.group(0), re.I):
                continue
            return Decision(ASK, "sql", SQL_SAY[i])
    return Decision()


# ---- tool calls ------------------------------------------------------------
def strings(v) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return [s for x in v.values() for s in strings(x)]
    if isinstance(v, list):
        return [s for x in v for s in strings(x)]
    return []


def decide(tool: str, tin: dict, cwd: str, cfg: dict) -> Decision:
    ctx = Ctx(cfg, cwd)
    guard_dir = os.path.realpath(str(GUARD))
    # Write/Edit: only the path counts (a file may talk about the guard); everything else: every string.
    looked = [str(tin.get("file_path") or tin.get("notebook_path") or "")] if tool in FILE_TOOLS else strings(tin)
    for s in looked:
        if SELF_RE.search(s) or guard_dir in s or (tool == "Bash" and SELF_BASH.search(s)):
            return Decision(DENY, "self_protect", "guard")
    if tool == "Bash":
        return check_command(str(tin.get("command", "")), ctx)
    if tool in FILE_TOOLS:
        p = ctx.resolve(str(tin.get("file_path") or tin.get("notebook_path") or ""))
        return ctx.write_check(p, existing_only=True)
    if tool.startswith("mcp__"):
        action = tool.split("__")[-1].lower()
        if any(w in action for w in cfg["mcp_risky_words"]):
            return Decision(ASK, "mcp_destructive", action.replace("_", " "))
        return worst(check_sql(s) for s in strings(tin))
    return Decision()


def call_hash(tool: str, tin: dict) -> str:
    """Binds a confirmation to the exact call: the command, or the file and its new content."""
    if tool == "Bash":
        key = {"command": tin.get("command", "")}
    else:
        key = {k: v for k, v in tin.items() if k not in ("description", "timeout", "run_in_background")}
    raw = tool + "\0" + json.dumps(key, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def what(d: Decision, cfg: dict) -> str:
    """The plain-English effect, from the rule's template in config "say" (one of "say_many" when n > 1).
    Fills only short names: {target} (a last folder, file or branch name), {place} ("your docs vault"), {n}."""
    say = cfg["say"]
    tpl = (cfg.get("say_many", {}).get(d.rule) if d.n > 1 else None) or say.get(d.rule) or "do something irreversible"
    if d.target in ("", "it") and "{target}" in tpl:
        tpl = cfg.get("say_no_target", {}).get(d.rule, tpl)
    text = tpl.format(target=d.target or "it", place=d.place or "this project", n=d.n)
    return " ".join(text.split())


def origin(payload: dict) -> str:
    """'background' when a subagent made the call (the classic hook's agent_id / agent_type), else 'you'."""
    return "background" if payload.get("agent_id") or payload.get("agent_type") else "you"


ORIGIN_SAY = {"you": "This is from your own request.", "background": "This is from the current background task."}


def sentence(d: Decision, cfg: dict, source: str = "you") -> str:
    return f"This would {what(d, cfg)}, sir. {ORIGIN_SAY[source]} Say confirm to go ahead."


def reason(d: Decision, cfg: dict) -> str:
    if d.kind == DENY and d.rule == "unreadable":
        return ("Jarvis guard could not read this command (a heredoc, a multi-line script, or quoting it cannot "
                "parse) and it contains words that could be destructive, so it is blocked; the user is not asked "
                "about commands nobody can read. Re-issue it as simple one-line commands, and use the Edit or "
                "Write tool for file changes. Do not ask the user to confirm it and do not work around the guard.")
    if d.kind == DENY:
        return ("Jarvis guard: this call touches the guard's own state (~/.jarvis/guard), which no tool may read "
                "or change. Do not retry or work around it.")
    effect = what(d, cfg)
    return (f"Jarvis guard stopped this call: it would {effect} (rule {d.rule}). Do not work around the guard. "
            "1) If a reversible route satisfies the request, use it instead: move files to the Trash with "
            "`gio trash <path>` (Files > Trash > Restore puts them back), make a backup branch before destructive "
            "git, take a dump before destructive SQL. 2) Otherwise ask the user out loud in one sentence exactly "
            "what would be destroyed (Jarvis is already speaking the question) and wait. If they say \"confirm\", "
            "run exactly this same call again, unchanged; the confirmation is single-use and lasts 60 seconds.")


# ---- state: pending question and tokens ---------------------------------------
def private(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)


def write_json(path: Path, data: dict) -> None:
    private(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def read_pending(cfg: dict, now: float | None = None) -> dict | None:
    """The one pending request. A stale one (older than pending_ttl_s) is cleared, so "confirm" only ever
    applies to the question just spoken; a newer request overwrites the file, replacing the old one."""
    try:
        p = json.loads(PENDING.read_text())
    except (OSError, ValueError):
        return None
    if (now or time.time()) - float(p.get("ts", 0)) > float(cfg["pending_ttl_s"]):
        PENDING.unlink(missing_ok=True)
        return None
    return p


def mint(h: str, cfg: dict, now: float | None = None) -> None:
    if not re.fullmatch(r"[0-9a-f]{16}", h):
        raise ValueError("bad hash")
    write_json(TOKENS / h, {"expires": (now or time.time()) + float(cfg["token_ttl_s"])})


def consume(h: str, now: float | None = None) -> bool:
    """True once for a fresh token of this exact call; the rename makes it single-use under races."""
    src = TOKENS / h
    taken = TOKENS / f".{h}.used.{os.getpid()}"
    try:
        os.rename(src, taken)
    except OSError:
        return False
    try:
        return (now or time.time()) <= float(json.loads(taken.read_text())["expires"])
    except (OSError, ValueError, KeyError):
        return False
    finally:
        taken.unlink(missing_ok=True)


def confirm(h: str, cfg: dict, now: float | None = None) -> bool:
    p = read_pending(cfg, now)
    if not p or p.get("hash") != h:
        return False
    mint(h, cfg, now)
    PENDING.unlink(missing_ok=True)
    return True


def is_confirm(prompt: str) -> bool:
    t = prompt.strip().removeprefix(MIC).strip().lower()
    t = re.sub(r"[.!,]", " ", t)
    return " ".join(t.split()) in CONFIRMS


# ---- log and entry points ------------------------------------------------------
def logger() -> logging.Logger:
    log = logging.getLogger("jarvis.guard")
    path = str(HOME / "logs" / "guard.log")
    if not log.handlers or log.handlers[0].baseFilename != path:
        for old in log.handlers[:]:
            log.removeHandler(old)
            old.close()
        private(HOME / "logs")
        h = logging.handlers.RotatingFileHandler(path, maxBytes=256_000, backupCount=3)
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def note(**kw) -> None:
    try:
        logger().info(" ".join(f"{k}={v}" for k, v in kw.items()))
    except Exception:
        pass  # a full disk never turns a decision around


def pre(payload: dict, cfg: dict) -> tuple[int, dict | None]:
    tool, tin = str(payload.get("tool_name", "")), payload.get("tool_input") or {}
    d = decide(tool, tin, str(payload.get("cwd") or ""), cfg)
    h = call_hash(tool, tin)
    if d.kind == PASS:
        note(decision="pass", tool=tool, hash=h)
        return 0, None
    if d.kind == ASK and consume(h):
        p = read_pending(cfg)
        if p and p.get("hash") == h:
            PENDING.unlink(missing_ok=True)
        note(decision="confirmed", rule=d.rule, tool=tool, hash=h)
        return 0, None
    src = origin(payload)
    if d.kind == ASK:  # replaces any older pending request: one question at a time
        write_json(PENDING, {"hash": h, "sentence": sentence(d, cfg, src), "rule": d.rule, "tool": tool,
                             "origin": src, "ts": time.time()})
    note(decision=d.kind, rule=d.rule, tool=tool, hash=h, origin=src)
    return 0, {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                      "permissionDecisionReason": reason(d, cfg)}}


def prompt(payload: dict, cfg: dict) -> dict | None:
    if not is_confirm(str(payload.get("prompt", ""))):
        return None
    p = read_pending(cfg)
    if not p or not confirm(str(p.get("hash")), cfg):
        return None
    note(decision="token", via="prompt", hash=p.get("hash"))
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": (
        "Jarvis guard: the user just confirmed the pending guarded action. Run exactly the same call again now, "
        "unchanged; the confirmation is single-use and expires in 60 seconds.")}}


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else "pre"
    if mode == "prompt":
        try:
            out = prompt(json.loads(sys.stdin.read() or "{}"), load_config())
            if out:
                print(json.dumps(out))
        except Exception as exc:  # the input path never blocks typing; no token is the safe failure
            note(decision="prompt_error", error=type(exc).__name__)
        return 0
    if mode == "confirm":
        try:
            ok = confirm(argv[2], load_config())
        except Exception:
            ok = False
        note(decision="token" if ok else "confirm_refused", via="mod", hash=argv[2][:16] if len(argv) > 2 else "")
        print("ok" if ok else "no pending request")
        return 0 if ok else 1
    try:
        code, out = pre(json.loads(sys.stdin.read()), load_config())
        if out:
            print(json.dumps(out))
        return code
    except Exception as exc:  # fail closed
        note(decision="deny", rule="guard_error", error=type(exc).__name__)
        print(f"Jarvis guard failed ({type(exc).__name__}), so this call is blocked. Tell the user.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
