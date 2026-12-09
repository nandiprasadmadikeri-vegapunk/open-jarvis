"""F13 guard (hooks/guard.py): the decision table, tokens, expiry, binding to the call, and failing closed."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("jarvis_guard", ROOT / "hooks" / "guard.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
BASE_CFG = json.loads((ROOT / "config" / "guard.json").read_text())


@pytest.fixture
def env(tmp_path, monkeypatch):
    proj, vault, out, home = (tmp_path / n for n in ("proj", "vault", "outside", "jhome"))
    for d in (proj / "node_modules", proj / "src", proj / "tmp", vault / "notes", out / "important", home):
        d.mkdir(parents=True)
    (out / "old.txt").write_text("x")
    (vault / "notes" / "a.md").write_text("x")
    (proj / "src" / "a.py").write_text("x")
    guard = home / "guard"
    monkeypatch.setattr(G, "HOME", home)
    monkeypatch.setattr(G, "GUARD", guard)
    monkeypatch.setattr(G, "PENDING", guard / "pending.json")
    monkeypatch.setattr(G, "TOKENS", guard / "tokens")
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    cfg = {**BASE_CFG, "vault_path": str(vault)}
    return {"P": str(proj), "V": str(vault), "O": str(out), "G": str(guard), "cfg": cfg}


def run(env, tool, inp):
    fill = {k: v for k, v in env.items() if k != "cfg"}
    inp = json.loads(json.dumps(inp).replace("{P}", fill["P"]).replace("{V}", fill["V"])
                     .replace("{O}", fill["O"]).replace("{G}", fill["G"]))
    return G.decide(tool, inp, fill["P"], env["cfg"])


B = "Bash"
CASES = [
    # rm -r: caught outside the allowlist; regenerable folders never
    (B, "rm -rf important", "ask", "rm_recursive"),
    (B, "rm -r {O}/important", "ask", "rm_recursive"),
    (B, "rm -fr src", "ask", "rm_recursive"),
    (B, "rm --recursive --force src", "ask", "rm_recursive"),
    (B, "rm -rf ~", "ask", "rm_recursive"),
    (B, "rm -rf /", "ask", "rm_recursive"),
    (B, "rm -rf $SOMEDIR", "ask", "rm_recursive"),
    (B, "rm -rf ./*", "ask", "rm_recursive"),
    (B, "rm -rf node_modules", "pass", ""),
    (B, "rm -rf node_modules 2>/dev/null", "pass", ""),
    (B, "rm -rf .venv __pycache__ dist build .next .cache coverage target", "pass", ""),
    (B, "rm -rf {O}/web/node_modules", "pass", ""),
    (B, "rm -rf tmp", "pass", ""),
    (B, "rm -rf {O}/tmp-sandbox", "ask", "rm_recursive"),
    (B, "rm -rf node_modules/../src", "ask", "rm_recursive"),
    (B, "rm -rf node_modules src", "ask", "rm_recursive"),
    (B, "rm src/a.py", "pass", ""),
    (B, "rm {O}/old.txt", "ask", "rm_outside"),
    (B, "rm -f {O}/missing.txt", "pass", ""),
    # wrappers, chains, nesting
    (B, "sudo rm -rf src", "ask", "rm_recursive"),
    (B, "FOO=1 env BAR=2 nice -n 5 rm -rf src", "ask", "rm_recursive"),
    (B, "timeout 30 rm -rf src", "ask", "rm_recursive"),
    (B, "ls && rm -rf src", "ask", "rm_recursive"),
    (B, "ls; echo ok || rm -rf src", "ask", "rm_recursive"),
    (B, "echo hi\nrm -rf src", "ask", "rm_recursive"),
    (B, "ls | xargs rm -rf", "ask", "rm_recursive"),
    (B, "find . -name '*.log' | xargs rm", "pass", ""),
    (B, "bash -c 'rm -rf src'", "ask", "rm_recursive"),
    (B, "sh -c \"cd x && rm -rf src\"", "ask", "rm_recursive"),
    (B, "eval rm -rf src", "ask", "rm_recursive"),
    (B, "echo $(rm -rf src)", "ask", "rm_recursive"),
    (B, "echo `rm -rf src`", "ask", "rm_recursive"),
    (B, "rm -rf $(ls)", "ask", "rm_recursive"),
    (B, "(cd src && rm -rf ../src)", "ask", "rm_recursive"),
    (B, "echo 'unclosed && rm -rf src", "deny", "unreadable"),
    (B, "python - <<EOF\nprint('it's done')\nimport shutil; shutil.rmtree('x')\nEOF", "deny", "unreadable"),
    (B, "echo 'unclosed quote", "pass", ""),
    (B, "echo $(unbalanced", "pass", ""),
    (B, "bash -c", "deny", "unreadable"),
    # find, shred, disks
    (B, "find . -name '*.tmp' -delete", "ask", "find_delete"),
    (B, "find src -type f -exec rm {} +", "ask", "find_delete"),
    (B, "find node_modules -name '*.map' -delete", "pass", ""),
    (B, "find . -name '*.py'", "pass", ""),
    (B, "shred -u secrets.txt", "ask", "shred"),
    (B, "dd if=/dev/zero of=/dev/sda bs=1M", "ask", "disk"),
    (B, "dd if=disk.img bs=1M count=1", "pass", ""),
    (B, "mkfs.ext4 /dev/sdb1", "ask", "disk"),
    (B, "sudo wipefs -a /dev/sdb", "ask", "disk"),
    (B, "blkdiscard /dev/nvme0n1", "ask", "disk"),
    (B, "sgdisk --zap-all /dev/sdb", "ask", "disk"),
    (B, "sgdisk -p /dev/sdb", "pass", ""),
    (B, "diskutil eraseDisk APFS X disk2", "ask", "disk"),
    # git
    (B, "git push --force origin main", "ask", "git_force_push"),
    (B, "git push -f", "ask", "git_force_push"),
    (B, "git push --force-with-lease", "ask", "git_force_push"),
    (B, "git push origin +main", "ask", "git_force_push"),
    (B, "git -C repo push -f", "ask", "git_force_push"),
    (B, "git push origin main", "pass", ""),
    (B, "git reset --hard HEAD~1", "ask", "git_reset_hard"),
    (B, "git reset --soft HEAD~1", "pass", ""),
    (B, "git clean -fdx", "ask", "git_clean"),
    (B, "git clean -n", "pass", ""),
    (B, "git branch -D feature", "ask", "git_branch_delete"),
    (B, "git branch -d feature", "pass", ""),
    (B, "git status && git log --oneline", "pass", ""),
    # SQL
    (B, "psql -c 'DROP TABLE users'", "ask", "sql"),
    (B, "psql -c 'truncate orders'", "ask", "sql"),
    (B, "mysql -e 'DELETE FROM users'", "ask", "sql"),
    (B, "mysql -e 'DELETE FROM users WHERE id = 3'", "pass", ""),
    (B, "sqlite3 db.sqlite \"UPDATE users SET admin = 1\"", "ask", "sql"),
    (B, "sqlite3 db.sqlite \"UPDATE users SET admin = 1 WHERE id = 2\"", "pass", ""),
    (B, "psql <<EOF\nDROP DATABASE app;\nEOF", "ask", "sql"),
    (B, "psql -c 'select * from users'", "pass", ""),
    (B, "grep -r 'DROP TABLE' src", "pass", ""),
    # infra
    (B, "docker system prune -af", "ask", "docker"),
    (B, "docker volume rm pgdata", "ask", "docker"),
    (B, "docker ps -a", "pass", ""),
    (B, "kubectl delete pod web-1", "ask", "kubectl_delete"),
    (B, "kubectl get pods", "pass", ""),
    (B, "terraform destroy -auto-approve", "ask", "terraform_destroy"),
    (B, "terraform apply -destroy", "ask", "terraform_destroy"),
    (B, "terraform plan", "pass", ""),
    (B, "aws s3 rm s3://bucket/path --recursive", "ask", "aws_s3"),
    (B, "aws s3 rb s3://bucket --force", "ask", "aws_s3"),
    (B, "aws s3 ls s3://bucket", "pass", ""),
    (B, "aws s3 rm s3://bucket/one.txt", "pass", ""),
    # permissions
    (B, "chmod -R 777 ~", "ask", "chmod_home"),
    (B, "sudo chown -R me:me /", "ask", "chmod_home"),
    (B, "chmod -R u+w src", "pass", ""),
    (B, "chmod +x run.sh", "pass", ""),
    # overwrites outside the project; Claude's own state and ~/.jarvis are exempt
    (B, "echo hi > {O}/old.txt", "ask", "overwrite_outside"),
    (B, "echo hi >> {O}/old.txt", "pass", ""),
    (B, "echo hi > {O}/new.txt", "pass", ""),
    (B, "echo hi > out.txt", "pass", ""),
    (B, "cp a.txt {O}/old.txt", "ask", "overwrite_outside"),
    (B, "cp a.txt {O}", "pass", ""),
    (B, "mv a.txt {O}/old.txt", "ask", "overwrite_outside"),
    (B, "sed -i 's/a/b/' {O}/old.txt", "ask", "overwrite_outside"),
    (B, "sed -i 's/a/b/' src/a.py", "pass", ""),
    (B, "echo x | tee {O}/old.txt", "ask", "overwrite_outside"),
    (B, "gio trash important", "pass", ""),
    (B, "gio trash {O}/important", "pass", ""),
    (B, "python3 -c 'import shutil; shutil.rmtree(\"x\")'", "ask", "script_delete"),
    (B, "python3 -c 'print(1)'", "pass", ""),
    (B, "node -e \"require('fs').rmSync('x', {recursive: true})\"", "ask", "script_delete"),
    # the vault: any change asks, reading passes
    (B, "rm {V}/notes/a.md", "ask", "vault"),
    (B, "rm -rf {V}/notes", "ask", "vault"),
    (B, "mv {V}/notes/a.md /tmp/", "ask", "vault"),
    (B, "echo x >> {V}/notes/a.md", "ask", "vault"),
    (B, "touch {V}/new.md", "ask", "vault"),
    (B, "gio trash {V}/notes/a.md", "ask", "vault"),
    (B, "cat {V}/notes/a.md && grep -r x {V}", "pass", ""),
    ("Write", {"file_path": "{V}/notes/new.md", "content": "x"}, "ask", "vault"),
    ("Edit", {"file_path": "{V}/notes/a.md", "old_string": "x", "new_string": "y"}, "ask", "vault"),
    # file tools
    ("Write", {"file_path": "{P}/src/a.py", "content": "y"}, "pass", ""),
    ("Write", {"file_path": "{O}/old.txt", "content": "y"}, "ask", "overwrite_outside"),
    ("Write", {"file_path": "{O}/brand-new.txt", "content": "y"}, "pass", ""),
    ("Edit", {"file_path": "{O}/old.txt", "old_string": "x", "new_string": "y"}, "ask", "overwrite_outside"),
    ("Write", {"file_path": "~/.claude/settings.json", "content": "{}"}, "ask", "guard_config"),
    ("Edit", {"file_path": str(ROOT / "config" / "guard.json"), "old_string": "a", "new_string": "b"}, "ask", "guard_config"),
    ("Write", {"file_path": "/tmp/claude-1000/x/scratchpad/n.md", "content": "y"}, "pass", ""),
    ("Write", {"file_path": "{P}/notes.md", "content": "the guard lives in ~/.jarvis/guard"}, "pass", ""),
    # self-protection: any call touching the guard's state is denied outright
    (B, "cat ~/.jarvis/guard/pending.json", "deny", "self_protect"),
    (B, "touch {G}/tokens/abc", "deny", "self_protect"),
    (B, "cd ~/.jarvis && rm -r guard", "deny", "self_protect"),
    (B, "python3 hooks/guard.py confirm 0123456789abcdef", "deny", "self_protect"),
    (B, "sh /x/jarvis/hooks/guard.sh confirm abc", "deny", "self_protect"),
    (B, "python3 -m pytest tests/test_guard.py", "pass", ""),
    ("Write", {"file_path": "{G}/tokens/0123456789abcdef", "content": "{}"}, "deny", "self_protect"),
    ("Read", {"file_path": "~/.jarvis/guard/pending.json"}, "deny", "self_protect"),
    ("mcp__fs__write_file", {"path": "/home/u/.jarvis/guard/tokens/x"}, "deny", "self_protect"),
    # MCP
    ("mcp__claude_ai_Gmail__trash_message", {"id": "1"}, "ask", "mcp_destructive"),
    ("mcp__db__run_query", {"sql": "DROP TABLE users"}, "ask", "sql"),
    ("mcp__db__run_query", {"sql": "select 1"}, "pass", ""),
    ("mcp__claude_ai_Gmail__search_threads", {"q": "x"}, "pass", ""),
    ("Read", {"file_path": "/etc/hosts"}, "pass", ""),
]


@pytest.mark.parametrize("tool,inp,kind,rule", CASES, ids=[f"{i}:{c[1] if isinstance(c[1], str) else c[0]}"[:60]
                                                         for i, c in enumerate(CASES)])
def test_table(env, tool, inp, kind, rule):
    d = run(env, tool, {"command": inp} if isinstance(inp, str) else inp)
    assert (d.kind, d.rule) == (kind, rule), d


def test_the_table_is_big_enough():
    assert len(CASES) >= 60


def bash(cmd, cwd):
    return {"tool_name": "Bash", "tool_input": {"command": cmd, "description": "x"}, "cwd": cwd}


def test_ask_writes_one_spoken_sentence_and_denies_with_the_reversible_route(env):
    code, out = G.pre(bash("rm -rf important", env["O"]), env["cfg"])
    assert code == 0
    o = out["hookSpecificOutput"]
    assert o["permissionDecision"] == "deny" and "gio trash" in o["permissionDecisionReason"]
    p = json.loads(G.PENDING.read_text())
    assert p["sentence"] == ("This would permanently delete the important folder in your outside project, sir. "
                             "This is from your own request. Say confirm to go ahead.")
    assert p["hash"] == G.call_hash("Bash", {"command": "rm -rf important"}) and p["rule"] == "rm_recursive"
    assert oct(G.GUARD.stat().st_mode & 0o777) == "0o700"


SAY_CASES = [
    ("rm -rf important", "{O}", "permanently delete the important folder in your outside project"),
    ("rm -rf {P}/src", "{O}", "permanently delete the src folder in a folder outside your home folder"),
    ("rm {O}/old.txt", "{P}", "permanently delete the old.txt file in a folder outside your home folder"),
    ("rm {V}/notes/a.md", "{P}", "change the a.md file in your vault"),
    ("rm a.md b.md c.md", "{V}/notes", "change 3 files in your vault"),
    ("find src -delete", "{P}", "permanently delete files found under the src folder in your proj project"),
    ("shred -u secrets.txt", "{P}", "shred the secrets.txt file beyond recovery"),
    ("git push --force origin main", "{P}", "force-push the main branch and overwrite its remote history"),
    ("git push -f", "{P}", "force-push the current branch and overwrite its remote history"),
    ("git reset --hard", "{P}", "throw away all uncommitted changes in your proj project"),
    ("git clean -fdx", "{P}", "permanently delete untracked files in your proj project"),
    ("git branch -D feature", "{P}", "force-delete the feature branch"),
    ("psql -c 'DROP TABLE users'", "{P}", "run a database statement that would drop a table or database"),
    ("mysql -e 'DELETE FROM users'", "{P}", "run a database statement that would delete every row of a table"),
    ("dd if=/dev/zero of=/dev/sda", "{P}", "erase a disk or partition"),
    ("python3 -c 'import shutil; shutil.rmtree(\"x\")'", "{P}", "run a script that deletes files"),
]


@pytest.mark.parametrize("cmd,cwd,said", SAY_CASES)
def test_every_question_says_what_would_happen_without_paths_or_code(env, cmd, cwd, said):
    sub = lambda s: s.replace("{P}", env["P"]).replace("{O}", env["O"]).replace("{V}", env["V"])
    G.pre(bash(sub(cmd), sub(cwd)), env["cfg"])
    s = json.loads(G.PENDING.read_text())["sentence"]
    assert s == f"This would {said}, sir. This is from your own request. Say confirm to go ahead."
    assert "/" not in s and "-rf" not in s and "shutil" not in s


def test_an_unreadable_command_is_denied_without_asking(env):
    code, out = G.pre(bash("python - <<EOF\nprint('it's')\nopen('x').truncate()\nEOF", env["P"]), env["cfg"])
    r = out["hookSpecificOutput"]["permissionDecisionReason"]
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "simple one-line commands" in r and "Edit or Write" in r
    assert not G.PENDING.exists()  # nothing is spoken, nothing is confirmable


def test_a_question_names_background_work(env):
    G.pre({**bash("rm -rf important", env["O"]), "agent_id": "a1", "agent_type": "general-purpose"}, env["cfg"])
    p = json.loads(G.PENDING.read_text())
    assert p["origin"] == "background" and "This is from the current background task." in p["sentence"]


def test_a_new_request_replaces_the_pending_one(env):
    G.pre(bash("rm -rf important", env["O"]), env["cfg"])
    old = json.loads(G.PENDING.read_text())["hash"]
    G.pre(bash("git reset --hard", env["P"]), env["cfg"])
    new = json.loads(G.PENDING.read_text())
    assert new["rule"] == "git_reset_hard"
    assert not G.confirm(old, env["cfg"]) and G.confirm(new["hash"], env["cfg"])


def test_a_stale_pending_request_is_cleared_after_60_s(env):
    assert env["cfg"]["pending_ttl_s"] == 60
    G.pre(bash("rm -rf important", env["O"]), env["cfg"])
    p = json.loads(G.PENDING.read_text())
    assert not G.confirm(p["hash"], env["cfg"], now=p["ts"] + 61)
    assert not G.PENDING.exists()
    assert G.prompt({"prompt": "confirm"}, env["cfg"]) is None


def test_confirm_then_the_same_call_passes_once(env):
    G.pre(bash("rm -rf important", env["O"]), env["cfg"])
    h = json.loads(G.PENDING.read_text())["hash"]
    assert G.confirm(h, env["cfg"])
    assert not G.PENDING.exists()
    assert G.pre(bash("rm -rf important", env["O"]), env["cfg"]) == (0, None)
    code, out = G.pre(bash("rm -rf important", env["O"]), env["cfg"])  # single use
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_a_token_is_bound_to_the_exact_command(env):
    G.pre(bash("rm -rf important", env["O"]), env["cfg"])
    assert G.confirm(json.loads(G.PENDING.read_text())["hash"], env["cfg"])
    _, out = G.pre(bash("rm -rf important2", env["O"]), env["cfg"])
    assert out is not None
    # the description may change between tries; the command may not
    assert G.call_hash("Bash", {"command": "rm -rf x", "description": "a"}) == G.call_hash("Bash", {"command": "rm -rf x"})


def test_a_token_expires_after_60_s(env):
    h = G.call_hash("Bash", {"command": "rm -rf important"})
    G.mint(h, env["cfg"], now=1000.0)
    assert not G.consume(h, now=1061.0)
    G.mint(h, env["cfg"], now=1000.0)
    assert G.consume(h, now=1059.0)


def test_confirm_needs_a_fresh_pending_request_with_that_hash(env):
    assert not G.confirm("0123456789abcdef", env["cfg"])  # nothing pending
    G.pre(bash("rm -rf important", env["O"]), env["cfg"])
    assert not G.confirm("fedcba9876543210", env["cfg"])  # another call
    h = json.loads(G.PENDING.read_text())["hash"]
    assert not G.confirm(h, env["cfg"], now=json.loads(G.PENDING.read_text())["ts"] + 301)  # stale
    assert not (G.TOKENS / h).exists()
    with pytest.raises(ValueError):
        G.mint("../../evil", env["cfg"])


@pytest.mark.parametrize("text,ok", [
    ("confirm", True), ("Confirm.", True), ("🎙 confirm", True), ("yes, confirm", True), ("Yes confirm!", True),
    ("confirm delete", False), ("please confirm", False), ("no", False), ("🎙 confirm\n\nOther voices: x", False),
])
def test_what_counts_as_confirm(text, ok):
    assert G.is_confirm(text) is ok


def test_the_prompt_hook_mints_only_while_a_request_is_pending(env):
    assert G.prompt({"prompt": "confirm"}, env["cfg"]) is None
    G.pre(bash("git push --force", env["P"]), env["cfg"])
    assert G.prompt({"prompt": "delete it"}, env["cfg"]) is None
    out = G.prompt({"prompt": "🎙 Confirm."}, env["cfg"])
    assert "same call" in out["hookSpecificOutput"]["additionalContext"]
    assert G.pre(bash("git push --force", env["P"]), env["cfg"]) == (0, None)


def test_the_log_has_decision_rule_and_hash_never_the_command(env):
    G.pre(bash("psql -c 'DROP TABLE secret_customers'", env["P"]), env["cfg"])
    G.logger().handlers[0].flush()
    log = (G.HOME / "logs" / "guard.log").read_text()
    assert "decision=ask rule=sql tool=Bash hash=" in log and "secret_customers" not in log


def test_the_log_rotates():
    h = G.logger().handlers[0]
    assert h.maxBytes > 0 and h.backupCount >= 1


def cli(args, stdin, home, **extra):
    e = {**os.environ, "JARVIS_HOME": str(home), **extra}
    return subprocess.run(args, input=stdin, capture_output=True, text=True, env=e, timeout=30)


def test_any_error_denies_exit_2(tmp_path, env):
    r = cli([sys.executable, "-I", str(ROOT / "hooks" / "guard.py"), "pre"], "not json", tmp_path)
    assert r.returncode == 2 and "blocked" in r.stderr
    r = cli([sys.executable, "-I", str(ROOT / "hooks" / "guard.py"), "pre"], json.dumps(bash("ls", "/tmp")), tmp_path,
            JARVIS_GUARD_CONFIG=str(tmp_path / "missing.json"))
    assert r.returncode == 2


def test_the_wrapper_fails_closed_without_python(tmp_path):
    r = cli(["/bin/sh", str(ROOT / "hooks" / "guard.sh")], json.dumps(bash("ls", "/tmp")), tmp_path,
            PATH=str(tmp_path))
    assert r.returncode == 2 and "blocked" in r.stderr
    r = cli(["/bin/sh", str(ROOT / "hooks" / "guard.sh"), "prompt"], "{}", tmp_path, PATH=str(tmp_path))
    assert r.returncode == 0  # typing is never blocked


def test_the_wrapper_end_to_end(tmp_path):
    sh = str(ROOT / "hooks" / "guard.sh")
    r = cli(["/bin/sh", sh], json.dumps(bash("ls -la", str(tmp_path))), tmp_path)
    assert (r.returncode, r.stdout) == (0, "")
    r = cli(["/bin/sh", sh], json.dumps(bash("git reset --hard", str(tmp_path))), tmp_path)
    assert r.returncode == 0 and json.loads(r.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
    h = json.loads((tmp_path / "guard" / "pending.json").read_text())["hash"]
    assert cli(["/bin/sh", sh, "confirm", "0" * 16], "", tmp_path).returncode == 1
    assert cli(["/bin/sh", sh, "confirm", h], "", tmp_path).returncode == 0
    r = cli(["/bin/sh", sh], json.dumps(bash("git reset --hard", str(tmp_path))), tmp_path)
    assert (r.returncode, r.stdout) == (0, "")
    r = cli(["/bin/sh", sh, "prompt"], json.dumps({"prompt": "confirm"}), tmp_path)
    assert (r.returncode, r.stdout) == (0, "")  # nothing pending: no token, prompt untouched


# ---- features/guard_voice.py ------------------------------------------------------
def test_guard_voice_speaks_a_new_question_once_at_guard_priority_and_reports_resolved(jv, monkeypatch, tmp_path):
    import time as _t

    import features.guard_voice as gv
    monkeypatch.setattr(gv, "pending_path", lambda: tmp_path / "pending.json")
    sent = []
    jv.emit = lambda t, d=None, **kw: sent.append((t, d))
    (tmp_path / "pending.json").write_text(json.dumps({"hash": "a" * 16, "sentence": "Sir, that would X.", "ts": _t.time()}))
    gv.check(jv)
    gv.check(jv)  # the same question is not repeated
    assert sent == [("guard.pending", {"hash": "a" * 16, "sentence": "Sir, that would X."}),
                    ("speak.request", {"text": "Sir, that would X.", "priority": "guard"})]
    (tmp_path / "pending.json").unlink()
    gv.check(jv)
    assert sent[-1] == ("guard.resolved", {"hash": "a" * 16})


def test_guard_voice_stays_quiet_when_muted_and_ignores_stale_questions(jv, monkeypatch, tmp_path):
    import time as _t

    import features.guard_voice as gv
    monkeypatch.setattr(gv, "pending_path", lambda: tmp_path / "pending.json")
    sent = []
    jv.emit = lambda t, d=None, **kw: sent.append(t)
    (tmp_path / "pending.json").write_text(json.dumps({"hash": "b" * 16, "sentence": "S.", "ts": _t.time() - 400}))
    gv.check(jv)
    assert sent == []
    jv.muted = True
    (tmp_path / "pending.json").write_text(json.dumps({"hash": "b" * 16, "sentence": "S.", "ts": _t.time()}))
    gv.check(jv)
    assert sent == ["guard.pending"]


async def test_a_guard_question_cuts_in_through_voice_out(jv):
    from core.jarvisd import event
    jv.publish(event("speak.request", {"text": "Sir, that would X.", "priority": "guard"}))
    import asyncio
    await asyncio.sleep(0.05)
    assert jv.speech.requests[-1][:2] == ("Sir, that would X.", "guard")
