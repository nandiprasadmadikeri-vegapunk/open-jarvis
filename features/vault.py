"""F10 Vault companion: answer questions about the user's notes from the files, and open the 3D notes map."""
import os
from pathlib import Path

from core.jarvisd import Feature
from vault.index import DEFAULT_VAULT

VAULT = Path(os.environ.get("VAULT_PATH") or DEFAULT_VAULT)

SYSTEM = (
    f"Vault: my notes vault is {VAULT} and it is strictly read-only: never write, edit, move or delete anything in it. "
    "When I ask about my notes, docs or vault, first run `jarvis vault-search \"<my question>\"` with Bash. It prints JSON "
    "with hits (path, heading, score) and a line1 field. Then Read the top files it names and answer only from them. "
    "Cite the vault-relative path of every note you used, for example (projects/x/PLAN.md). "
    "If the search returns no hits, say so plainly (line1 says it) and do not answer from memory. "
    "Never invent an answer or fill gaps from memory; use Grep and Glob only if I ask for an exact string. "
    "When I say \"open my vault\", \"show my notes map\" or similar, run `jarvis vault` with Bash and confirm briefly."
)


async def self_test(j):
    ok = VAULT.is_dir()
    return ok, f"vault at {VAULT}" if ok else f"vault folder missing: {VAULT}"


FEATURE = Feature(id="vault", label="Vault", description="Answer from the notes vault (read-only) and open its 3D map",
                  instructions=SYSTEM, self_test=self_test)
