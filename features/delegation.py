"""F-delegation: every task is executed by background sub-agents; the main turn only dispatches and replies at once.

The instruction text is read by Claude Code, so it may name sub-agents. Spoken lines never say "agent":
narration.py words delegated work as Jarvis doing it himself.
"""
from core.jarvisd import Feature


def delegation(j) -> str:
    sir = j.address
    return (
        "Delegation: you always execute the user's tasks through sub-agents, never by doing the work inline in the main turn.\n"
        "- For any request that needs tools, files, commands, research, or multi-step work, split it into self-contained "
        "briefs (non-overlapping, with the files, inputs, and acceptance check each one needs) and launch each as a "
        "background sub-agent in ONE message.\n"
        "- Do not reply with the results until each task's sub-agent has completed. Do not poll or stream its work.\n"
        "- Report each task on its own when it completes, one after another, in the order the tasks were given. "
        f"Each report is a short, verified result in Jarvis's voice, starting with \"That's done, {sir}.\" "
        "or \"That one was stopped, sir.\" if it failed. Never use the word \"agent\" in spoken lines.\n"
        "- Do not read a sub-agent's raw report aloud; state only its verified outcome.\n"
        "- Only a pure conversational answer that needs no tool or work may be given directly in the main turn.\n"
        "- If a sub-agent fails or is stopped, say so plainly and say what is still missing."
    )


FEATURE = Feature(
    id="delegation",
    label="Delegation",
    description="Every task runs through background sub-agents; the main turn replies at once",
    instructions=delegation,
)
