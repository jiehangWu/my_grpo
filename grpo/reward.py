"""Rewards for GRPO: execute the model's command in a throwaway Docker container.

This mirrors what Harbor does for a trial, minus the multi-turn agent loop:
fresh container -> setup -> agent's command -> verifier -> reward 1/0.
"""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

IMAGE = "ubuntu:24.04"
SANDBOX_FLAGS = ["--network", "none", "--memory", "256m", "--pids-limit", "128", "--cpus", "1"]

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:bash|sh|shell)?\s*\n?(.*?)```", re.S)


def _text(completion) -> str:
    """TRL passes conversational completions as [{'role': 'assistant', 'content': ...}]."""
    if isinstance(completion, list):
        completion = completion[-1]["content"]
    return _THINK.sub("", completion).strip()


def extract_command(completion) -> str:
    """Be lenient: if the model wrapped the command in a code fence, take what's inside."""
    text = _text(completion)
    m = _FENCE.search(text)
    return (m.group(1) if m else text).strip()


def run_in_sandbox(setup: str, command: str, check: str, timeout: int = 5) -> bool:
    """Fresh container: mkdir /work, run setup, run the model's command, run the check."""
    script = (
        "mkdir -p /work && cd /work && "
        f"{{ {setup or 'true'} ; }} >/dev/null 2>&1; "
        f'timeout {timeout} bash -c "$AGENT_CMD" >/dev/null 2>&1; '
        f"{check}"
    )
    try:
        p = subprocess.run(
            ["docker", "run", "--rm", *SANDBOX_FLAGS, "-e", f"AGENT_CMD={command}",
             IMAGE, "bash", "-c", script],
            capture_output=True, timeout=timeout + 20,
        )
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return False


# ---- reward functions (TRL signature: prompts, completions, **dataset_columns) ----

def execution_reward(prompts, completions, setup, check, **kwargs) -> list[float]:
    """1.0 if the command makes the verifier pass, else 0.0. Runs completions in parallel."""
    cmds = [extract_command(c) for c in completions]
    with ThreadPoolExecutor(max_workers=8) as pool:
        ok = list(pool.map(run_in_sandbox, setup, cmds, check))
    return [1.0 if o else 0.0 for o in ok]


def format_reward(prompts, completions, **kwargs) -> list[float]:
    """1.0 for a bare one-line command: no prose, no code fences, no literal '\\n' escapes.

    This targets exactly the habits that broke the Harbor trial earlier
    (a double-escaped newline that never pressed Enter).
    """
    scores = []
    for c in completions:
        t = _text(c)
        bad = ("```" in t) or ("\n" in t) or ("\\n" in t and "printf" not in t and "echo -e" not in t) \
            or t.lower().startswith(("here", "to ", "you can", "sure", "the "))
        scores.append(0.0 if bad or not t else 1.0)
    return scores
