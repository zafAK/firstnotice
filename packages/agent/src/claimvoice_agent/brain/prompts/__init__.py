"""Prompt loading and versioning.

Prompts live in files, never inline strings (PLAN.md §6). The hash of those
files is part of `agent_version`, which is what the regression diff compares
across runs — an untracked prompt edit would otherwise show up as an unexplained
metric shift.
"""

from __future__ import annotations

import hashlib
from functools import cache, lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


@cache
def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"no prompt named {name!r} in {PROMPTS_DIR}")
    return path.read_text(encoding="utf-8").strip()


def system_prompt() -> str:
    return load_prompt("system")


@lru_cache(maxsize=1)
def prompts_hash() -> str:
    """Short hash over every prompt file, in sorted order.

    Sorted so the hash is filesystem-order independent; short because it is
    displayed in eval reports next to a git SHA.
    """
    digest = hashlib.sha256()
    for path in sorted(PROMPTS_DIR.glob("*.md")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]
