"""Every prompt that makes or judges a picture or a clip, in YAML files next to this one.

Change the wording there, never in code. Git is the history. Each asset's request keeps the
file's `fingerprint`, so an asset can always be traced to the exact words that made it.
"""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources
from string import Formatter
from typing import Any

import yaml


def _text(name: str) -> str:
    return resources.files("voxmaris.prompts").joinpath(f"{name}.yaml").read_text()


@cache
def load(name: str) -> dict[str, Any]:
    """The prompts in `<name>.yaml`."""
    found: dict[str, Any] = yaml.safe_load(_text(name))
    return found


def fingerprint(name: str) -> str:
    """Changes whenever anything in `<name>.yaml` does."""
    return hashlib.sha256(_text(name).encode()).hexdigest()[:12]


def fill(template: str, **values: str) -> str:
    """The template with every variable filled in. A missing or unused one is an error."""
    wanted = {field for _, field, _, _ in Formatter().parse(template) if field}
    if wanted != set(values):
        raise ValueError(f"the prompt wants {sorted(wanted)}, got {sorted(values)}")
    return " ".join(template.format(**values).split())
