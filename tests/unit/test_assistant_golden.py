from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge import assistant
from cellulose_forge.limitations import limitations_for

_MODULE_PATH = Path(__file__).parents[2] / "validation/assistant_golden.py"
_SPEC = importlib.util.spec_from_file_location("assistant_golden", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
assistant_golden = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = assistant_golden
_SPEC.loader.exec_module(assistant_golden)

CASES = assistant_golden.load_cases()


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_golden_conversation(case: dict[str, Any]) -> None:
    outcome = assistant_golden.run_case(case)

    assert assistant_golden.compare(case, outcome) is None
    if outcome.kind != "proposal":
        return
    request = outcome.value
    assert isinstance(request, dict)
    engines = frozenset(request.get("engines", []))
    expected_limits = tuple(
        limit.summary
        for limit in limitations_for(
            force_field=str(request.get("force_field", "none")),
            polymer=str(request.get("polymer", "cellulose")),
            shape=(str(request["shape"]) if "shape" in request else None),
            audience="assistant",
        )
        if not limit.general
        if not limit.engines or bool(limit.engines & engines)
    )
    assert outcome.limitations == expected_limits


def test_golden_file_has_required_coverage() -> None:
    assert 30 <= len(CASES) <= 50
    text = "\n".join("\n".join(case["turns"]) for case in CASES).lower()
    for phrase in (
        "i-alpha",
        "i-beta",
        "cellulose ii",
        "iii-i",
        "unit cell",
        "bulk",
        "crystal",
        "slab",
        "fibril",
        "glycam",
        "charmm36",
        "openff",
        "opls-aa",
        "opls-aa-sei",
        "drude",
        "amoeba",
        "no restraints",
        "not glycam",
        "don't generate lammps input",
        "hydrated",
        "chitin",
        "mannan",
    ):
        assert phrase in text


def test_system_prompt_only_describes_the_models_current_role() -> None:
    assert "copy it exactly" in assistant.SYSTEM_PROMPT
    assert "Ring atoms means" not in assistant.SYSTEM_PROMPT
    assert "36-chain fibril means" not in assistant.SYSTEM_PROMPT
    assert "Never add restraints" not in assistant.SYSTEM_PROMPT
    assert assistant._POLARIZABLE_PROMPT_SCOPE in assistant.SYSTEM_PROMPT
