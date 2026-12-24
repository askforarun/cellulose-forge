from __future__ import annotations

import io
import json
from typing import Any

import pytest

from cellulose_forge import assistant


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _proposal(**request: Any) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "request": {"allomorph": "I-beta", "shape": "slab", **request},
        "assumptions": ["finite chains"],
        "questions": [],
    }


def test_ollama_returns_validated_proposal(monkeypatch: pytest.MonkeyPatch) -> None:
    outer = {"message": {"content": json.dumps(_proposal(degree_polymerization=12))}}
    response = _Response(json.dumps(outer).encode())
    monkeypatch.setattr(assistant.urllib.request, "urlopen", lambda *args, **kwargs: response)

    result = assistant.propose_with_ollama("Build an I-beta slab with DP 12")

    assert result.request["degree_polymerization"] == 12
    assert result.assumptions == ("finite chains",)
    assert result.model == "qwen3:8b"


def test_proposal_rejects_unknown_request_field() -> None:
    with pytest.raises(assistant.AssistantError, match="unknown argument"):
        assistant.validate_proposal(_proposal(shell_command="rm -rf"), model="test")


def test_proposal_removes_output_controls() -> None:
    result = assistant.validate_proposal(
        _proposal(output="elsewhere", overwrite=True), model="test"
    )
    assert "output" not in result.request
    assert "overwrite" not in result.request


def test_named_restraints_are_allowed() -> None:
    result = assistant.validate_proposal(
        _proposal(restrain_atom_names=["C1", "C2", "C3", "C4", "C5", "O5"]),
        model="test",
    )
    assert result.request["restrain_atom_names"][-1] == "O5"


def test_proposal_does_not_execute_build(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def fail_if_called(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True
        raise AssertionError("build execution is not available to the assistant")

    monkeypatch.setattr(assistant.urllib.request, "urlopen", fail_if_called)
    with pytest.raises(assistant.AssistantError):
        assistant.propose_with_ollama("")
    assert called is False


def test_ollama_refuses_semantically_misaligned_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer = {"message": {"content": json.dumps(_proposal(restraint_force=[2, 3, 12]))}}
    response = _Response(json.dumps(outer).encode())
    monkeypatch.setattr(assistant.urllib.request, "urlopen", lambda *args, **kwargs: response)

    with pytest.raises(assistant.AssistantError, match="degree of polymerization"):
        assistant.propose_with_ollama(
            "Build an I-beta 110 slab DP 12 with ring atoms in layers 2 and 3"
        )


def test_prompt_schema_pins_explicit_scientific_fields() -> None:
    schema = assistant._proposal_schema_for_prompt(
        "Build an I-beta 110 slab DP 12 with ring atoms in layers 2 and 3"
    )
    request = schema["properties"]["request"]
    assert request["properties"]["degree_polymerization"] == {"const": 12}
    assert request["properties"]["face"] == {"const": [1, 1, 0]}
    assert request["properties"]["restrain_layers"] == {"const": [2, 3]}


def test_prompt_schema_pins_fibril_model() -> None:
    schema = assistant._proposal_schema_for_prompt("coordinate-only cellulose II 36-chain fibril")
    request = schema["properties"]["request"]
    assert request["properties"]["fibril_model"] == {"const": "36-chain"}


def test_unrequested_restraints_are_refused() -> None:
    proposal = _proposal(restraint_force=[1000.0, 1000.0, 1000.0])
    result = assistant.validate_proposal(proposal, model="test")
    with pytest.raises(assistant.AssistantError, match="invented restraints"):
        assistant._require_prompt_alignment("Build a cellulose slab", result.request)
