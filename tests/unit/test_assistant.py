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
    proposal = _proposal(polymer="cellulose", restraint_force=[1000.0, 1000.0, 1000.0])
    result = assistant.validate_proposal(proposal, model="test")
    with pytest.raises(assistant.AssistantError, match="invented restraints"):
        assistant._require_prompt_alignment("Build a cellulose slab", result.request)


@pytest.mark.parametrize(
    "prompt",
    [
        "Build a cellulose slab. Leave every chain unrestrained.",
        "Build a cellulose slab; do not restrain anything",
        "Build a cellulose slab with no restraints",
        "Build a cellulose slab without any position restraints",
    ],
)
def test_negated_restraint_requests_refuse_every_restraint_field(prompt: str) -> None:
    proposal = _proposal(polymer="cellulose", restrain_layers=[1], restrain_atom_names=["C1"])
    result = assistant.validate_proposal(proposal, model="test")
    with pytest.raises(assistant.AssistantError, match="invented restraints"):
        assistant._require_prompt_alignment(prompt, result.request)
    assert "restrain_layers" not in assistant._explicit_prompt_fields(prompt)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"restrain_chains": [1, 2, 3]}, "invented restraints.*restrain_chains"),
        ({"restraint_force": [1000, 1000, 1000]}, "invented restraints.*restraint_force"),
    ],
)
def test_restraint_fields_the_user_did_not_state_are_refused(
    extra: dict[str, Any], message: str
) -> None:
    prompt = "I-beta 110 slab DP 12, restrain ring atoms in layers 2 and 3"
    request = {
        "face": [1, 1, 0],
        "degree_polymerization": 12,
        "restrain_layers": [2, 3],
        "restrain_atom_names": ["C1", "C2", "C3", "C4", "C5", "O5"],
    }
    accepted = assistant.validate_proposal(_proposal(**request), model="test")
    assistant._require_prompt_alignment(prompt, accepted.request)
    result = assistant.validate_proposal(_proposal(**request, **extra), model="test")
    with pytest.raises(assistant.AssistantError, match=message):
        assistant._require_prompt_alignment(prompt, result.request)


def test_stated_force_and_atom_names_are_accepted() -> None:
    prompt = "I-beta slab, restrain C1 and O5 in layers 1-3 with force 500 kJ/mol/nm2"
    request = {
        "restrain_layers": [1, 2, 3],
        "restrain_atom_names": ["C1", "O5"],
        "restraint_force": [500, 500, 500],
    }
    result = assistant.validate_proposal(_proposal(**request), model="test")
    assistant._require_prompt_alignment(prompt, result.request)
    unstated = assistant.validate_proposal(
        _proposal(**{**request, "restrain_atom_names": ["C1", "C4"]}), model="test"
    )
    with pytest.raises(assistant.AssistantError, match="requested atom selection"):
        assistant._require_prompt_alignment(prompt, unstated.request)


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("slab with degree of polymerization 20", {"degree_polymerization": 20}),
        ("slab, 16 residues per chain", {"degree_polymerization": 16}),
        ("I-beta (1 -1 0) slab", {"face": [1, -1, 0]}),
        ("slab with 200 chains wide, face 110, dp 20", {"face": [1, 1, 0]}),
        ("I-beta 100 slab, restrain layers 1, 2 and 3", {"restrain_layers": [1, 2, 3]}),
        ("slab DP 10 restrain layers 2-4", {"restrain_layers": [2, 3, 4]}),
        ("slab, restrain chains 1 and 2", {"restrain_chains": [1, 2]}),
        ("slab 4 layers 12 chains per layer, restrain chains 3 and 4", {"restrain_chains": [3, 4]}),
        ("36 chain fibril", {"fibril_model": "36-chain"}),
    ],
)
def test_explicit_fields_are_pinned_across_phrasings(prompt: str, expected: dict[str, Any]) -> None:
    fields = assistant._explicit_prompt_fields(prompt)
    for field, value in expected.items():
        assert fields[field] == value
    assert ("restrain_layers" in fields) == ("restrain_layers" in expected)


def test_ambiguous_bare_face_is_not_pinned() -> None:
    assert "face" not in assistant._explicit_prompt_fields("slab 200 chains and 110 residues")


@pytest.mark.parametrize("name", ["--output", "-x", "../x", "/etc/passwd", "C1 C2", "TOOLONG"])
def test_atom_names_that_look_like_flags_or_paths_are_refused(name: str) -> None:
    with pytest.raises(assistant.AssistantError, match="restrain_atom_names is not valid"):
        assistant.validate_proposal(_proposal(restrain_atom_names=["C1", name]), model="test")


def test_response_detail_is_removed() -> None:
    result = assistant.validate_proposal(_proposal(detail="full"), model="test")
    assert "detail" not in result.request


def test_remote_ollama_endpoint_is_refused_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("no request may leave this machine")

    monkeypatch.setattr(assistant.urllib.request, "urlopen", fail_if_called)
    with pytest.raises(assistant.AssistantError, match="must be local"):
        assistant.propose_with_ollama("Build a slab", base_url="http://example.org:11434")


def test_model_schema_withholds_controls_and_unrequested_restraints() -> None:
    plain = assistant._proposal_schema_for_prompt("cellulose I-beta 110 slab DP 12")
    properties = plain["properties"]["request"]["properties"]
    for field in ("output", "overwrite", "detail", *assistant._RESTRAINT_FIELDS):
        assert field not in properties

    layered = assistant._proposal_schema_for_prompt(
        "I-beta 110 slab DP 12, restrain ring atoms in layers 2 and 3"
    )
    properties = layered["properties"]["request"]["properties"]
    assert "restrain_chains" not in properties
    assert "restraint_force" not in properties
    assert properties["restrain_layers"] == {"const": [2, 3]}
    assert "output" in assistant.PROPOSAL_SCHEMA["properties"]["request"]["properties"]


def test_recorded_response_with_unrequested_engine_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _proposal(engines=["lammps"])
    outer = {"message": {"content": json.dumps(recorded)}}
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: _Response(json.dumps(outer).encode()),
    )

    with pytest.raises(assistant.AssistantError, match=r"invented fields.*engines"):
        assistant.propose_with_ollama("Build an I-beta slab")


def test_recorded_response_cannot_omit_stated_finite_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _proposal()
    outer = {"message": {"content": json.dumps(recorded)}}
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: _Response(json.dumps(outer).encode()),
    )

    with pytest.raises(assistant.AssistantError, match="chain boundary"):
        assistant.propose_with_ollama("Build a finite I-beta slab")


def test_named_unsupported_drude_request_is_refused_before_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("Ollama must not be called"),
    )

    with pytest.raises(assistant.AssistantError, match="charmm-drude"):
        assistant.propose_with_ollama(
            "Chitin alpha bulk crystal 3x3x4 with the Drude polarizable force field for NAMD"
        )


def test_hydrated_surface_requires_questions_without_calling_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("Ollama must not be called"),
    )

    result = assistant.propose_with_ollama(
        "Make me a hydrated cellulose surface for studying water adsorption"
    )

    assert result.request == {"polymer": "cellulose", "shape": "slab"}
    assert result.assumptions == ()
    assert any("allomorph" in question for question in result.questions)
    assert any("Hydration" in question for question in result.questions)


@pytest.mark.parametrize(
    "invented",
    [
        {"o6_conformation": "minor", "chains_per_layer": 1, "padding_longitudinal": 10},
        {"o6_conformation": "minor", "layers": 1, "slab_length": 1},
    ],
)
def test_recorded_geometry_fields_not_requested_by_user_are_refused(
    monkeypatch: pytest.MonkeyPatch, invented: dict[str, Any]
) -> None:
    prompt = "Cellulose I-beta 100 slab DP 20 with CHARMM36; leave every chain unrestrained"
    recorded = _proposal(
        polymer="cellulose",
        face=[1, 0, 0],
        degree_polymerization=20,
        force_field="charmm36",
        **invented,
    )
    outer = {"message": {"content": json.dumps(recorded)}}
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: _Response(json.dumps(outer).encode()),
    )

    with pytest.raises(assistant.AssistantError, match="invented fields"):
        assistant.propose_with_ollama(prompt)


def test_model_schema_default_denies_every_unstated_optional_field() -> None:
    schema = assistant._proposal_schema_for_prompt(
        "Cellulose I-beta 100 slab DP 20 with CHARMM36; leave every chain unrestrained"
    )
    properties = schema["properties"]["request"]["properties"]
    assert set(properties) == {
        "polymer",
        "allomorph",
        "shape",
        "face",
        "degree_polymerization",
        "force_field",
    }


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (
            "I-beta 110 slab DP 12 with CHARMM36; don't write LAMMPS files, only GROMACS",
            {"force_field": "charmm36", "engines": ["gromacs"]},
        ),
        ("I-beta slab with periodic boundary conditions", {}),
        (
            "I-beta slab with GLYCAM (AMBER force field) for GROMACS",
            {"force_field": "glycam", "engines": ["gromacs"]},
        ),
        ("I-beta slab; not GLYCAM, use CHARMM36", {"force_field": "charmm36"}),
        ("I-beta slab with periodic chains", {"chain_boundary": "periodic"}),
        ("I-beta slab without a force field", {"force_field": "none"}),
        ("I-beta bulk with 4 4 3 cells", {"cells": [4, 4, 3]}),
        ("Iβ (110) surface", {"allomorph": "I-beta", "shape": "slab", "face": [1, 1, 0]}),
        ("alpha-chitin slab", {"polymer": "chitin", "allomorph": "alpha"}),
    ],
)
def test_context_and_negation_aware_keyword_pinning(prompt: str, expected: dict[str, Any]) -> None:
    fields = assistant._explicit_prompt_fields(prompt)
    for field, value in expected.items():
        assert fields[field] == value
    if "periodic boundary conditions" in prompt:
        assert "chain_boundary" not in fields
    if "AMBER force field" in prompt:
        assert fields["engines"] == ["gromacs"]


def test_multiple_positive_force_fields_require_a_question_without_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("Ollama must not be called"),
    )

    result = assistant.propose_with_ollama("Compare GLYCAM and CHARMM36 for an I-beta slab")

    assert "force_field" not in result.request
    assert any("Which one" in question for question in result.questions)


@pytest.mark.parametrize(
    ("prompt", "expected", "absent"),
    [
        (
            "I-beta slab DP 12 with no restraints using CHARMM36 for GROMACS",
            {"force_field": "charmm36", "engines": ["gromacs"]},
            set(),
        ),
        (
            "I-beta slab DP 12 without restraints in CHARMM36 for GROMACS",
            {"force_field": "charmm36", "engines": ["gromacs"]},
            set(),
        ),
        (
            "I-beta slab DP 12, CHARMM36, O6 minor, restrain layers 1 and 2",
            {
                "o6_conformation": "minor",
                "restrain_layers": [1, 2],
                "force_field": "charmm36",
            },
            {"restrain_atom_names"},
        ),
        (
            "I-beta slab DP 12 with CHARMM36, restrain the bottom 2 layers",
            {"force_field": "charmm36"},
            {"layers", "restrain_layers"},
        ),
        (
            "a cellulose I-beta nano slab 110 for GROMACS with CHARMM36",
            {"engines": ["gromacs"], "force_field": "charmm36", "face": [1, 1, 0]},
            set(),
        ),
    ],
)
def test_regression_phrasings_are_not_silently_misread(
    prompt: str, expected: dict[str, Any], absent: set[str]
) -> None:
    fields = assistant._explicit_prompt_fields(prompt)
    for field, value in expected.items():
        assert fields[field] == value
    assert absent.isdisjoint(fields)


def test_unresolved_restraint_selector_returns_question_without_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("Ollama must not be called"),
    )

    result = assistant.propose_with_ollama(
        "I-beta slab DP 12 with CHARMM36, restrain the bottom 2 layers"
    )

    assert "layers" not in result.request
    assert "restrain_layers" not in result.request
    assert any("Which chain IDs or layer IDs" in question for question in result.questions)


def test_infinite_slab_does_not_mean_periodic_chains() -> None:
    fields = assistant._explicit_prompt_fields("Build an infinite I-beta slab")
    assert "chain_boundary" not in fields


def test_restraint_force_requires_context() -> None:
    assert "restraint_force" not in assistant._explicit_prompt_fields(
        "I-beta slab with force 500 but no restraints"
    )
    fields = assistant._explicit_prompt_fields(
        "I-beta slab, restrain layer 1 with force 500 kJ/mol/nm2"
    )
    assert fields["restraint_force"] == [500.0, 500.0, 500.0]
