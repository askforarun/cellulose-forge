from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge import assistant
from cellulose_forge.mcp_server.core import ToolResponse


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
    assert result.assumptions == ()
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


def test_chat_collects_answers_until_a_proposal_is_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def propose(prompt: str, **kwargs: object) -> assistant.AssistantProposal:
        calls.append(prompt)
        if len(calls) == 1:
            return assistant.AssistantProposal(
                request={"polymer": "cellulose", "shape": "slab"},
                assumptions=(),
                questions=("Which allomorph should be built?",),
                model="test",
            )
        return assistant.AssistantProposal(
            request={
                "polymer": "cellulose",
                "shape": "slab",
                "allomorph": "I-beta",
                "face": [1, 1, 0],
                "chain_boundary": "periodic",
                "chains_per_layer": 4,
                "layers": 4,
                "degree_polymerization": 12,
            },
            assumptions=(),
            questions=(),
            model="test",
        )

    monkeypatch.setattr(assistant, "propose_with_ollama", propose)
    source = io.StringIO("Build a cellulose slab\nUse I-beta\n/quit\n")
    sink = io.StringIO()

    assert assistant.run_chat(input_stream=source, output_stream=sink) == 0
    assert calls == ["Build a cellulose slab", "Build a cellulose slab\nUse I-beta"]
    assert "Which allomorph should be built?" in sink.getvalue()
    assert '"allomorph": "I-beta"' in sink.getvalue()
    assert "awaiting_explicit_approval" in sink.getvalue()


def test_chat_builds_only_after_explicit_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proposal = assistant.AssistantProposal(
        request={"allomorph": "I-beta", "shape": "unit-cell", "force_field": "none"},
        assumptions=(),
        questions=(),
        model="test",
    )
    monkeypatch.setattr(assistant, "propose_with_ollama", lambda *args, **kwargs: proposal)

    class Builder:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def call(self, name: str, request: dict[str, Any]) -> ToolResponse:
            self.calls.append((name, request))
            return ToolResponse(
                {"build_id": "build_123456", "output": "builds/build_123456"},
                "ok build_123456: output -> builds/build_123456",
            )

    builder = Builder()
    sink = io.StringIO()
    source = io.StringIO("Build an I-beta unit cell\nyes\n/quit\n")

    assistant.run_chat(
        input_stream=source,
        output_stream=sink,
        workspace=tmp_path,
        build_service=builder,  # type: ignore[arg-type]
    )

    assert builder.calls == [("build", proposal.request)]
    assert "Build completed successfully" in sink.getvalue()
    assert "builds/build_123456" in sink.getvalue()


def test_chat_does_not_build_without_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proposal = assistant.AssistantProposal(
        request={"allomorph": "I-beta", "shape": "unit-cell"},
        assumptions=(),
        questions=(),
        model="test",
    )
    monkeypatch.setattr(assistant, "propose_with_ollama", lambda *args, **kwargs: proposal)

    class Builder:
        def call(self, name: str, request: dict[str, Any]) -> ToolResponse:
            pytest.fail(f"unexpected build: {name} {request}")

    sink = io.StringIO()
    assistant.run_chat(
        input_stream=io.StringIO("Build an I-beta unit cell\nno\n/quit\n"),
        output_stream=sink,
        workspace=tmp_path,
        build_service=Builder(),  # type: ignore[arg-type]
    )

    assert "Build cancelled" in sink.getvalue()


def test_chat_quit_before_approval_writes_no_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "not-created"

    assistant.run_chat(
        input_stream=io.StringIO("/quit\n"),
        output_stream=io.StringIO(),
        workspace=workspace,
    )

    assert not workspace.exists()


def test_chat_greeting_does_not_start_an_incomplete_build_request() -> None:
    sink = io.StringIO()

    assistant.run_chat(
        input_stream=io.StringIO("hi\n/quit\n"),
        output_stream=sink,
    )

    shown = sink.getvalue()
    assert "Hello! Tell me what cellulose, chitin or mannan system" in shown
    assert "Which cellulose, chitin or mannan allomorph" not in shown


@pytest.mark.parametrize("text", ["cellulose II", "celluloseII", "cellulose 2"])
def test_natural_cellulose_ii_spellings_are_recognized(text: str) -> None:
    fields = assistant._explicit_prompt_fields(text)

    assert fields["polymer"] == "cellulose"
    assert fields["allomorph"] == "II"


@pytest.mark.parametrize("text", ["cellulose II", "celluloseII", "cellulose 2"])
def test_chat_remembers_cellulose_ii_and_asks_only_for_shape(text: str) -> None:
    sink = io.StringIO()

    assistant.run_chat(
        input_stream=io.StringIO(f"hi\n{text}\n/quit\n"),
        output_stream=sink,
    )

    shown = sink.getvalue()
    assert "Which shape should be built" in shown
    assert "Which cellulose, chitin or mannan allomorph" not in shown


@pytest.mark.parametrize("approval", ["yes.", "y", "ok", "okay", "sure, go ahead"])
def test_chat_accepts_natural_approval_phrases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, approval: str
) -> None:
    proposal = assistant.AssistantProposal(
        request={"allomorph": "I-beta", "shape": "unit-cell"},
        assumptions=(),
        questions=(),
        model="test",
    )
    monkeypatch.setattr(assistant, "propose_with_ollama", lambda *args, **kwargs: proposal)
    calls: list[str] = []

    class Builder:
        def call(self, name: str, request: dict[str, Any]) -> ToolResponse:
            del request
            calls.append(name)
            return ToolResponse({"output": "builds/build_123456"}, "ok")

    assistant.run_chat(
        input_stream=io.StringIO(f"Build an I-beta unit cell\n{approval}\n/quit\n"),
        output_stream=io.StringIO(),
        workspace=tmp_path,
        build_service=Builder(),  # type: ignore[arg-type]
    )

    assert calls == ["build"]


def test_chat_does_not_treat_a_question_as_build_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proposal = assistant.AssistantProposal(
        request={"allomorph": "I-beta", "shape": "unit-cell"},
        assumptions=(),
        questions=(),
        model="test",
    )
    monkeypatch.setattr(assistant, "propose_with_ollama", lambda *args, **kwargs: proposal)
    calls: list[str] = []

    class Builder:
        def call(self, name: str, request: dict[str, Any]) -> ToolResponse:
            del request
            calls.append(name)
            return ToolResponse({"output": "builds/build_123456"}, "ok")

    assistant.run_chat(
        input_stream=io.StringIO("Build an I-beta unit cell\nyes?\n/quit\n"),
        output_stream=io.StringIO(),
        workspace=tmp_path,
        build_service=Builder(),  # type: ignore[arg-type]
    )

    assert calls == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1-3", [1, 2, 3]),
        ("1\u20113", [1, 2, 3]),
        ("1\u20133", [1, 2, 3]),
        ("1\u20143", [1, 2, 3]),
        ("1\u22123", [1, 2, 3]),
        ("1 to 3", [1, 2, 3]),
        ("1 through 3", [1, 2, 3]),
    ],
)
def test_integer_list_expands_written_and_unicode_ranges(text: str, expected: list[int]) -> None:
    assert assistant._integer_list(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("layers 1 and 2 at the bottom", [1, 2]),
        ("chains 1 and 2 together", [1, 2]),
        ("layers 1 and 2 too", [1, 2]),
        ("chains one to three", None),
        ("chains 1-", None),
    ],
)
def test_integer_list_handles_words_containing_to_and_incomplete_ranges(
    text: str, expected: list[int] | None
) -> None:
    assert assistant._integer_list(text) == expected


@pytest.mark.parametrize("separator", ["-", "\u2013", "\u2014", " to ", " through "])
def test_restraint_chain_ranges_are_extracted_completely(separator: str) -> None:
    fields = assistant._explicit_prompt_fields(
        f"Build a finite cellulose I-beta slab and restrain ring atoms in chains 1{separator}3"
    )

    assert fields["restrain_chains"] == [1, 2, 3]


@pytest.mark.parametrize("unit", ["angstrom", "angstroms", "Å", "A"])
def test_number_before_longitudinal_padding_is_extracted(unit: str) -> None:
    fields = assistant._explicit_prompt_fields(
        f"finite cellulose I-beta slab with 12 {unit} longitudinal padding"
    )

    assert fields["padding_longitudinal"] == 12


def test_finite_force_field_slab_approval_requires_build_dimensions() -> None:
    questions = assistant._buildability_questions(
        {
            "allomorph": "I-beta",
            "shape": "slab",
            "chain_boundary": "finite",
            "force_field": "charmm36",
            "engines": ["gromacs"],
            "face": [1, 1, 0],
            "degree_polymerization": 12,
        }
    )

    assert questions == (
        "How many chains per layer, or what slab width, should be used?",
        "How many layers, or what slab thickness, should be used?",
        "What longitudinal padding in angstrom should separate the chain ends?",
    )


def test_chat_reset_forgets_previous_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def propose(prompt: str, **kwargs: object) -> assistant.AssistantProposal:
        calls.append(prompt)
        return assistant.AssistantProposal(
            request={}, assumptions=(), questions=("More information?",), model="test"
        )

    monkeypatch.setattr(assistant, "propose_with_ollama", propose)
    source = io.StringIO("first request\n/reset\nsecond request\n/quit\n")
    sink = io.StringIO()

    assistant.run_chat(input_stream=source, output_stream=sink)

    assert calls == ["first request", "second request"]
    assert "Request cleared" in sink.getvalue()


def test_ollama_refuses_semantically_misaligned_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer = {"message": {"content": json.dumps(_proposal(restraint_force=[2, 3, 12]))}}
    response = _Response(json.dumps(outer).encode())
    monkeypatch.setattr(assistant.urllib.request, "urlopen", lambda *args, **kwargs: response)

    with pytest.raises(assistant.AssistantError, match="degree of polymerization"):
        assistant.propose_with_ollama(
            "Build an I-beta 110 slab DP 12 with ring atoms in layers 2 and 3 "
            "and restraint force 500"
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


@pytest.mark.parametrize(
    "prompt",
    [
        "Build an I-beta slab DP 100",
        "Build an I-beta slab with restraint force 100",
        "Build an I-beta slab with 100 layers",
        "Build an I-beta slab with 100 cells",
    ],
)
def test_consumed_three_digit_numbers_are_not_miller_faces(prompt: str) -> None:
    assert "face" not in assistant._explicit_prompt_fields(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "I-beta slab, 100 residues per chain",
        "I-beta slab DP 12, slab length 100",
        "I-beta slab DP 12 with 200 chains",
    ],
)
def test_bare_first_turn_numbers_are_never_miller_faces(prompt: str) -> None:
    assert "face" not in assistant._explicit_prompt_fields(prompt)


def test_restraint_force_requires_context() -> None:
    assert "restraint_force" not in assistant._explicit_prompt_fields(
        "I-beta slab with force 500 but no restraints"
    )
    fields = assistant._explicit_prompt_fields(
        "I-beta slab, restrain layer 1 with force 500 kJ/mol/nm2"
    )
    assert fields["restraint_force"] == [500.0, 500.0, 500.0]


def test_chat_session_latest_turn_wins_and_engine_removal_is_explicit() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("I-beta 110 slab DP 12 with CHARMM36 for GROMACS and LAMMPS")
    notices = session.add("Actually make it DP 20 and drop LAMMPS")

    assert session.fields["degree_polymerization"] == 20
    assert session.fields["engines"] == ["gromacs"]
    assert any("degree_polymerization changed" in notice for notice in notices)


def test_chat_session_later_face_and_allomorph_corrections_win() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("I-beta 110 slab DP 12")
    session.add("Use the 100 face")
    session.add("Sorry, I-alpha")

    assert session.fields["face"] == [1, 0, 0]
    assert session.fields["allomorph"] == "I-alpha"


@pytest.mark.parametrize(
    ("initial", "follow_up", "expected_field", "expected_value"),
    [
        ("I-beta 110 slab DP 12", "actually make it DP 100", "degree_polymerization", 100),
        (
            "I-beta 110 slab, restrain layers 1 and 2",
            "restraint force 100",
            "restraint_force",
            [100.0, 100.0, 100.0],
        ),
        ("I-beta 36-chain fibril DP 12", "make it DP 200", "degree_polymerization", 200),
    ],
)
def test_chat_follow_up_numbers_do_not_become_faces(
    initial: str, follow_up: str, expected_field: str, expected_value: object
) -> None:
    session = assistant.ChatSession(turns=[])
    session.add(initial)
    session.add(follow_up)

    assert session.fields[expected_field] == expected_value
    if session.fields["shape"] == "slab":
        assert session.fields["face"] == [1, 1, 0]
    else:
        assert "face" not in session.fields


def test_no_restraints_in_engine_does_not_remove_engine() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("I-beta 110 slab DP 12 with CHARMM36 for GROMACS")
    notices = session.add("no restraints in GROMACS")

    assert session.fields["engines"] == ["gromacs"]
    assert not any("engines changed" in notice for notice in notices)


def test_explicit_engine_removal_reports_notice() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("I-beta 110 slab DP 12 with CHARMM36 for GROMACS and LAMMPS")
    notices = session.add("drop LAMMPS")

    assert session.fields["engines"] == ["gromacs"]
    assert any("engines changed" in notice for notice in notices)


@pytest.mark.parametrize(
    "follow_up",
    ["don't generate LAMMPS input", "not for NAMD but for OpenMM"],
)
def test_ambiguous_engine_negation_requires_clarification_without_mutation(
    follow_up: str,
) -> None:
    session = assistant.ChatSession(turns=[])
    session.add("I-beta 110 slab DP 12 with CHARMM36 for GROMACS and LAMMPS")
    previous = dict(session.fields)

    with pytest.raises(assistant.AssistantClarificationError, match="Should output be written"):
        session.add(follow_up)

    assert session.fields == previous


def test_positive_engine_follow_up_adds_unless_only_is_stated() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("I-beta 110 slab DP 12 with CHARMM36 for GROMACS")
    session.add("also use OpenMM")
    assert session.fields["engines"] == ["gromacs", "openmm"]

    notices = session.add("only NAMD")
    assert session.fields["engines"] == ["namd"]
    assert any("engines changed" in notice for notice in notices)


def test_single_turn_ambiguous_engine_negation_asks_without_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("Ollama must not be called"),
    )

    result = assistant.propose_with_ollama(
        "I-beta 110 slab DP 12 with CHARMM36; don't generate LAMMPS input"
    )

    assert "engines" not in result.request
    assert any("LAMMPS" in question for question in result.questions)


def test_chat_session_shape_correction_drops_incompatible_face() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("I-beta 110 slab DP 12")
    session.add("Actually I want a 36-chain fibril")

    assert session.fields["shape"] == "fibril"
    assert session.fields["fibril_model"] == "36-chain"
    assert "face" not in session.fields


def test_chat_session_refused_force_field_turn_does_not_poison_later_answer() -> None:
    session = assistant.ChatSession(turns=[])
    with pytest.raises(assistant.AssistantError, match="one force field"):
        session.add("Use Drude and CHARMM36")
    session.add("Use CHARMM36")

    assert session.fields["force_field"] == "charmm36"
    assert session.turns == ["Use CHARMM36"]


def test_hydration_question_can_be_answered_dry_only() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("hydrated cellulose I-beta 110 slab DP 12 with CHARMM36 for GROMACS")
    first = assistant._preflight_questions(
        session.prompt,
        explicit_fields=session.fields,
        dry_only_confirmed=session.dry_only_confirmed,
    )
    assert any("Hydration" in question for question in first)

    session.awaiting_dry_confirmation = True
    session.add("yes, dry only")
    second = assistant._preflight_questions(
        session.prompt,
        explicit_fields=session.fields,
        dry_only_confirmed=session.dry_only_confirmed,
    )
    assert not any("Hydration" in question for question in second)


def test_model_questions_and_assumptions_cannot_hide_complete_pinned_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _proposal(
        polymer="cellulose",
        face=[1, 1, 0],
        degree_polymerization=12,
        force_field="charmm36",
        engines=["gromacs"],
    )
    recorded["questions"] = ["Should layers 2 and 3 be restrained?"]
    recorded["assumptions"] = ["Invented restraint settings"]
    outer = {"message": {"content": json.dumps(recorded)}}
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: _Response(json.dumps(outer).encode()),
    )

    result = assistant.propose_with_ollama(
        "cellulose I-beta 110 slab DP 12 with CHARMM36 for GROMACS"
    )

    assert result.questions == ()
    assert result.assumptions == ()


@pytest.mark.parametrize(
    ("prompt", "force_field", "question_text"),
    [
        ("finite cellulose I-beta 110 slab DP 12 with Drude", "charmm-drude", "NAMD"),
        ("finite cellulose I-beta 110 slab DP 12 with AMOEBA", "amoeba", "OpenMM"),
    ],
)
def test_polarizable_force_fields_request_an_engine_before_model_call(
    monkeypatch: pytest.MonkeyPatch,
    prompt: str,
    force_field: str,
    question_text: str,
) -> None:
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("Ollama must not be called"),
    )

    result = assistant.propose_with_ollama(prompt)

    assert result.request["force_field"] == force_field
    assert any(question_text in question for question in result.questions)


@pytest.mark.parametrize("force_field", ["Drude", "AMOEBA"])
def test_polarizable_force_fields_request_finite_boundary_before_model_call(
    monkeypatch: pytest.MonkeyPatch, force_field: str
) -> None:
    monkeypatch.setattr(
        assistant.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("Ollama must not be called"),
    )

    result = assistant.propose_with_ollama(
        f"cellulose I-beta 110 slab DP 12 with {force_field} for OpenMM"
    )

    assert "chain_boundary" not in result.request
    assert any("finite chains" in question for question in result.questions)


def test_every_proposal_states_its_limitations_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def propose(prompt: str, **kwargs: object) -> assistant.AssistantProposal:
        return assistant.AssistantProposal(
            request={
                "allomorph": "I-beta",
                "shape": "slab",
                "chain_boundary": "finite",
                "force_field": "amoeba",
                "engines": ["openmm"],
                "face": [1, 1, 0],
                "degree_polymerization": 12,
                "chains_per_layer": 4,
                "layers": 4,
                "padding_longitudinal": 12,
            },
            assumptions=(),
            questions=(),
            model="test",
        )

    monkeypatch.setattr(assistant, "propose_with_ollama", propose)
    sink = io.StringIO()
    source = io.StringIO("finite I-beta 110 slab with AMOEBA for OpenMM\n/limits\n/quit\n")

    assistant.run_chat(input_stream=source, output_stream=sink)

    shown = sink.getvalue()
    payload = json.loads(shown[shown.index("{") : shown.rindex("}") + 1])
    assert "does not currently add solvent" in shown
    assert not any("does not currently add solvent" in text for text in payload["limitations"])
    assert any("no independent Tinker energy comparison" in text for text in payload["limitations"])
    assert not any("single unit cell" in text for text in payload["limitations"])
    assert not any("CHARMM Drude:" in text for text in payload["limitations"])
    assert "/limits" in shown
    assert shown.count("no independent Tinker energy comparison") == 2


def test_proposal_limitations_follow_the_selected_engine() -> None:
    gromacs = assistant.AssistantProposal(
        request={
            "allomorph": "I-beta",
            "shape": "slab",
            "force_field": "charmm36",
            "engines": ["gromacs"],
        },
        assumptions=(),
        questions=(),
        model="test",
    )
    namd = assistant.AssistantProposal(
        request={**gromacs.request, "engines": ["namd"]},
        assumptions=(),
        questions=(),
        model="test",
    )

    assert not any(
        "NAMD output" in text for text in assistant._proposal_payload(gromacs)["limitations"]
    )
    assert any("NAMD output" in text for text in assistant._proposal_payload(namd)["limitations"])


def test_limits_before_a_request_show_only_general_and_assistant_limits() -> None:
    sink = io.StringIO()

    assistant.run_chat(input_stream=io.StringIO("/limits\n/quit\n"), output_stream=sink)

    shown = sink.getvalue()
    assert "does not currently add solvent" in shown
    assert "requires explicit approval before building" in shown
    assert "CHARMM Drude:" not in shown
    assert "AMOEBA:" not in shown
    assert "NAMD output" not in shown


def test_yes_answers_the_pending_finite_chain_question() -> None:
    session = assistant.ChatSession(
        turns=["I-beta 110 slab DP 12 with Drude for OpenMM"],
        fields={
            "allomorph": "I-beta",
            "shape": "slab",
            "face": [1, 1, 0],
            "degree_polymerization": 12,
            "force_field": "charmm-drude",
            "engines": ["openmm"],
        },
        awaiting_polarizable_boundary=True,
    )

    session.add("yes")

    assert session.fields["chain_boundary"] == "finite"
    assert session.awaiting_polarizable_boundary is False


@pytest.mark.parametrize(
    "answer",
    ["layers 1 and 2", "layers 1 and 2 at the bottom", "layers 1 and 2 too"],
)
def test_pending_restraint_selector_accepts_plain_layers(answer: str) -> None:
    session = assistant.ChatSession(
        turns=["restrain ring atoms"],
        fields={"restrain_atom_names": ["C1", "C2", "C3", "C4", "C5", "O5"]},
        awaiting_restraint_selector=True,
    )

    session.add(answer)

    assert session.fields["restrain_layers"] == [1, 2]
    assert "layers" not in session.fields
    assert session.awaiting_restraint_selector is False


def test_pending_restraint_selector_handles_words_containing_to_for_chains() -> None:
    session = assistant.ChatSession(
        turns=["restrain ring atoms"],
        fields={"restrain_atom_names": ["C1", "C2", "C3", "C4", "C5", "O5"]},
        awaiting_restraint_selector=True,
    )

    session.add("chains 1 and 2 together")

    assert session.fields["restrain_chains"] == [1, 2]
    assert session.awaiting_restraint_selector is False


@pytest.mark.parametrize("answer", ["1000", "1000 kJ mol^-1 nm^-2", "restraint force 1000"])
def test_pending_restraint_force_accepts_a_numeric_answer(answer: str) -> None:
    session = assistant.ChatSession(
        turns=["restrain ring atoms in layers 1 and 2"],
        fields={
            "restrain_layers": [1, 2],
            "restrain_atom_names": ["C1", "C2", "C3", "C4", "C5", "O5"],
        },
        awaiting_restraint_force=True,
    )

    session.add(answer)

    assert session.fields["restraint_force"] == [1000.0, 1000.0, 1000.0]
    assert session.awaiting_restraint_force is False


def test_restraint_selector_without_force_asks_for_force_before_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Ollama must not be called before restraint force is specified")

    monkeypatch.setattr(assistant.urllib.request, "urlopen", fail_if_called)
    proposal = assistant.propose_with_ollama(
        "Build a finite cellulose I-beta 110 slab DP 12 with CHARMM36; "
        "restrain ring atoms in layers 1 to 2"
    )

    assert proposal.questions == ("What restraint force in kJ mol^-1 nm^-2 should be used?",)


def test_restraints_can_be_removed_without_reset() -> None:
    session = assistant.ChatSession(
        turns=["restrain layers 1 and 2"],
        fields={"restrain_layers": [1, 2], "restraint_force": [1000.0, 1000.0, 1000.0]},
    )

    notices = session.add("remove all restraints")

    assert not set(assistant._RESTRAINT_FIELDS).intersection(session.fields)
    assert notices == ("position restraints removed",)


def test_restraints_can_be_added_after_no_restraints_without_reset() -> None:
    session = assistant.ChatSession(
        turns=["I-beta 110 slab DP 12 with CHARMM36 and no restraints"],
        fields={
            "allomorph": "I-beta",
            "shape": "slab",
            "face": [1, 1, 0],
            "degree_polymerization": 12,
            "force_field": "charmm36",
        },
    )

    session.add("restrain layers 1 and 2")

    assert session.fields["restrain_layers"] == [1, 2]
    assert "no restraints" not in session.prompt
    assert "restrain layers 1 and 2" in session.prompt


def test_limits_for_coordinate_only_request_do_not_list_force_field_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def propose(prompt: str, **kwargs: object) -> assistant.AssistantProposal:
        return assistant.AssistantProposal(
            request={"allomorph": "I-beta", "shape": "slab"},
            assumptions=(),
            questions=(),
            model="test",
        )

    monkeypatch.setattr(assistant, "propose_with_ollama", propose)
    sink = io.StringIO()
    source = io.StringIO("I-beta slab\n/limits\n/quit\n")

    assistant.run_chat(input_stream=source, output_stream=sink)

    shown = sink.getvalue()
    assert "CHARMM Drude:" not in shown
    assert "AMOEBA:" not in shown
    assert "anhydrous I-beta bulk lattice" not in shown


def test_polarizable_scope_uses_a_distinct_error() -> None:
    with pytest.raises(assistant.AssistantScopeError, match="finite chains"):
        assistant._validate_polarizable_request(
            {
                "polymer": "cellulose",
                "shape": "slab",
                "chain_boundary": "periodic",
                "force_field": "charmm-drude",
                "engines": ["openmm"],
            }
        )


def test_pinned_integer_lists_are_written_by_code_not_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small models can stall on nested integer arrays, so they never see them."""
    prompt = (
        "Build a finite coordinate-only cellulose III-I face 110 slab DP 12 with "
        "4 chains per layer, 4 layers and longitudinal padding 12"
    )
    sent: dict[str, Any] = {}

    def respond(request: Any, **_: Any) -> io.BytesIO:
        sent.update(json.loads(request.data))
        properties = sent["format"]["properties"]["request"]["properties"]
        echoed = {field: rule["const"] for field, rule in properties.items()}
        # A misbehaving model that still invents a face must not win.
        echoed["face"] = [0, 1, 0]
        content = {"schema_version": "1", "request": echoed, "assumptions": [], "questions": []}
        return io.BytesIO(json.dumps({"message": {"content": json.dumps(content)}}).encode())

    monkeypatch.setattr(assistant.urllib.request, "urlopen", respond)

    proposal = assistant.propose_with_ollama(prompt)

    request_schema = sent["format"]["properties"]["request"]
    assert "face" not in request_schema["properties"]
    assert "face" not in request_schema["required"]
    assert request_schema["properties"]["allomorph"] == {"const": "III-I"}
    assert request_schema["additionalProperties"] is False
    assert proposal.request["face"] == [1, 1, 0]
    assert proposal.request["allomorph"] == "III-I"


def test_code_owned_fields_cover_only_pinned_numeric_lists() -> None:
    explicit = {
        "face": [1, 1, 0],
        "restrain_layers": [1, 2],
        "restraint_force": [1000.0, 1000.0, 1000.0],
        "engines": ["gromacs"],
        "restrain_atom_names": ["C1"],
        "layers": 4,
        "shape": "slab",
    }
    assert assistant._code_owned_fields(explicit) == {
        "face": [1, 1, 0],
        "restrain_layers": [1, 2],
        "restraint_force": [1000.0, 1000.0, 1000.0],
    }


@pytest.mark.parametrize(
    ("request_fields", "expected"),
    [
        ({"shape": "crystal"}, "unit-cell repeats"),
        ({"shape": "bulk"}, "unit-cell repeats"),
        ({"shape": "slab", "chain_boundary": "periodic"}, "Which crystal face"),
        ({"shape": "slab", "face": [1, 1, 0]}, "finite or periodic"),
        ({"shape": "slab", "face": [1, 1, 0], "chain_boundary": "periodic"}, "chains per layer"),
        ({"shape": "slab", "face": [1, 1, 0], "chain_boundary": "periodic"}, "degree of polymer"),
        ({"shape": "fibril", "chain_boundary": "finite"}, "Which fibril model"),
        ({"shape": "fibril", "fibril_model": "18-chain"}, "degree of polymerization"),
        (
            {"shape": "unit-cell", "restrain_layers": [1], "force_field": "none"},
            "Position restraints need a force field",
        ),
    ],
)
def test_buildability_questions_cover_every_builder_requirement(
    request_fields: dict[str, Any], expected: str
) -> None:
    questions = assistant._buildability_questions(request_fields)

    assert any(expected in question for question in questions)


@pytest.mark.parametrize(
    "request_fields",
    [
        {"shape": "unit-cell"},
        {"shape": "bulk", "cells": [2, 2, 2]},
        {
            "shape": "slab",
            "face": [1, 1, 0],
            "chain_boundary": "finite",
            "chains_per_layer": 4,
            "layers": 4,
            "degree_polymerization": 12,
        },
        {
            "shape": "fibril",
            "fibril_model": "18-chain",
            "degree_polymerization": 12,
            "chain_boundary": "periodic",
            "force_field": "glycam",
        },
    ],
)
def test_complete_requests_need_no_buildability_question(request_fields: dict[str, Any]) -> None:
    assert assistant._buildability_questions(request_fields) == ()


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("restraint force 1000", [1000.0, 1000.0, 1000.0]),
        ("restraint force 1000 500 0", [1000.0, 500.0, 0.0]),
        ("restraint force of 1000, 0, 0 kJ mol^-1 nm^-2", [1000.0, 0.0, 0.0]),
        ("force constant 250", [250.0, 250.0, 250.0]),
        ("restraint force 1e3", [1000.0, 1000.0, 1000.0]),
        ("restraint force 1000, 2 2 2 cells", [1000.0, 1000.0, 1000.0]),
        ("restraint force 1000, 4 chains per layer, 4 layers", [1000.0, 1000.0, 1000.0]),
    ],
)
def test_restraint_force_keeps_stated_components(phrase: str, expected: list[float]) -> None:
    fields = assistant._explicit_prompt_fields(
        f"finite cellulose I-beta 110 slab DP 12 with CHARMM36, restrain layers 1 and 2, {phrase}"
    )

    assert fields["restraint_force"] == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("1000", [1000.0, 1000.0, 1000.0]),
        ("1000kJ", [1000.0, 1000.0, 1000.0]),
        ("1e3", [1000.0, 1000.0, 1000.0]),
        ("1000 500 0", [1000.0, 500.0, 0.0]),
        ("force constant 750", [750.0, 750.0, 750.0]),
    ],
)
def test_pending_force_question_accepts_plain_answers(answer: str, expected: list[float]) -> None:
    session = assistant.ChatSession(turns=[])
    session.add("finite cellulose I-beta 110 slab DP 12 with CHARMM36, restrain layers 1 and 2")
    session.awaiting_restraint_force = True

    session.add(answer)

    assert session.fields["restraint_force"] == expected
    assert session.awaiting_restraint_force is False


@pytest.mark.parametrize("answer", ["0", "0 0 0", "restraint force 0"])
def test_zero_restraint_force_is_refused(answer: str) -> None:
    session = assistant.ChatSession(turns=[])
    session.add("finite cellulose I-beta 110 slab DP 12 with CHARMM36, restrain layers 1 and 2")
    session.awaiting_restraint_force = True

    with pytest.raises(assistant.AssistantClarificationError, match="zero restrains nothing"):
        session.add(answer)


@pytest.mark.parametrize(
    "phrase",
    [
        "remove the restraints",
        "drop the restraints",
        "cancel the restraints",
        "remove all the position restraints",
        "delete those restraints",
    ],
)
def test_restraint_removal_phrases_clear_pending_force_question(phrase: str) -> None:
    session = assistant.ChatSession(turns=[])
    session.add("finite cellulose I-beta 110 slab DP 12 with CHARMM36, restrain layers 1 and 2")
    session.awaiting_restraint_force = True

    notices = session.add(phrase)

    assert "position restraints removed" in notices
    assert not set(session.fields).intersection(assistant._RESTRAINT_FIELDS)
    assert session.awaiting_restraint_force is False


@pytest.mark.parametrize(
    ("first", "answer", "field", "expected"),
    [
        ("cellulose I-beta slab", "110", "face", [1, 1, 0]),
        ("cellulose I-beta slab", "(1 0 0)", "face", [1, 0, 0]),
        ("cellulose I-beta 110 slab", "periodic", "chain_boundary", "periodic"),
        ("cellulose I-beta 110 slab", "finite chains", "chain_boundary", "finite"),
        ("cellulose I-beta bulk crystal", "2 2 2", "cells", [2, 2, 2]),
        ("cellulose I-beta bulk crystal", "3x2x4", "cells", [3, 2, 4]),
        ("cellulose I-beta fibril", "18-chain", "fibril_model", "18-chain"),
        ("cellulose I-beta fibril", "36", "fibril_model", "36-chain"),
    ],
)
def test_bare_replies_answer_missing_build_values(
    first: str, answer: str, field: str, expected: object
) -> None:
    session = assistant.ChatSession(turns=[])
    session.add(first)

    session.add(answer)

    assert session.fields[field] == expected


def test_bare_reply_does_not_replace_a_value_already_stated() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("cellulose I-beta 110 slab with periodic chains")

    session.add("100")

    assert session.fields["face"] == [1, 1, 0]
    assert session.fields["chain_boundary"] == "periodic"


def test_show_keeps_every_turn_after_restraints_are_removed() -> None:
    session = assistant.ChatSession(turns=[])
    first = "finite cellulose I-beta 110 slab DP 12 with CHARMM36, restrain layers 1 and 2"
    session.add(first)
    session.add("no restraints")

    summary = session.summary()

    assert first in summary
    assert "no restraints" in summary
    assert "restrain_layers" not in summary.split("Current settings:")[1]
    session.reset()
    assert session.summary() == "No request has been entered yet."


def test_incomplete_request_is_questioned_before_the_model_is_contacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("the model must not be contacted for an unbuildable request")

    monkeypatch.setattr(assistant.urllib.request, "urlopen", fail_if_called)

    result = assistant.propose_with_ollama(
        "Build a coordinate-only cellulose II crystal", require_buildable=True
    )

    assert any("unit-cell repeats" in question for question in result.questions)
