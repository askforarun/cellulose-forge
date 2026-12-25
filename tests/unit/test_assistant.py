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
            request={"polymer": "cellulose", "shape": "slab", "allomorph": "I-beta"},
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
    assert "proposal_only_not_executed" in sink.getvalue()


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
    assert "no option to add water" in shown
    assert not any("no option to add water" in text for text in payload["limitations"])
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
    assert "no option to add water" in shown
    assert "proposal must be reviewed" in shown
    assert "CHARMM Drude:" not in shown
    assert "AMOEBA:" not in shown
    assert "NAMD output" not in shown
