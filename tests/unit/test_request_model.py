"""Shared request limits and the per-shape form model."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge import assistant, cli, request_model
from cellulose_forge.crystallography import MillerIndex, load_allomorph
from cellulose_forge.geometry import build_slab_with_sizing, build_unit_cell
from cellulose_forge.mcp_server import schemas
from cellulose_forge.mcp_server.core import (
    CelluloseForgeMCP,
    RunResult,
    ServerConfig,
    ToolError,
    validate_build_request,
)
from cellulose_forge.request_model import (
    MAXIMUM_REPEAT_UNITS,
    REQUEST_LIMIT_CODE,
    RequestLimitError,
    check_request_limits,
)

SLAB = {
    "allomorph": "I-beta",
    "shape": "slab",
    "face": [1, 1, 0],
    "layers": 4,
    "chains_per_layer": 4,
    "degree_polymerization": 12,
    "chain_boundary": "periodic",
}
FIBRIL = {
    "allomorph": "I-beta",
    "shape": "fibril",
    "fibril_model": "18-chain",
    "degree_polymerization": 12,
    "chain_boundary": "periodic",
}
BULK = {"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2]}
UNIT_CELL = {"allomorph": "I-beta", "shape": "unit-cell"}
DEFINITIONS = [
    (polymer, allomorph, None)
    for polymer, names in request_model.ALLOMORPH_DEFINITIONS.items()
    for allomorph in names
] + [("chitin", "alpha", "minor")]


def _definition(polymer: str, allomorph: str, o6: str | None) -> Any:
    request = {"polymer": polymer, "allomorph": allomorph}
    if o6 is not None:
        request["o6_conformation"] = o6
    resolved = request_model.definition_name(request)
    assert resolved is not None
    return load_allomorph(resolved[0], polymer=resolved[1])


# -- conservative constants ---------------------------------------------------


@pytest.mark.parametrize(("polymer", "allomorph", "o6"), DEFINITIONS)
def test_crystal_constants_bound_every_bundled_definition(
    polymer: str, allomorph: str, o6: str | None
) -> None:
    definition = _definition(polymer, allomorph, o6)
    cell = build_unit_cell(definition)
    units = cell.atom_count / definition.asymmetric_unit.residue_atom_count
    repeat = float(
        math.sqrt(sum(value**2 for value in definition.unit_cell.vectors()[definition.chain_axis]))
    )

    assert units <= request_model.MAXIMUM_REPEAT_UNITS_PER_CELL
    assert repeat >= request_model.MINIMUM_CHAIN_REPEAT_ANGSTROM


def test_every_schema_allomorph_has_a_bundled_definition() -> None:
    named = {name for names in request_model.ALLOMORPH_DEFINITIONS.values() for name in names}

    assert named == set(schemas.ALLOMORPHS)
    assert set(request_model.ALLOMORPH_DEFINITIONS) == set(schemas.POLYMERS)


# -- non-finite numbers ---------------------------------------------------------


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize(
    "template",
    [
        '{{"allomorph": "I-beta", "shape": "slab", "vacuum": {0}}}',
        '{{"allomorph": "I-beta", "shape": "slab", "slab_width": {0}}}',
        '{{"allomorph": "I-beta", "shape": "slab", "restraint_force": [1000, {0}, 0]}}',
    ],
)
def test_non_finite_numbers_are_refused(template: str, literal: str) -> None:
    request = json.loads(template.format(literal))

    with pytest.raises(ToolError) as refusal:
        validate_build_request(request)

    assert refusal.value.status == "refused"
    assert refusal.value.code == REQUEST_LIMIT_CODE
    assert "finite" in refusal.value.message


def test_non_finite_numbers_are_refused_without_the_schema() -> None:
    with pytest.raises(RequestLimitError, match="finite"):
        check_request_limits({**SLAB, "vacuum": float("nan")})


# -- ceilings at their exact boundaries -----------------------------------------


@pytest.mark.parametrize(
    ("base", "accepted", "refused"),
    [
        (UNIT_CELL, {"degree_polymerization": 10_000}, {"degree_polymerization": 10_001}),
        (UNIT_CELL, {"layers": 10_000}, {"layers": 10_001}),
        (UNIT_CELL, {"chains_per_layer": 10_000}, {"chains_per_layer": 10_001}),
        (UNIT_CELL, {"cells": [1_000, 1, 1]}, {"cells": [1_001, 1, 1]}),
        (UNIT_CELL, {"face": [100, -100, 0]}, {"face": [101, 0, 0]}),
        (UNIT_CELL, {"face": [100, -100, 0]}, {"face": [0, -101, 0]}),
        (UNIT_CELL, {"face": [0, 1, 0]}, {"face": [0, 0, 0]}),
        (UNIT_CELL, {"vacuum": 10_000}, {"vacuum": 10_000.5}),
        (UNIT_CELL, {"padding_x": 10_000}, {"padding_x": 10_001}),
        (UNIT_CELL, {"padding_y": 10_000}, {"padding_y": 10_001}),
        (UNIT_CELL, {"padding_longitudinal": 10_000}, {"padding_longitudinal": 10_001}),
        (UNIT_CELL, {"slab_length": 10_000}, {"slab_length": 10_001}),
        (
            UNIT_CELL,
            {"restraint_force": [1e9, 0, 0]},
            {"restraint_force": [1e9 + 1e3, 0, 0]},
        ),
        (UNIT_CELL, {"restraint_force": [0, 0, 1]}, {"restraint_force": [0, 0, 0]}),
        (UNIT_CELL, {"restraint_force": [0, 0, 1]}, {"restraint_force": [-1, 0, 1]}),
        (
            UNIT_CELL,
            {"restrain_chains": list(range(1, 10_001))},
            {"restrain_chains": list(range(1, 10_002))},
        ),
        (UNIT_CELL, {"restrain_layers": [10_000]}, {"restrain_layers": [10_001]}),
        (UNIT_CELL, {"fibril_profile": [1] * 256}, {"fibril_profile": [1] * 257}),
        (UNIT_CELL, {"fibril_profile": [1_000]}, {"fibril_profile": [1_001]}),
        # 4 repeat units per cell: 25,000 cells reach the 100,000-unit budget.
        (
            {"allomorph": "I-beta", "shape": "bulk"},
            {"cells": [25, 25, 40]},
            {"cells": [25, 25, 41]},
        ),
        (
            SLAB,
            {"layers": 100, "chains_per_layer": 100, "degree_polymerization": 10},
            {"layers": 100, "chains_per_layer": 100, "degree_polymerization": 12},
        ),
        (
            FIBRIL,
            {"fibril_model": "36-chain", "degree_polymerization": 2_776},
            {"fibril_model": "36-chain", "degree_polymerization": 2_778},
        ),
        (
            {"allomorph": "I-beta", "shape": "fibril", "chain_boundary": "periodic"},
            {"fibril_profile": [50, 50], "degree_polymerization": 1_000},
            {"fibril_profile": [50, 51], "degree_polymerization": 1_000},
        ),
    ],
)
def test_ceilings_hold_at_their_exact_boundaries(
    base: dict[str, Any], accepted: dict[str, Any], refused: dict[str, Any]
) -> None:
    assert validate_build_request({**base, **accepted})

    with pytest.raises(ToolError) as refusal:
        validate_build_request({**base, **refused})

    assert refusal.value.status == "refused"
    assert refusal.value.code == REQUEST_LIMIT_CODE


def test_cell_product_ceiling_is_named_before_the_budget() -> None:
    with pytest.raises(RequestLimitError, match="unit cells"):
        check_request_limits({**BULK, "cells": [1_000, 1_000, 2]})


@pytest.mark.parametrize("request_fields", [UNIT_CELL, BULK, SLAB, FIBRIL])
def test_ordinary_requests_pass_unchanged(request_fields: dict[str, Any]) -> None:
    assert validate_build_request(request_fields) == request_fields


def test_derived_schema_still_applies_the_ceilings() -> None:
    web_schema = {
        **schemas.BUILD_SCHEMA,
        "properties": {
            name: value
            for name, value in schemas.BUILD_SCHEMA["properties"].items()
            if name not in {"output", "overwrite", "detail"}
        },
    }

    with pytest.raises(ToolError, match="unknown argument"):
        validate_build_request({**BULK, "output": "builds/x"}, web_schema)
    with pytest.raises(ToolError) as refusal:
        validate_build_request({**BULK, "cells": [500, 500, 500]}, web_schema)
    assert refusal.value.code == REQUEST_LIMIT_CODE


# -- dimension-based slabs --------------------------------------------------------

_TRANSVERSE_FACES = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (3, 1), (2, -3)]
_SIZES = [(30.0, 20.0), (12.0, 40.0), (5.0, 5.0)]


def _slab_request(polymer: str, allomorph: str, face: list[int], **sizes: Any) -> dict[str, Any]:
    return {
        "polymer": polymer,
        "allomorph": allomorph,
        "shape": "slab",
        "face": face,
        "chain_boundary": "periodic",
        **sizes,
    }


@pytest.mark.parametrize(("polymer", "allomorph", "o6"), DEFINITIONS[:-1])
def test_slab_estimate_is_an_upper_bound_on_the_realized_slab(
    polymer: str, allomorph: str, o6: str | None
) -> None:
    """Sizes on both axes, and each mixed count-and-size form, for many faces."""
    definition = _definition(polymer, allomorph, o6)
    transverse = [axis for axis in range(3) if axis != definition.chain_axis]
    compared = 0
    for first, second in _TRANSVERSE_FACES:
        face = [0, 0, 0]
        face[transverse[0]], face[transverse[1]] = first, second
        for width, thickness in _SIZES:
            try:
                slab = build_slab_with_sizing(
                    definition,
                    MillerIndex(*face),
                    width=width,
                    thickness=thickness,
                    degree_polymerization=2,
                    vacuum=0.0,
                    chain_boundary="periodic",
                )
            except ValueError:
                continue
            layers = len(set(slab.layer_numbers))
            chains = len(set(slab.chain_numbers))
            per_layer = chains // layers
            both = _slab_request(
                polymer,
                allomorph,
                face,
                slab_width=width,
                slab_thickness=thickness,
                degree_polymerization=2,
            )
            width_only = _slab_request(
                polymer,
                allomorph,
                face,
                slab_width=width,
                layers=layers,
                degree_polymerization=2,
            )
            thickness_only = _slab_request(
                polymer,
                allomorph,
                face,
                chains_per_layer=per_layer,
                slab_thickness=thickness,
                degree_polymerization=2,
            )
            for request in (both, width_only, thickness_only):
                estimate = request_model.estimate_slab_chains(request)
                assert estimate is not None
                assert estimate[0] >= chains, (face, width, thickness, request)
            compared += 1
    assert compared >= 20


def test_slab_estimate_is_tight_for_an_ordinary_slab() -> None:
    definition = _definition("cellulose", "I-beta", None)
    slab = build_slab_with_sizing(
        definition,
        MillerIndex(1, 1, 0),
        width=60.0,
        thickness=60.0,
        length=60.0,
        vacuum=0.0,
        chain_boundary="periodic",
    )
    realized = slab.atom_count / definition.asymmetric_unit.residue_atom_count
    request = _slab_request(
        "cellulose", "I-beta", [1, 1, 0], slab_width=60.0, slab_thickness=60.0, slab_length=60.0
    )

    estimate = request_model.estimate_repeat_units(request)

    assert estimate is not None
    assert realized <= estimate <= 1.5 * realized


def test_slab_length_uses_the_same_rounding_as_the_builder() -> None:
    request = {**SLAB, "slab_length": 25.0}
    del request["degree_polymerization"]

    estimate = request_model.estimate_slab_chains(request)

    assert estimate == (SLAB["layers"] * SLAB["chains_per_layer"], 6)


def test_slab_preflight_never_constructs_a_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    from cellulose_forge import geometry  # noqa: PLC0415

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("request preflight must not construct a structure")

    for name in (
        "build_unit_cell",
        "build_bulk_crystal",
        "build_chain_parallel_slab",
        "build_slab_with_sizing",
        "build_slab_by_dimensions",
        "build_36_chain_fibril",
        "build_i_beta_profile_fibril",
    ):
        monkeypatch.setattr(geometry, name, fail)

    for request in (
        UNIT_CELL,
        BULK,
        SLAB,
        FIBRIL,
        _slab_request(
            "cellulose",
            "I-beta",
            [1, 1, 0],
            slab_width=30.0,
            slab_thickness=20.0,
            slab_length=40.0,
        ),
        _slab_request(
            "chitin", "alpha", [1, 0, 0], slab_width=30.0, layers=3, degree_polymerization=8
        ),
    ):
        check_request_limits(request)
        assert request_model.estimate_repeat_units(request) is not None


@pytest.mark.parametrize("face", [[1, 1, 0], [10, 9, 0], [100, 1, 0], [100, 99, 0]])
def test_slab_preflight_cost_does_not_depend_on_the_miller_indices(face: list[int]) -> None:
    request = _slab_request(
        "cellulose", "I-beta", face, slab_width=30.0, slab_thickness=20.0, slab_length=40.0
    )
    check_request_limits(request)  # load the crystal data once
    started = time.perf_counter()

    for _ in range(20):
        check_request_limits(request)

    assert (time.perf_counter() - started) / 20 < 0.05


def test_oversized_dimension_slab_is_refused() -> None:
    request = _slab_request(
        "cellulose",
        "I-beta",
        [1, 1, 0],
        slab_width=5_000.0,
        slab_thickness=5_000.0,
        slab_length=5_000.0,
    )

    with pytest.raises(RequestLimitError) as refusal:
        check_request_limits(request)

    assert str(MAXIMUM_REPEAT_UNITS) in refusal.value.message
    assert refusal.value.fix


def test_incomplete_or_unbuildable_slab_is_left_to_the_builder() -> None:
    assert request_model.estimate_repeat_units({"allomorph": "I-beta", "shape": "slab"}) is None
    off_axis = {**SLAB, "face": [0, 0, 1], "slab_width": 30.0}
    del off_axis["chains_per_layer"]

    assert request_model.slab_lattice(off_axis) is None
    assert request_model.estimate_repeat_units(off_axis) is None
    check_request_limits(off_axis)


def test_slab_lattice_matches_the_crystallographic_spacing() -> None:
    definition = _definition("cellulose", "I-beta", None)
    cell = definition.unit_cell

    lattice = request_model.slab_lattice({**SLAB, "face": [1, 0, 0]})

    assert lattice is not None
    assert lattice.chains_per_cell == 2
    assert lattice.surface_repeat == pytest.approx(cell.b)
    assert lattice.plane_period == pytest.approx(MillerIndex(1, 0, 0).spacing(cell))
    assert lattice.chain_area * 2 * cell.c == pytest.approx(cell.volume())


# -- MCP server -------------------------------------------------------------------


def _service(tmp_path: Path, calls: list[Any]) -> CelluloseForgeMCP:
    def runner(arguments: Any, _workspace: Path, _timeout: float) -> RunResult:
        calls.append(arguments)
        return RunResult(1, "", "the runner must not be reached")

    return CelluloseForgeMCP(ServerConfig(workspace=tmp_path / "workspace"), runner=runner)


@pytest.mark.parametrize(
    "oversized",
    [
        {**BULK, "cells": [1_000, 1_000, 1_000]},
        {**SLAB, "degree_polymerization": 10_001},
        {**SLAB, "vacuum": float("inf")},
        {**FIBRIL, "degree_polymerization": 9_000},
    ],
)
def test_mcp_refuses_oversized_requests_before_reserving(
    tmp_path: Path, oversized: dict[str, Any]
) -> None:
    calls: list[Any] = []
    service = _service(tmp_path, calls)

    response = service.call("build", oversized)

    assert response.is_error
    assert response.structured["status"] == "refused"
    assert response.structured["code"] == REQUEST_LIMIT_CODE
    assert calls == []
    assert service.workspace.read_state() == {"builds": {}, "reservations": {}}
    assert not (service.workspace.root / "builds").exists()


def test_direct_build_call_applies_the_ceilings(tmp_path: Path) -> None:
    calls: list[Any] = []
    service = _service(tmp_path, calls)

    with pytest.raises(ToolError) as refusal:
        service.build({**BULK, "cells": [1_000, 1_000, 1_000]})

    assert refusal.value.code == REQUEST_LIMIT_CODE
    assert calls == []


# -- per-shape form model ---------------------------------------------------------


def _keys(request: dict[str, Any]) -> list[str]:
    return [item.key for item in request_model.missing_requirements(request)]


@pytest.mark.parametrize(
    ("request_fields", "expected"),
    [
        (UNIT_CELL, []),
        (BULK, []),
        (SLAB, []),
        (FIBRIL, []),
        ({"allomorph": "I-beta", "shape": "bulk"}, ["bulk.cells"]),
        ({"allomorph": "I-beta", "shape": "crystal"}, ["bulk.cells"]),
        (
            {"allomorph": "I-beta", "shape": "slab"},
            ["slab.face", "slab.width", "slab.thickness", "slab.length", "chains.boundary"],
        ),
        (
            {"allomorph": "I-beta", "shape": "fibril"},
            ["fibril.model", "fibril.length", "chains.boundary"],
        ),
        ({**SLAB, "chain_boundary": "finite", "force_field": "charmm36"}, ["chains.padding"]),
        (
            {
                **SLAB,
                "chain_boundary": "finite",
                "force_field": "charmm36",
                "padding_longitudinal": 12,
            },
            [],
        ),
        ({**SLAB, "chain_boundary": "finite"}, []),
        ({**BULK, "force_field": "opls-aa"}, ["crystal.boundary"]),
        ({**BULK, "force_field": "openff"}, ["crystal.boundary"]),
        ({**BULK, "force_field": "glycam"}, ["crystal.boundary"]),
        ({**UNIT_CELL, "force_field": "glycam"}, ["crystal.boundary"]),
        ({**BULK, "force_field": "glycam", "chain_boundary": "periodic"}, []),
        ({**BULK, "force_field": "charmm36"}, []),
        (
            {
                "allomorph": "I-beta",
                "shape": "fibril",
                "fibril_model": "18-chain",
                "chain_boundary": "finite",
                "padding_longitudinal": 12,
                "force_field": "amoeba",
            },
            ["fibril.length"],
        ),
        (
            {
                **SLAB,
                "force_field": "amoeba",
                "chain_boundary": "finite",
                "padding_longitudinal": 12,
                "degree_polymerization": None,
                "slab_length": 30.0,
            },
            ["amoeba.length"],
        ),
        ({**SLAB, "restrain_chains": [1]}, ["restraints.force_field"]),
        ({**SLAB, "restrain_chains": [1], "force_field": "none"}, ["restraints.force_field"]),
    ],
)
def test_missing_requirements(request_fields: dict[str, Any], expected: list[str]) -> None:
    request = {name: value for name, value in request_fields.items() if value is not None}

    assert _keys(request) == expected


def test_assistant_questions_come_from_the_shared_model() -> None:
    request = {"allomorph": "I-beta", "shape": "slab"}

    assert assistant._buildability_questions(request) == request_model.missing_questions(request)


def test_form_model_is_serializable_and_names_only_schema_fields() -> None:
    model = request_model.form_model()
    properties = set(schemas.BUILD_SCHEMA["properties"])

    assert json.loads(json.dumps(model)) == model
    assert set(model["shapes"]) == set(schemas.SHAPES)
    assert model["limits"] == request_model.RESOURCE_LIMITS
    for shape, entry in model["shapes"].items():
        assert set(entry["fields"]) <= properties, shape
        assert set(entry["chain_boundaries"]) <= {"finite", "periodic"}
        for pair in entry["exclusive"]:
            assert set(pair) <= set(entry["fields"]), shape
        for requirement in entry["requirements"]:
            assert set(requirement["any_of"]) <= properties, requirement["key"]
            assert requirement["question"].endswith("?")
    keys = [item.key for item in request_model.REQUIREMENTS]
    assert len(keys) == len(set(keys))


def test_inapplicable_fields_are_reported() -> None:
    stale = {**FIBRIL, "cells": [2, 2, 2], "face": [1, 1, 0], "layers": 3}

    assert request_model.inapplicable_fields(stale) == ("cells", "face", "layers")
    assert request_model.inapplicable_fields(SLAB) == ()
    assert request_model.inapplicable_fields({**BULK, "padding_x": 5}) == ("padding_x",)


def _cli_arguments(request: dict[str, Any], output: Path) -> list[str]:
    arguments = ["build"]
    for name, value in request.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, list):
            arguments.extend((flag, *(str(item) for item in value)))
        else:
            arguments.extend((flag, str(value)))
    return [*arguments, "--output", str(output / "structure.pdb")]


@pytest.mark.parametrize("complete", [BULK, SLAB, FIBRIL], ids=["bulk", "slab", "fibril"])
def test_cli_refuses_exactly_what_the_form_model_calls_missing(
    complete: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Coordinate-only agreement between the shared model and the real CLI."""
    assert _keys(complete) == []
    assert cli.main(_cli_arguments(complete, tmp_path / "complete")) == 0
    requirements = [
        item
        for item in request_model.REQUIREMENTS
        if complete["shape"] in item.shapes and item.condition == "always"
    ]
    assert requirements

    for index, requirement in enumerate(requirements):
        partial = {
            name: value for name, value in complete.items() if name not in requirement.any_of
        }
        assert _keys(partial) == [requirement.key]
        with pytest.raises(SystemExit) as stopped:
            cli.main(_cli_arguments(partial, tmp_path / f"partial_{index}"))
        assert stopped.value.code == 2, requirement.key
    capsys.readouterr()


@pytest.mark.parametrize("force_field", ["opls-aa", "openff"])
def test_cli_refuses_a_force_field_crystal_without_a_stated_boundary(
    force_field: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    request = {**BULK, "force_field": force_field}
    assert _keys(request) == ["crystal.boundary"]
    arguments = _cli_arguments(request, tmp_path)
    arguments[-1] = str(tmp_path / "out")

    with pytest.raises(SystemExit) as stopped:
        cli.main(arguments)

    assert stopped.value.code == 2
    assert "periodic chains" in capsys.readouterr().err


# -- chat assistant ---------------------------------------------------------------


def test_chat_asks_for_and_accepts_the_crystal_boundary() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("cellulose I-beta bulk crystal 2x2x2 with OPLS-AA for GROMACS")

    questions = assistant._buildability_questions(session.fields)
    assert len(questions) == 1
    assert "periodic" in questions[0]

    session.add("periodic")

    assert session.fields["chain_boundary"] == "periodic"
    assert assistant._buildability_questions(session.fields) == ()


def test_chat_does_not_take_a_bare_boundary_for_a_coordinate_only_crystal() -> None:
    session = assistant.ChatSession(turns=[])
    session.add("cellulose I-beta bulk crystal 2x2x2")

    assert assistant._short_answer_fields("periodic", session.fields) == {}


def test_chat_refuses_an_oversized_request_before_the_model_is_contacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("the model must not be contacted for an oversized request")

    monkeypatch.setattr(assistant.urllib.request, "urlopen", fail_if_called)

    with pytest.raises(assistant.AssistantError, match="repeat units"):
        assistant.propose_with_ollama(
            "Build a coordinate-only cellulose I-beta bulk crystal with 500x500x4 cells",
            require_buildable=True,
        )


def test_model_output_cannot_exceed_the_ceilings() -> None:
    proposal = {
        "schema_version": assistant.SCHEMA_VERSION,
        "request": {**BULK, "cells": [1_000, 1_000, 1_000]},
        "assumptions": [],
        "questions": [],
    }

    with pytest.raises(assistant.AssistantError, match="unit cells"):
        assistant.validate_proposal(proposal, model="test")
