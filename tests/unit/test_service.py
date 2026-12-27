"""The shared command-line preview and request review used by every adapter.

The preview must reproduce the flags the MCP build path really passes, while
replacing the server-owned output location and every launch-time parameter
source with a documented placeholder. The review payload must report the same
normalized request, requirements, limitations and refusals that the builder
would, without constructing anything.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge import cli, service
from cellulose_forge.mcp_server import schemas
from cellulose_forge.mcp_server.core import (
    CelluloseForgeMCP,
    ServerConfig,
    ToolError,
    normalize_build_request,
)
from cellulose_forge.request_model import missing_requirements

UNIT: dict[str, Any] = {"allomorph": "I-beta", "shape": "unit-cell"}
BULK: dict[str, Any] = {"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2]}
SLAB: dict[str, Any] = {
    "allomorph": "I-beta",
    "shape": "slab",
    "face": [1, 1, 0],
    "chains_per_layer": 2,
    "layers": 2,
    "degree_polymerization": 4,
    "chain_boundary": "finite",
}
FIBRIL: dict[str, Any] = {
    "allomorph": "I-beta",
    "shape": "fibril",
    "fibril_model": "18-chain",
    "degree_polymerization": 4,
    "chain_boundary": "finite",
}

# One value for every field a web form may send, so a new schema field fails
# this module until the preview is known to carry it.
FIELD_VALUES: dict[str, Any] = {
    "polymer": "cellulose",
    "allomorph": "I-beta",
    "shape": "slab",
    "cells": [2, 2, 2],
    "face": [1, 1, 0],
    "layers": 2,
    "chains_per_layer": 3,
    "degree_polymerization": 4,
    "fibril_model": "18-chain",
    "fibril_profile": [2, 3, 2],
    "chain_boundary": "finite",
    "slab_width": 20.0,
    "slab_thickness": 15.0,
    "slab_length": 30.0,
    "vacuum": 10.0,
    "padding_x": 5.0,
    "padding_y": 6.0,
    "padding_longitudinal": 12.0,
    "o6_conformation": "major",
    "force_field": "charmm36",
    "engines": ["gromacs", "namd"],
    "restrain_chains": [1, 2],
    "restrain_layers": [1],
    "restrain_atom_names": ["C1", "O6"],
    "restraint_force": [1000.0, 500.0, 0.0],
}


def arguments_of(request: dict[str, Any]) -> list[str]:
    return list(service.cli_preview(request).arguments)


def values_after(arguments: list[str], flag: str, count: int = 1) -> list[str]:
    """The ``count`` values that follow ``flag``."""
    position = arguments.index(flag)
    return arguments[position + 1 : position + 1 + count]


def real_config(tmp_path: Path) -> ServerConfig:
    """A launch configuration whose locations are real local paths."""
    return ServerConfig(
        workspace=tmp_path / "workspace",
        charmm_parameter_file=tmp_path / "par_all36_carb.prm",
        charmm_force_field_directory=tmp_path / "charmm36.ff",
        drude_toppar_directory=tmp_path / "toppar_drude_2023",
        amoeba_source_directory=tmp_path / "amoeba_source",
        tleap_executable=str(tmp_path / "bin" / "tleap"),
        parmed_python=str(tmp_path / "bin" / "parmed-python"),
        openmm_python=str(tmp_path / "bin" / "openmm-python"),
    )


# -- the command-line preview -------------------------------------------------


def test_coordinate_only_preview_writes_one_placeholder_structure() -> None:
    arguments = arguments_of(UNIT)

    assert arguments[:2] == [service.CLI_PROGRAM, service.CLI_SUBCOMMAND]
    assert values_after(arguments, "--force-field") == ["none"]
    assert values_after(arguments, "--output") == [f"{service.OUTPUT_PLACEHOLDER}/structure.pdb"]
    assert "--md-engine" not in arguments


def test_force_field_preview_writes_into_the_placeholder_directory() -> None:
    arguments = arguments_of({**BULK, "force_field": "charmm36", "chain_boundary": "periodic"})

    assert values_after(arguments, "--output") == [service.OUTPUT_PLACEHOLDER]


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        pytest.param(UNIT, [], id="coordinate-only"),
        pytest.param(
            {**SLAB, "force_field": "charmm36", "padding_longitudinal": 12},
            [("--charmm-force-field-directory", service.CHARMM_DIRECTORY_PLACEHOLDER)],
            id="charmm36",
        ),
        pytest.param(
            {
                **SLAB,
                "force_field": "charmm36",
                "engines": ["gromacs", "namd"],
                "padding_longitudinal": 12,
            },
            [
                ("--charmm-parameter-file", service.CHARMM_PARAMETER_PLACEHOLDER),
                ("--charmm-force-field-directory", service.CHARMM_DIRECTORY_PLACEHOLDER),
            ],
            id="charmm36-namd",
        ),
        pytest.param(
            {**SLAB, "force_field": "glycam", "padding_longitudinal": 12},
            [
                ("--tleap-executable", service.TLEAP_PLACEHOLDER),
                ("--parmed-python", service.PARMED_PYTHON_PLACEHOLDER),
            ],
            id="glycam",
        ),
        pytest.param(
            {**SLAB, "force_field": "openff", "padding_longitudinal": 12},
            [],
            id="openff",
        ),
        pytest.param(
            {
                **SLAB,
                "force_field": "openff",
                "engines": ["lammps"],
                "padding_longitudinal": 12,
            },
            [("--openmm-python", service.OPENMM_PYTHON_PLACEHOLDER)],
            id="openff-lammps",
        ),
        pytest.param(
            {**SLAB, "force_field": "opls-aa", "padding_longitudinal": 12},
            [],
            id="opls-aa",
        ),
        pytest.param(
            {**SLAB, "force_field": "opls-aa-sei", "padding_longitudinal": 12},
            [],
            id="opls-aa-sei",
        ),
        pytest.param(
            {**SLAB, "force_field": "charmm-drude", "padding_longitudinal": 12},
            [
                ("--charmm-parameter-file", service.CHARMM_PARAMETER_PLACEHOLDER),
                ("--drude-toppar-directory", service.DRUDE_TOPPAR_PLACEHOLDER),
            ],
            id="charmm-drude",
        ),
        pytest.param(
            {**FIBRIL, "force_field": "amoeba", "padding_longitudinal": 12},
            [
                ("--amoeba-source-directory", service.AMOEBA_SOURCE_PLACEHOLDER),
                ("--openmm-python", service.OPENMM_PYTHON_PLACEHOLDER),
            ],
            id="amoeba",
        ),
    ],
)
def test_launch_time_locations_appear_only_as_placeholders(
    request_: dict[str, Any], expected: list[tuple[str, str]]
) -> None:
    arguments = arguments_of(request_)

    for flag, placeholder in expected:
        assert values_after(arguments, flag) == [placeholder]
    shown = {flag for flag, _placeholder in expected}
    for flag in (
        "--charmm-parameter-file",
        "--charmm-force-field-directory",
        "--drude-toppar-directory",
        "--amoeba-source-directory",
        "--tleap-executable",
        "--parmed-python",
        "--openmm-python",
    ):
        assert flag in arguments if flag in shown else flag not in arguments


@pytest.mark.parametrize(
    ("force_field", "engines"),
    [("none", []), ("glycam", ["gromacs"]), ("charmm-drude", ["namd"]), ("amoeba", ["openmm"])],
)
def test_the_preview_uses_the_builder_default_engines(force_field: str, engines: list[str]) -> None:
    """The defaults the builder applies when a request names no engine."""
    request = {**FIBRIL, "force_field": force_field, "padding_longitudinal": 12}
    arguments = arguments_of(request)

    previewed = [
        arguments[position + 1] for position, item in enumerate(arguments) if item == "--md-engine"
    ]
    assert previewed == engines
    assert normalize_build_request(request)["engines"] == engines


def test_repeated_engines_are_preserved_in_order() -> None:
    request = {
        **SLAB,
        "force_field": "charmm36",
        "engines": ["gromacs", "openmm", "namd"],
        "padding_longitudinal": 12,
    }

    arguments = arguments_of(request)

    assert [
        arguments[position + 1] for position, item in enumerate(arguments) if item == "--md-engine"
    ] == ["gromacs", "openmm", "namd"]


def test_fibril_profile_is_previewed_as_one_comma_separated_value() -> None:
    request = {key: value for key, value in FIBRIL.items() if key != "fibril_model"}
    arguments = arguments_of({**request, "fibril_profile": [2, 3, 4, 4, 3, 2]})

    assert values_after(arguments, "--fibril-profile") == ["2,3,4,4,3,2"]
    assert "--fibril-model" not in arguments


def test_restraint_force_components_and_selectors_are_preserved() -> None:
    request = {
        **SLAB,
        "force_field": "charmm36",
        "padding_longitudinal": 12,
        "restrain_layers": [1, 2, 3],
        "restrain_atom_names": ["C1", "O6"],
        "restraint_force": [1000.0, 500.0, 0.0],
    }

    arguments = arguments_of(request)

    assert values_after(arguments, "--restraint-force", 3) == ["1000.0", "500.0", "0.0"]
    assert values_after(arguments, "--restrain-layers", 3) == ["1", "2", "3"]
    assert values_after(arguments, "--restrain-atom-names", 2) == ["C1", "O6"]


def test_every_supported_request_field_reaches_the_preview() -> None:
    fields = set(service.web_build_schema()["properties"])
    assert set(FIELD_VALUES) == fields, "a new request field needs a preview expectation"

    arguments = arguments_of(dict(FIELD_VALUES))

    for name, value in FIELD_VALUES.items():
        if name == "engines":
            continue
        flag = "--" + name.replace("_", "-")
        expected = (
            [",".join(str(item) for item in value)]
            if name == "fibril_profile"
            else [str(item) for item in value]
            if isinstance(value, list)
            else [str(value)]
        )
        assert values_after(arguments, flag, len(expected)) == expected, name


def test_the_preview_omits_the_fields_the_local_server_owns() -> None:
    arguments = arguments_of(
        {**UNIT, "output": "builds/secret", "overwrite": True, "detail": "full"}
    )

    assert "--overwrite" not in arguments
    assert "--detail" not in arguments
    assert values_after(arguments, "--output") == [f"{service.OUTPUT_PLACEHOLDER}/structure.pdb"]
    assert "secret" not in service.cli_preview({**UNIT, "output": "builds/secret"}).display


@pytest.mark.parametrize(
    "request_",
    [
        pytest.param(UNIT, id="unit-cell"),
        pytest.param(BULK, id="bulk"),
        pytest.param({**BULK, "shape": "crystal"}, id="crystal"),
        pytest.param({**SLAB, "force_field": "glycam", "padding_longitudinal": 12}, id="slab"),
        pytest.param(
            {**FIBRIL, "force_field": "charmm-drude", "padding_longitudinal": 12}, id="fibril"
        ),
    ],
)
def test_no_preview_discloses_a_real_location(request_: dict[str, Any], tmp_path: Path) -> None:
    preview = service.cli_preview(request_)
    local = CelluloseForgeMCP(config=real_config(tmp_path))
    real = local._cli_arguments(normalize_build_request(request_), tmp_path / "staging")

    for argument in preview.arguments:
        assert not argument.startswith("/"), argument
        assert not argument.startswith("~"), argument
    for secret in (str(tmp_path), str(Path.home()), str(Path.cwd())):
        assert secret not in preview.display
    # Every location the configured server would really pass is withheld.
    assert any(str(tmp_path) in argument for argument in real)
    assert {argument for argument in real if str(tmp_path) in argument}.isdisjoint(
        preview.arguments
    )


def test_the_preview_is_identical_for_every_launch_configuration(tmp_path: Path) -> None:
    request = {**SLAB, "force_field": "glycam", "engines": ["gromacs", "namd"]}
    request["padding_longitudinal"] = 12
    bare = CelluloseForgeMCP(config=ServerConfig(workspace=tmp_path / "bare"))
    configured = CelluloseForgeMCP(config=real_config(tmp_path))

    first = service.cli_preview(request)
    second = service.cli_preview(dict(reversed(list(request.items()))))

    assert first == second
    # The two servers disagree; the preview depends on neither of them.
    normalized = normalize_build_request(request)
    assert bare._cli_arguments(normalized, tmp_path) != configured._cli_arguments(
        normalized, tmp_path
    )


def test_the_preview_uses_the_builders_own_flag_mapping(tmp_path: Path) -> None:
    """The MCP build path and the preview share one request-to-flag mapping."""
    request = {**SLAB, "force_field": "charmm36", "engines": ["gromacs", "namd"]}
    request["padding_longitudinal"] = 12
    server = CelluloseForgeMCP(config=service.PREVIEW_CONFIG)

    preview = service.cli_preview(request)

    assert list(preview.arguments[2:]) == server._cli_arguments(
        normalize_build_request(request), Path(service.OUTPUT_PLACEHOLDER)
    )


def test_the_display_string_is_safely_quoted() -> None:
    preview = service.cli_preview({**SLAB, "force_field": "glycam", "padding_longitudinal": 12})

    assert shlex.split(preview.display) == list(preview.arguments)
    assert f"'{service.OUTPUT_PLACEHOLDER}'" in preview.display
    assert preview.display.startswith("cellulose-forge build ")


def test_previewing_never_starts_a_process(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("a preview must never execute anything")

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(subprocess, "Popen", fail)
    monkeypatch.setattr("os.system", fail)

    assert service.cli_preview({**SLAB, "force_field": "charmm36"}).arguments


def test_the_used_placeholders_are_documented() -> None:
    preview = service.cli_preview({**SLAB, "force_field": "glycam", "padding_longitudinal": 12})
    payload = preview.as_dict()

    tokens = [entry["token"] for entry in payload["placeholders"]]
    assert tokens == [
        service.OUTPUT_PLACEHOLDER,
        service.TLEAP_PLACEHOLDER,
        service.PARMED_PYTHON_PLACEHOLDER,
    ]
    assert all(entry["note"] for entry in payload["placeholders"])
    for argument in payload["arguments"]:
        if "<" in argument:
            assert argument in service.PLACEHOLDER_NOTES, argument


def test_a_previewed_coordinate_only_command_builds(tmp_path: Path) -> None:
    """The previewed arguments build once the output placeholder is resolved."""
    preview = service.cli_preview(BULK)
    resolved = [
        argument.replace(service.OUTPUT_PLACEHOLDER, str(tmp_path / "build"))
        for argument in preview.arguments[1:]
    ]

    assert cli.main(resolved) == 0
    assert (tmp_path / "build" / "structure.pdb").is_file()


# -- the review payload --------------------------------------------------------


@pytest.mark.parametrize(
    "request_",
    [
        pytest.param(UNIT, id="unit-cell"),
        pytest.param(BULK, id="bulk"),
        pytest.param({**BULK, "shape": "crystal"}, id="crystal"),
        pytest.param(SLAB, id="slab"),
        pytest.param(FIBRIL, id="fibril"),
        pytest.param(
            {"allomorph": "alpha", "polymer": "chitin", "shape": "unit-cell"}, id="chitin"
        ),
        pytest.param({"allomorph": "I", "polymer": "mannan", "shape": "unit-cell"}, id="mannan"),
        pytest.param(
            {**SLAB, "force_field": "charmm36", "padding_longitudinal": 12}, id="charmm36"
        ),
        pytest.param({**SLAB, "force_field": "glycam", "padding_longitudinal": 12}, id="glycam"),
        pytest.param({**SLAB, "force_field": "openff", "padding_longitudinal": 12}, id="openff"),
        pytest.param({**SLAB, "force_field": "opls-aa", "padding_longitudinal": 12}, id="opls-aa"),
        pytest.param(
            {**SLAB, "force_field": "charmm-drude", "padding_longitudinal": 12}, id="charmm-drude"
        ),
        pytest.param({**FIBRIL, "force_field": "amoeba", "padding_longitudinal": 12}, id="amoeba"),
    ],
)
def test_a_complete_request_is_reviewed_as_ok(request_: dict[str, Any]) -> None:
    payload = service.review_build_request(request_)

    assert payload["status"] == "ok"
    assert payload["requirements"] == []
    assert payload["request"] == normalize_build_request(request_)
    assert payload["cli"]["display"].startswith("cellulose-forge build ")
    assert payload["cli"]["arguments"] == list(service.cli_preview(request_).arguments)


@pytest.mark.parametrize(
    ("request_", "keys"),
    [
        pytest.param({"allomorph": "I-beta", "shape": "bulk"}, ["bulk.cells"], id="bulk-cells"),
        pytest.param(
            {"allomorph": "I-beta", "shape": "slab"},
            ["slab.face", "slab.width", "slab.thickness", "slab.length", "chains.boundary"],
            id="empty-slab",
        ),
        pytest.param(
            {key: value for key, value in SLAB.items() if key != "face"},
            ["slab.face"],
            id="slab-face",
        ),
        pytest.param(
            {key: value for key, value in FIBRIL.items() if key != "fibril_model"},
            ["fibril.model"],
            id="fibril-model",
        ),
        pytest.param({**SLAB, "force_field": "charmm36"}, ["chains.padding"], id="finite-padding"),
        pytest.param(
            {key: value for key, value in FIBRIL.items() if key != "degree_polymerization"}
            | {"force_field": "amoeba", "padding_longitudinal": 12},
            ["fibril.length"],
            id="amoeba-length",
        ),
    ],
)
def test_an_incomplete_request_is_reviewed_without_a_command(
    request_: dict[str, Any], keys: list[str]
) -> None:
    payload = service.review_build_request(request_)

    assert payload["status"] == "incomplete"
    assert [item["key"] for item in payload["requirements"]] == keys
    assert all(item["question"].endswith("?") for item in payload["requirements"])
    assert all(item["any_of"] for item in payload["requirements"])
    assert payload["cli"] is None
    assert payload["request"] == normalize_build_request(request_)


def test_a_crystal_force_field_without_a_boundary_is_refused_not_questioned() -> None:
    """The form model asks for this boundary; the builder refuses it outright.

    A form must therefore send ``chain_boundary`` with these force fields
    instead of waiting for a question. The requirement key stays available from
    the shared form model.
    """
    request = {**BULK, "force_field": "openff"}
    assert [item.key for item in missing_requirements(request)] == ["crystal.boundary"]

    with pytest.raises(ToolError, match="periodic chains"):
        service.review_build_request(request)

    stated = service.review_build_request({**request, "chain_boundary": "periodic"})
    assert stated["status"] == "ok"


@pytest.mark.parametrize(
    ("request_", "code"),
    [
        pytest.param(
            {**UNIT, "polymer": "mannan", "allomorph": "I", "force_field": "glycam"},
            "CF_REQUEST_SCOPE",
            id="mannan-force-field",
        ),
        pytest.param(
            {**SLAB, "force_field": "amoeba", "chain_boundary": "periodic"},
            "CF_CHAIN_BOUNDARY_SCOPE",
            id="amoeba-periodic",
        ),
        pytest.param(
            {**BULK, "force_field": "charmm-drude", "chain_boundary": "finite"},
            "CF_POLARIZABLE_SCOPE",
            id="drude-bulk",
        ),
        pytest.param(
            {**BULK, "force_field": "charmm-drude", "chain_boundary": "periodic"},
            "CF_CHAIN_BOUNDARY_SCOPE",
            id="drude-periodic",
        ),
        pytest.param(
            {**SLAB, "force_field": "charmm36", "engines": ["amber"]},
            "CF_ENGINE_FORCE_FIELD_MISMATCH",
            id="engine-mismatch",
        ),
        pytest.param({**BULK, "vacuum": 10}, "CF_REQUEST_SCOPE", id="ignored-field"),
        pytest.param({**BULK, "cells": [2, 2, 3001]}, "CF_REQUEST_LIMIT", id="oversized"),
        pytest.param({**SLAB, "slab_width": float("inf")}, "CF_REQUEST_LIMIT", id="non-finite"),
        pytest.param({**SLAB, "face": [0, 0, 0]}, "CF_REQUEST_LIMIT", id="zero-face"),
        pytest.param({**SLAB, "chains_per_layer": 3}, "CF_REQUEST_SCOPE", id="odd-chains"),
        pytest.param({**UNIT, "allomorph": "alpha"}, "CF_REQUEST_SCOPE", id="wrong-allomorph"),
    ],
)
def test_a_refused_request_carries_the_builders_code(request_: dict[str, Any], code: str) -> None:
    with pytest.raises(ToolError) as refused:
        service.review_build_request(request_)

    assert refused.value.status == "refused"
    assert refused.value.code == code


def test_server_owned_fields_are_refused_by_the_web_schema() -> None:
    for field in sorted(service.SERVER_OWNED_BUILD_FIELDS):
        value: Any = True if field == "overwrite" else "summary" if field == "detail" else "out"
        with pytest.raises(ToolError, match="unknown argument"):
            service.review_build_request({**UNIT, field: value})


def test_values_the_builder_ignores_are_refused_by_default_only() -> None:
    """Interactive forms stay strict; the builder's own policy stays available."""
    with pytest.raises(ToolError) as refused:
        service.review_build_request({**BULK, "vacuum": 10})
    assert "bulk requests do not take: vacuum" in refused.value.message

    relaxed = service.review_build_request({**BULK, "vacuum": 10}, refuse_ignored_fields=False)
    assert relaxed["status"] == "ok"


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        pytest.param(UNIT, {"unit_cell_coordinate_only"}, id="unit-cell"),
        pytest.param(
            {**UNIT, "polymer": "mannan", "allomorph": "I"},
            {"mannan_coordinate_only"},
            id="mannan",
        ),
        pytest.param(
            {**UNIT, "polymer": "chitin", "allomorph": "alpha"}, {"chitin_scope"}, id="chitin"
        ),
        pytest.param(
            {**SLAB, "force_field": "glycam", "engines": ["amber"], "padding_longitudinal": 12},
            {"amber_finite_glycam_only"},
            id="amber",
        ),
        pytest.param(
            {
                **SLAB,
                "force_field": "charmm36",
                "engines": ["gromacs", "namd"],
                "padding_longitudinal": 12,
            },
            {"namd_charmm_only"},
            id="namd",
        ),
        pytest.param(
            {**SLAB, "force_field": "charmm-drude", "padding_longitudinal": 12},
            {"drude_scope", "polarizable_stability_scope"},
            id="drude",
        ),
        pytest.param(
            {**FIBRIL, "force_field": "amoeba", "padding_longitudinal": 12},
            {"amoeba_scope", "polarizable_stability_scope"},
            id="amoeba",
        ),
    ],
)
def test_the_review_reports_the_registry_limitations(
    request_: dict[str, Any], expected: set[str]
) -> None:
    payload = service.review_build_request(request_)

    codes = {item["code"] for item in payload["limitations"]}
    assert expected <= codes
    # Every build carries the general limits, with the wording for a person.
    assert {"polymer_only", "inputs_not_production", "launch_configuration"} <= codes
    assert all(item["summary"] for item in payload["limitations"])
    assert {item["code"] for item in payload["limitations"] if item["general"]} == {
        "polymer_only",
        "inputs_not_production",
        "launch_configuration",
    }
    assert "An agent" not in str(payload["limitations"])


def test_engine_limitations_are_left_out_when_the_engine_is_not_requested() -> None:
    payload = service.review_build_request(
        {**SLAB, "force_field": "charmm36", "padding_longitudinal": 12}
    )

    assert "namd_charmm_only" not in {item["code"] for item in payload["limitations"]}


@pytest.mark.parametrize("force_field", ["openff", "opls-aa", "opls-aa-sei"])
@pytest.mark.parametrize("shape", ["slab", "bulk", "crystal"])
def test_the_review_never_calls_a_force_field_experimental(force_field: str, shape: str) -> None:
    request_ = (
        {**SLAB, "force_field": force_field, "padding_longitudinal": 12}
        if shape == "slab"
        else {
            **BULK,
            "shape": shape,
            "force_field": force_field,
            "chain_boundary": "periodic",
        }
    )
    payload = service.review_build_request(request_)

    assert "experimental" not in str(payload).lower()


def test_reviewing_writes_nothing_and_creates_no_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    for request_ in (UNIT, BULK, SLAB, FIBRIL, {"allomorph": "I-beta", "shape": "slab"}):
        service.review_build_request(dict(request_))
    with pytest.raises(ToolError):
        service.review_build_request({**BULK, "vacuum": 10})

    assert list(tmp_path.iterdir()) == []


def test_the_web_schema_is_the_build_schema_without_server_owned_fields() -> None:
    schema = service.web_build_schema()

    assert set(schema["properties"]) == set(schemas.BUILD_SCHEMA["properties"]) - {
        "output",
        "overwrite",
        "detail",
    }
    assert schema["required"] == ["allomorph", "shape"]
    assert schema["additionalProperties"] is False
