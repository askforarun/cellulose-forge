"""The shared preflight and the command-line builder must agree.

Each request is given to ``preflight_build_request`` and to ``cli.main``. A
request the preflight accepts as complete must build; a request the builder
refuses must be refused by the preflight, with the builder's code when it has
one. The only allowed difference is the documented stricter rule for values
the builder silently ignores.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge import cli
from cellulose_forge.mcp_server.core import ToolError, preflight_build_request
from cellulose_forge.request_model import missing_requirements

SLAB = {
    "allomorph": "I-beta",
    "shape": "slab",
    "face": [1, 1, 0],
    "chains_per_layer": 2,
    "layers": 2,
    "degree_polymerization": 4,
    "chain_boundary": "finite",
}
FIBRIL = {
    "allomorph": "I-beta",
    "shape": "fibril",
    "fibril_model": "18-chain",
    "degree_polymerization": 2,
    "chain_boundary": "finite",
}
BULK = {"allomorph": "I-beta", "shape": "bulk", "cells": [1, 1, 1]}
UNIT = {"allomorph": "I-beta", "shape": "unit-cell"}
DRUDE = {**SLAB, "force_field": "charmm-drude", "padding_longitudinal": 12}
AMOEBA = {**SLAB, "force_field": "amoeba", "padding_longitudinal": 12}

ACCEPTED: list[dict[str, Any]] = [
    UNIT,
    BULK,
    SLAB,
    FIBRIL,
    {**SLAB, "chain_boundary": "periodic"},
    {**SLAB, "chain_boundary": "periodic", "padding_longitudinal": 0},
    {**SLAB, "face": [1, 0, 0]},
    {**SLAB, "face": [1, -1, 0], "chains_per_layer": 3},
    {**SLAB, "allomorph": "I-alpha", "face": [0, 1, 0], "chains_per_layer": 3},
    {**SLAB, "allomorph": "II", "face": [0, 1, 0]},
    {**SLAB, "vacuum": 10, "padding_longitudinal": 5},
    {**FIBRIL, "fibril_model": "36-chain", "allomorph": "II"},
    {**FIBRIL, "fibril_model": "36-chain", "allomorph": "I-alpha"},
    {**FIBRIL, "fibril_model": "24-chain", "chain_boundary": "periodic"},
    {
        "allomorph": "I-beta",
        "shape": "fibril",
        "fibril_profile": [2, 3, 2],
        "degree_polymerization": 2,
        "chain_boundary": "finite",
    },
    {**FIBRIL, "padding_x": 5, "padding_y": 5, "padding_longitudinal": 5},
    {"polymer": "chitin", "allomorph": "alpha", "shape": "unit-cell"},
    {"polymer": "chitin", "allomorph": "alpha", "shape": "unit-cell", "o6_conformation": "minor"},
    {"polymer": "mannan", "allomorph": "I", "shape": "bulk", "cells": [1, 1, 1]},
    {**BULK, "chain_boundary": "periodic"},
]

REFUSED: list[dict[str, Any]] = [
    {"allomorph": "alpha", "shape": "unit-cell"},
    {**UNIT, "o6_conformation": "minor"},
    {"polymer": "chitin", "allomorph": "beta", "shape": "unit-cell", "o6_conformation": "minor"},
    {**BULK, "chain_boundary": "finite"},
    {**UNIT, "cells": [1, 1, 1]},
    {**UNIT, "padding_longitudinal": 5},
    {**BULK, "padding_x": 5},
    {**SLAB, "cells": [1, 1, 1]},
    {**SLAB, "padding_x": 5},
    {**SLAB, "chain_boundary": "periodic", "padding_longitudinal": 5},
    {**SLAB, "degree_polymerization": 3},
    {**SLAB, "face": [0, 0, 1]},
    {**SLAB, "face": [1, 1, 1]},
    {**SLAB, "face": [0, 0, 0]},
    {**SLAB, "chains_per_layer": 3},
    {**SLAB, "face": [-1, -1, 0], "chains_per_layer": 3},
    {**SLAB, "slab_width": 20},
    {**SLAB, "slab_thickness": 20},
    {**SLAB, "slab_length": 20},
    {**FIBRIL, "fibril_profile": [2, 3, 2]},
    {**FIBRIL, "degree_polymerization": 3},
    {**FIBRIL, "allomorph": "II"},
    {**FIBRIL, "fibril_model": "36-chain", "allomorph": "III-I"},
    {**FIBRIL, "chain_boundary": "periodic", "padding_longitudinal": 5},
    {**FIBRIL, "layers": 2},
    {**FIBRIL, "face": [1, 1, 0]},
    {**FIBRIL, "cells": [1, 1, 1]},
    {
        "allomorph": "I-beta",
        "shape": "fibril",
        "fibril_profile": [9, 9, 9],
        "degree_polymerization": 2,
        "chain_boundary": "finite",
    },
    {
        "allomorph": "I-beta",
        "shape": "fibril",
        "fibril_profile": [1] * 9,
        "degree_polymerization": 2,
        "chain_boundary": "finite",
    },
    {
        "polymer": "chitin",
        "allomorph": "alpha",
        **{k: v for k, v in FIBRIL.items() if k != "allomorph"},
    },
    {
        "polymer": "mannan",
        "allomorph": "I",
        "shape": "unit-cell",
        "force_field": "glycam",
        "chain_boundary": "periodic",
    },
    {"polymer": "mannan", "allomorph": "I", **{k: v for k, v in SLAB.items() if k != "allomorph"}},
    {**BULK, "chain_boundary": "periodic", "force_field": "glycam", "engines": ["namd"]},
    {**BULK, "engines": ["gromacs"]},
    {**SLAB, "force_field": "glycam", "padding_longitudinal": 1},
    {**SLAB, "force_field": "openff", "engines": ["lammps"], "padding_longitudinal": 12},
    {
        "polymer": "chitin",
        "allomorph": "alpha",
        **{k: v for k, v in SLAB.items() if k != "allomorph"},
        "force_field": "opls-aa",
        "padding_longitudinal": 12,
    },
    {**FIBRIL, "force_field": "charmm-drude", "padding_longitudinal": 12, "engines": ["lammps"]},
    {**BULK, "force_field": "opls-aa"},
    {**BULK, "force_field": "openff", "chain_boundary": "finite"},
    {**DRUDE, "chain_boundary": "periodic", "padding_longitudinal": 0},
    {**DRUDE, "engines": ["gromacs"]},
    {**BULK, "force_field": "charmm-drude", "chain_boundary": "periodic"},
    {**AMOEBA, "engines": ["gromacs"]},
    {**AMOEBA, "chain_boundary": "periodic", "padding_longitudinal": 0},
    {**BULK, "force_field": "amoeba", "chain_boundary": "periodic"},
    {**AMOEBA, "allomorph": "I-alpha"},
    {
        "polymer": "chitin",
        "allomorph": "alpha",
        **{k: v for k, v in AMOEBA.items() if k != "allomorph"},
    },
]

# Values the builder silently ignores. Forms refuse them on purpose, so that a
# value the builder would drop is never shown as part of an accepted request.
IGNORED_BY_BUILDER: list[dict[str, Any]] = [
    {**BULK, "vacuum": 10},
    {**BULK, "face": [1, 1, 0]},
    {**BULK, "degree_polymerization": 4},
    {**UNIT, "layers": 2},
    {**UNIT, "vacuum": 10},
    {**SLAB, "fibril_model": "18-chain"},
]


def _arguments(request: dict[str, Any], tmp_path: Path) -> list[str]:
    arguments = ["build"]
    for key, value in request.items():
        if key == "engines":
            for engine in value:
                arguments += ["--md-engine", engine]
            continue
        flag = "--" + key.replace("_", "-")
        if key == "fibril_profile":
            arguments += [flag, ",".join(map(str, value))]
        elif isinstance(value, list):
            arguments += [flag, *map(str, value)]
        else:
            arguments += [flag, str(value)]
    force_field = request.get("force_field", "none")
    # Stand-ins for launch configuration, so the builder reaches its scope checks.
    if force_field == "charmm-drude":
        arguments += ["--drude-toppar-directory", str(tmp_path)]
    if force_field == "amoeba":
        arguments += ["--amoeba-source-directory", str(tmp_path)]
    output = tmp_path / ("out.pdb" if force_field == "none" else "out")
    return [*arguments, "--output", str(output)]


def _cli_refusal(
    request: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> str | None:
    """The builder's diagnostic, or ``None`` when it builds the request."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cli.main(_arguments(request, tmp_path))
    except SystemExit as stopped:
        assert stopped.code == 2
        return capsys.readouterr().err
    capsys.readouterr()
    return None


def _preflight_code(request: dict[str, Any], **options: bool) -> str | None:
    """``"ok"`` or the refusal code; ``None`` for an uncoded refusal."""
    try:
        normalized = preflight_build_request(request, **options)
    except ToolError as error:
        return error.code
    assert not missing_requirements(normalized)
    return "ok"


def _label(request: dict[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in request.items())


@pytest.mark.parametrize("request_", ACCEPTED, ids=_label)
def test_complete_requests_the_preflight_accepts_are_built(
    request_: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _preflight_code(request_) == "ok"
    assert _preflight_code(request_, refuse_ignored_fields=False) == "ok"
    assert _cli_refusal(request_, tmp_path, capsys) is None


@pytest.mark.parametrize("request_", REFUSED, ids=_label)
def test_requests_the_builder_refuses_are_refused_with_its_code(
    request_: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    diagnostic = _cli_refusal(request_, tmp_path, capsys)
    assert diagnostic is not None
    coded = re.search(r"\[(CF_[A-Z_]+)\]", diagnostic)
    for options in ({}, {"refuse_ignored_fields": False}):
        code = _preflight_code(request_, **options)
        if coded:
            assert code == coded.group(1)
        else:
            # The builder gives these no code; the preflight always gives one.
            assert code in {"CF_REQUEST_SCOPE", "CF_CHAIN_BOUNDARY_SCOPE"}


@pytest.mark.parametrize("request_", IGNORED_BY_BUILDER, ids=_label)
def test_values_the_builder_ignores_are_refused_only_by_strict_forms(
    request_: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli_refusal(request_, tmp_path, capsys) is None
    assert _preflight_code(request_) == "CF_REQUEST_SCOPE"
    assert _preflight_code(request_, refuse_ignored_fields=False) == "ok"
