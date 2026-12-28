"""Tests for the MCP adapter core (no MCP SDK required)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge.doctor import DiagnosticCheck
from cellulose_forge.mcp_server import core, schemas
from cellulose_forge.mcp_server.core import (
    CelluloseForgeMCP,
    RunResult,
    ServerConfig,
    ToolResponse,
    report_artifacts,
    response_tokens,
)
from cellulose_forge.mcp_server.server import config_from_arguments, tool_definitions
from cellulose_forge.polymer_profiles import POLYMER_PROFILES

# The workspace lock is part of the standard installation.
FileLock = pytest.importorskip("filelock").FileLock

FIXTURES = Path(__file__).parents[1] / "data" / "mcp"
BUDGETS = {
    "tools": 1500,
    "build": 350,
    "list_capabilities": 400,
    "check_build": 250,
    "doctor": 250,
    "explain_provenance": 300,
    "error": 150,
}
# A triclinic GROMACS box line (nm), as written by CelluloseForge.
_GRO_BOX = (
    "   2.33520   2.44448   3.11400   0.00000   0.00000  -0.27851   0.00000   0.00000   0.00000"
)
_ARTIFACT_MARKERS = ("ATOM  ", "CRYST1", "[ atoms ]", "[ moleculetype ]", "<System", "!NATOM")


class FakeRunner:
    """Stand-in for the build subprocess that writes a stored, real report."""

    def __init__(
        self, fixture: str | None = None, *, returncode: int = 0, stdout: str = "", stderr: str = ""
    ) -> None:
        self.fixture = fixture
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.calls: list[list[str]] = []

    def __call__(self, arguments: Sequence[str], workspace: Path, timeout: float) -> RunResult:
        self.calls.append(list(arguments))
        output = Path(arguments[list(arguments).index("--output") + 1])
        if self.fixture is not None:
            output.mkdir(parents=True, exist_ok=True)
            report = json.loads((FIXTURES / f"{self.fixture}.json").read_text(encoding="utf-8"))
            (output / "build_report.json").write_text(json.dumps(report), encoding="utf-8")
            atoms = core.report_atom_count(report) or 0
            for name in report_artifacts(report).values():
                path = output / name
                if name.endswith(".ff"):
                    path.mkdir(exist_ok=True)
                elif name.endswith(".gro"):
                    path.write_text(f"fake\n{atoms:5d}\n{_GRO_BOX}\n", encoding="utf-8")
                else:
                    path.write_text("placeholder artifact\n", encoding="utf-8")
        return RunResult(self.returncode, self.stdout, self.stderr)


def _server(
    tmp_path: Path, runner: Callable[..., RunResult] | None = None, **config: Any
) -> CelluloseForgeMCP:
    workspace = tmp_path / "workspace"
    if runner is None:
        return CelluloseForgeMCP(ServerConfig(workspace=workspace, **config))
    return CelluloseForgeMCP(ServerConfig(workspace=workspace, **config), runner=runner)


def _within(response: ToolResponse, budget: str) -> None:
    tokens = response_tokens(response)
    assert tokens <= BUDGETS[budget], (budget, tokens, response.structured)


def _serialized(response: ToolResponse) -> str:
    return json.dumps(response.structured) + response.text


def _ok_checks(*, missing: Sequence[str] = ()) -> Callable[..., tuple[DiagnosticCheck, ...]]:
    names = (
        "python",
        "numpy",
        "cellulose-forge",
        "tleap",
        "parmed",
        "charmm36",
        "gmx",
        "openmm",
        "lammps",
    )

    def diagnostics(**_kwargs: Any) -> tuple[DiagnosticCheck, ...]:
        return tuple(
            DiagnosticCheck(
                name=name,
                required_for=f"{name} routes",
                ok=name not in missing,
                detail=f"found at /home/researcher/bin/{name}",
                fix=None if name not in missing else f"install {name}",
            )
            for name in names
        )

    return diagnostics


# ---------------------------------------------------------------------------
# Tool surface
# ---------------------------------------------------------------------------


def test_exactly_five_compact_tools_within_budget() -> None:
    definitions = tool_definitions()
    assert [tool["name"] for tool in definitions] == [
        "build",
        "list_capabilities",
        "check_build",
        "doctor",
        "explain_provenance",
    ]
    for tool in definitions:
        assert tool["description"]
        assert tool["inputSchema"]["additionalProperties"] is False
        assert "title" not in json.dumps(tool["inputSchema"])
    assert core.estimate_tokens(definitions) <= BUDGETS["tools"]


def test_server_refuses_to_start_without_a_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CELLULOSE_FORGE_MCP_WORKSPACE", raising=False)
    with pytest.raises(SystemExit):
        config_from_arguments([])
    monkeypatch.setenv("CELLULOSE_FORGE_MCP_WORKSPACE", "/tmp/somewhere")
    assert config_from_arguments([]).workspace == Path("/tmp/somewhere").resolve()


def test_unknown_arguments_and_wrong_types_are_refused(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    unknown = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "shell": "rm -rf /"})
    wrong = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "cells": ["3", 3, 3]})
    missing = server.call("build", {"shape": "bulk"})
    environment = server.call("doctor", {"env": {"PATH": "/evil"}})
    for response, text in (
        (unknown, "unknown argument(s): shell"),
        (wrong, "cells must be integer"),
        (missing, "missing required argument(s): allomorph"),
        (environment, "unknown argument(s): env"),
    ):
        assert response.is_error
        assert response.structured["status"] == "refused"
        assert text in response.structured["message"]
        _within(response, "error")


def test_atom_names_cannot_inject_command_line_flags(tmp_path: Path) -> None:
    runner = FakeRunner("charmm36_gromacs_openmm")
    server = _server(tmp_path, runner)
    base = {"allomorph": "I-beta", "shape": "slab", "restrain_layers": [1]}
    for names in (
        ["C1", "--openmm-python", "/evil/python"],
        ["C1", "-x"],
        ["../x"],
        ["/etc/passwd"],
    ):
        response = server.call("build", {**base, "restrain_atom_names": names})
        assert response.is_error
        assert response.structured["message"] == "restrain_atom_names is not valid"
    assert runner.calls == []
    assert not any((server.workspace.root / "builds").glob("*"))

    server.call("build", {**base, "force_field": "charmm36", "restrain_atom_names": ["C1", "O5"]})
    arguments = runner.calls[0]
    position = arguments.index("--restrain-atom-names")
    assert arguments[position : position + 3] == ["--restrain-atom-names", "C1", "O5"]


def test_every_advertised_capability_is_accepted_by_the_build_schema(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner())
    rows = server.call("list_capabilities", {"all": True}).structured["rows"]
    assert rows
    assert {row["force_field"] for row in rows} <= set(schemas.FORCE_FIELDS)
    for row in rows:
        assert set(row["engines"]) <= set(schemas.ENGINES)
        assert set(row["shapes"]) <= set(schemas.SHAPES)


def test_limitations_are_served_within_the_capability_budget(tmp_path: Path) -> None:
    runner = FakeRunner()
    server = _server(tmp_path, runner)
    general = server.call("list_capabilities", {"limits": True})
    codes = {entry["code"] for entry in general.structured["limits"]}
    assert {"polymer_only", "launch_configuration"} <= codes
    assert "drude_scope" not in codes
    _within(general, "list_capabilities")

    for polymer, profile in POLYMER_PROFILES.items():
        for force_field in profile.force_fields:
            if force_field not in schemas.FORCE_FIELDS:
                continue
            response = server.call(
                "list_capabilities",
                {"limits": True, "polymer": polymer, "force_field": force_field},
            )
            assert response.structured["status"] == "ok"
            assert "rows" not in response.structured
            _within(response, "list_capabilities")
    drude = server.call("list_capabilities", {"limits": True, "force_field": "charmm-drude"})
    assert [entry["code"] for entry in drude.structured["limits"]] == [
        "polarizable_stability_scope",
        "drude_scope",
    ]
    assert "finite" in drude.structured["limits"][-1]["summary"]
    namd = server.call("list_capabilities", {"limits": True, "engine": "namd"})
    assert [entry["code"] for entry in namd.structured["limits"]] == ["namd_charmm_only"]
    amber = server.call("list_capabilities", {"limits": True, "engine": "amber"})
    assert [entry["code"] for entry in amber.structured["limits"]] == ["amber_finite_glycam_only"]
    glycam = server.call("list_capabilities", {"limits": True, "force_field": "glycam"})
    assert "chitin_scope" not in {entry["code"] for entry in glycam.structured["limits"]}
    assert runner.calls == []


def test_build_summary_carries_the_limit_codes_of_its_force_field(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    response = server.call(
        "build",
        {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3], "force_field": "opls-aa"},
    )
    assert response.structured["status"] == "ok"
    assert response.structured["limits"] == [
        "lattice_benchmark_scope",
        "benchmark_stability_scope",
    ]
    _within(response, "build")


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def test_real_coordinate_build_returns_compact_summary(tmp_path: Path) -> None:
    server = _server(tmp_path)

    response = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2]})

    assert not response.is_error, response.structured
    summary = response.structured
    assert list(summary) == [
        "status",
        "build_id",
        "output",
        "polymer",
        "allomorph",
        "shape",
        "atoms",
        "box",
        "engines",
        "warnings",
        "artifacts",
    ]
    assert summary["build_id"].startswith("build_")
    assert summary["output"] == f"builds/{summary['build_id']}"
    assert (summary["polymer"], summary["allomorph"], summary["shape"]) == (
        "cellulose",
        "I-beta",
        "bulk",
    )
    assert summary["atoms"] == 672
    assert summary["box"]["lengths_angstrom"] == [15.57, 16.4, 20.76]
    assert summary["artifacts"] == ["structure.pdb"]
    assert summary["engines"] == []
    assert response.text.startswith(f"ok {summary['build_id']}: cellulose I-beta bulk, 672 atoms")
    _within(response, "build")
    assert not any(marker in _serialized(response) for marker in _ARTIFACT_MARKERS)
    assert str(tmp_path) not in _serialized(response)


def test_real_cli_refusal_is_passed_through_without_traceback(tmp_path: Path) -> None:
    server = _server(tmp_path)

    response = server.call(
        "build", {"allomorph": "I-beta", "shape": "slab", "cells": [2, 2, 2], "output": "bad"}
    )

    assert response.is_error
    assert response.structured == {
        "status": "refused",
        "message": "--cells is not valid with --shape slab",
    }
    assert "Traceback" not in _serialized(response)
    assert not (server.workspace.root / "bad").exists()
    assert server.workspace.load_registry() == {}
    _within(response, "error")


def test_coded_cli_refusal_becomes_structured_mcp_code(tmp_path: Path) -> None:
    server = _server(tmp_path)
    failure = server._build_failure(
        RunResult(
            2,
            "",
            "cellulose-forge: error: [CF_CHAIN_BOUNDARY_SCOPE] periodic chains are unsupported\n",
        ),
        "build.log",
    )
    response = core.error_response(failure)

    assert response.structured["status"] == "refused"
    assert response.structured["code"] == "CF_CHAIN_BOUNDARY_SCOPE"
    assert response.structured["message"] == "periodic chains are unsupported"
    assert "CF_CHAIN_BOUNDARY_SCOPE" not in response.text


def test_refusal_remedy_becomes_fix(tmp_path: Path) -> None:
    stderr = (
        "usage: cellulose-forge build [-h] ...\n"
        "cellulose-forge: error: the periodic box must exceed 28 angstrom (twice NAMD's 14 "
        "angstrom pair-list distance) in every direction; direction 2 is 24.373 angstrom; "
        "increase --chains-per-layer, --layers, --degree-polymerization, the padding, or the "
        "vacuum as appropriate for the narrow direction\n"
    )
    server = _server(tmp_path, FakeRunner(returncode=2, stderr=stderr))

    response = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3]})

    assert response.structured["status"] == "refused"
    assert response.structured["message"].endswith("direction 2 is 24.373 angstrom")
    assert response.structured["fix"].startswith("increase --chains-per-layer")
    assert response.text.startswith("refused: the periodic box must exceed 28 angstrom")
    assert " Fix: increase" in response.text
    _within(response, "error")


def test_exception_is_one_line_and_full_log_is_kept(tmp_path: Path) -> None:
    noise = "\n".join(
        f'  File "/home/researcher/env/lib/module_{index}.py", line {index}' for index in range(500)
    )
    stderr = (
        "Traceback (most recent call last):\n"
        f"{noise}\n"
        "FileNotFoundError: tleap executable was not found: /home/researcher/amber/bin/tleap\n"
    )
    server = _server(tmp_path, FakeRunner(returncode=1, stdout="x" * 20000, stderr=stderr))

    response = server.call(
        "build",
        {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3], "force_field": "glycam"},
    )

    assert response.is_error
    assert response.structured["status"] == "failed"
    assert response.structured["message"] == "tleap executable was not found: <local>/tleap"
    assert "Traceback" not in _serialized(response)
    assert "/home/researcher" not in _serialized(response)
    _within(response, "error")
    log = response.structured["fix"].removeprefix("see ")
    text = (server.workspace.root / log).read_text(encoding="utf-8")
    assert "x" * 20000 in text
    assert noise in text


def test_unstructured_failure_output_is_truncated(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner(returncode=3, stderr="E" * 50000 + " final words"))

    response = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3]})

    assert response.structured["status"] == "failed"
    assert response.structured["message"].startswith("build exited with status 3: ...")
    assert response.structured["message"].endswith("final words")
    _within(response, "error")
    log = server.workspace.logs / next(
        iter(sorted(p.name for p in server.workspace.logs.iterdir()))
    )
    assert len(log.read_text(encoding="utf-8")) > 50000


def test_successful_build_without_report_is_a_failure(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner())

    response = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3]})

    assert response.structured["status"] == "failed"
    assert "without a build report" in response.structured["message"]


def test_server_side_exception_never_returns_a_traceback(tmp_path: Path) -> None:
    def broken(arguments: Sequence[str], workspace: Path, timeout: float) -> RunResult:
        message = f"could not start /home/researcher/env/bin/python in {workspace}"
        raise OSError(message)

    server = _server(tmp_path, broken)

    response = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3]})

    assert response.structured["status"] == "error"
    assert response.structured["message"].startswith("OSError: could not start <local>/python")
    assert str(server.workspace.root) not in _serialized(response)
    _within(response, "error")


def test_build_ids_are_stable_and_resolve_through_the_registry(tmp_path: Path) -> None:
    runner = FakeRunner("charmm36_gromacs_openmm")
    server = _server(tmp_path, runner)
    request = {
        "allomorph": "I-beta",
        "shape": "bulk",
        "cells": [3, 3, 3],
        "chain_boundary": "periodic",
        "force_field": "charmm36",
        "engines": ["gromacs", "openmm"],
    }

    first = server.call("build", request)
    second = server.call("build", {**request, "overwrite": True})
    elsewhere = server.call("build", {**request, "output": "runs/charmm"})

    assert first.structured == second.structured
    build_id = first.structured["build_id"]
    assert len(build_id) == len("build_") + 6
    assert elsewhere.structured["build_id"] != build_id
    assert elsewhere.structured["output"] == "runs/charmm"
    registry = server.workspace.load_registry()
    assert registry[build_id]["output"] == f"builds/{build_id}"
    assert registry[elsewhere.structured["build_id"]]["output"] == "runs/charmm"
    assert server.call("check_build", {"build_id": build_id}).structured == {
        "status": "ok",
        "build_id": build_id,
    }


def test_collision_lengthens_the_build_id() -> None:
    request = {"allomorph": "I-beta"}
    digest = core._digest(request, None)
    registry = {f"build_{digest[:6]}": {"digest": "something else"}}

    assert core.allocate_build_id(request, None, registry) == f"build_{digest[:8]}"


def test_namd_parameter_file_is_server_configuration(tmp_path: Path) -> None:
    request = {
        "allomorph": "I-beta",
        "shape": "bulk",
        "cells": [3, 3, 3],
        "chain_boundary": "periodic",
        "force_field": "charmm36",
        "engines": ["gromacs", "namd"],
    }
    unconfigured = _server(tmp_path / "a", FakeRunner("charmm36_namd_restraints"))
    refused = unconfigured.call("build", request)
    assert refused.structured["status"] == "refused"
    assert refused.structured["fix"] == "restart the MCP server with --charmm-parameter-file"

    parameters = tmp_path / "secret" / "par_all36_carb.prm"
    runner = FakeRunner("charmm36_namd_restraints")
    configured = _server(tmp_path / "b", runner, charmm_parameter_file=parameters)
    response = configured.call("build", request)
    assert not response.is_error
    assert "--charmm-parameter-file" in runner.calls[0]
    assert str(parameters) in runner.calls[0]
    assert str(parameters.parent) not in _serialized(response)


@pytest.mark.parametrize(
    ("force_field", "engine", "config_field", "flag", "fix"),
    [
        (
            "charmm-drude",
            "openmm",
            "drude_toppar_directory",
            "--drude-toppar-directory",
            "restart the MCP server with --drude-toppar-directory",
        ),
        (
            "amoeba",
            "openmm",
            "amoeba_source_directory",
            "--amoeba-source-directory",
            "restart the MCP server with --amoeba-source-directory",
        ),
    ],
)
def test_polarizable_parameters_are_server_configuration(  # noqa: PLR0913, PLR0917
    tmp_path: Path,
    force_field: str,
    engine: str,
    config_field: str,
    flag: str,
    fix: str,
) -> None:
    request = {
        "polymer": "cellulose",
        "allomorph": "I-beta",
        "shape": "slab",
        "face": [1, 1, 0],
        "degree_polymerization": 4,
        "chain_boundary": "finite",
        "force_field": force_field,
        "engines": [engine],
    }
    runner = FakeRunner()
    refused = _server(tmp_path / "a", runner).call("build", request)
    assert refused.structured["status"] == "refused"
    assert refused.structured["fix"] == fix
    assert not runner.calls

    source = tmp_path / "external" / force_field
    configured = _server(tmp_path / "b", runner, **{config_field: source})
    configured.call("build", request)
    assert flag in runner.calls[0]
    assert str(source) in runner.calls[0]


@pytest.mark.parametrize("force_field", ["charmm-drude", "amoeba"])
def test_mcp_refuses_periodic_polarizable_chains_before_output(
    tmp_path: Path, force_field: str
) -> None:
    runner = FakeRunner()
    config_name = (
        "drude_toppar_directory" if force_field == "charmm-drude" else "amoeba_source_directory"
    )
    server = _server(tmp_path, runner, **{config_name: tmp_path / "parameters"})

    response = server.call(
        "build",
        {
            "polymer": "cellulose",
            "allomorph": "I-beta",
            "shape": "slab",
            "face": [1, 1, 0],
            "chain_boundary": "periodic",
            "force_field": force_field,
            "engines": ["openmm"],
        },
    )

    assert response.structured["status"] == "refused"
    assert response.structured["fix"] == "use chain_boundary=finite"
    assert not runner.calls


# ---------------------------------------------------------------------------
# Path safety and overwrite
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "output",
    [
        "/tmp/elsewhere",
        "../escape",
        "a/../../escape",
        "a/./b",
        "C:\\Windows",
        "C:/Windows",
        "~/build",
        ".hidden/build",
        ".cellulose_forge_mcp/logs",
        "a\\b",
        "",
    ],
)
def test_unsafe_output_paths_are_refused(tmp_path: Path, output: str) -> None:
    runner = FakeRunner("opls_gromacs")
    server = _server(tmp_path, runner)

    response = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "output": output})

    assert response.is_error
    assert response.structured["status"] == "refused"
    assert runner.calls == []
    _within(response, "error")


def test_symlink_escapes_are_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    runner = FakeRunner("opls_gromacs")
    server = _server(tmp_path, runner)
    (server.workspace.root / "link").symlink_to(outside, target_is_directory=True)
    (server.workspace.root / "final").symlink_to(outside / "target", target_is_directory=True)

    through = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "output": "link/run"})
    final = server.call("build", {"allomorph": "I-beta", "shape": "bulk", "output": "final"})

    assert through.structured["message"] == "output resolves outside the MCP workspace"
    assert final.structured["message"] == "output must not be a symbolic link"
    assert runner.calls == []
    assert list(outside.iterdir()) == []


def test_existing_output_requires_explicit_overwrite(tmp_path: Path) -> None:
    runner = FakeRunner("opls_gromacs")
    server = _server(tmp_path, runner)
    foreign = server.workspace.root / "mine"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("user data", encoding="utf-8")
    request = {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3], "force_field": "opls-aa"}

    not_ours = server.call("build", {**request, "output": "mine", "overwrite": True})
    assert not_ours.structured["message"] == "output mine exists and was not created by this server"
    assert (foreign / "notes.txt").read_text(encoding="utf-8") == "user data"

    built = server.call("build", {**request, "output": "run"})
    build_id = built.structured["build_id"]
    again = server.call("build", {**request, "output": "run"})
    assert again.structured == {
        "status": "refused",
        "message": f"output run already holds {build_id}",
        "fix": "use check_build, or pass overwrite=true",
    }
    replaced = server.call("build", {**request, "output": "run", "overwrite": True})
    assert replaced.structured["build_id"] == build_id
    assert len(runner.calls) == 2


def test_failed_overwrite_restores_the_previous_build(tmp_path: Path) -> None:
    runner = FakeRunner("opls_gromacs")
    server = _server(tmp_path, runner)
    request = {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3], "force_field": "opls-aa"}
    built = server.call("build", {**request, "output": "run"})
    build_id = built.structured["build_id"]

    runner.fixture = None
    runner.returncode = 2
    runner.stderr = "cellulose-forge: error: simulated refusal\n"
    failed = server.call("build", {**request, "output": "run", "overwrite": True})

    assert failed.structured["message"] == "simulated refusal"
    assert server.call("check_build", {"build_id": build_id}).structured["status"] == "ok"
    assert not any(server.workspace.trash.iterdir())


# ---------------------------------------------------------------------------
# check_build
# ---------------------------------------------------------------------------


def _charmm_build(server: CelluloseForgeMCP) -> str:
    response = server.call(
        "build",
        {
            "allomorph": "I-beta",
            "shape": "bulk",
            "cells": [3, 3, 3],
            "chain_boundary": "periodic",
            "force_field": "charmm36",
            "engines": ["gromacs", "openmm"],
        },
    )
    assert not response.is_error, response.structured
    return str(response.structured["build_id"])


def test_check_build_reports_problems_only(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("charmm36_gromacs_openmm"))
    build_id = _charmm_build(server)
    output = server.workspace.root / "builds" / build_id

    assert server.call("check_build", {"build_id": build_id}).structured == {
        "status": "ok",
        "build_id": build_id,
    }

    (output / "system.xml").unlink()
    report = json.loads((output / "build_report.json").read_text(encoding="utf-8"))
    report["md_engines"] = ["gromacs", "openmm", "lammps"]
    (output / "build_report.json").write_text(json.dumps(report), encoding="utf-8")
    response = server.call("check_build", {"build_id": build_id})

    assert response.structured["status"] == "problems"
    assert response.structured["problems"] == [
        "missing artifact system.xml",
        "report engines differ from the request",
        "no lammps artifacts recorded",
    ]
    _within(response, "check_build")


def test_check_build_full_mode_counts_atoms_without_returning_contents(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("charmm36_gromacs_openmm"))
    build_id = _charmm_build(server)

    response = server.call("check_build", {"build_id": build_id, "detail": "full"})

    checks = response.structured["checks"]
    assert checks["atoms_in_report"] == checks["atoms_in_coordinates"] == 2268
    assert checks["validation"] == {"chirality_validation": True, "openmm_validation": True}
    assert not any(marker in _serialized(response) for marker in _ARTIFACT_MARKERS)


def test_unknown_and_missing_build_ids(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("charmm36_gromacs_openmm"))

    unknown = server.call("check_build", {"build_id": "build_abcdef"})
    malformed = server.call("explain_provenance", {"build_id": "../x", "topic": "software"})
    build_id = _charmm_build(server)
    import shutil  # noqa: PLC0415

    shutil.rmtree(server.workspace.root / "builds" / build_id)
    vanished = server.call("check_build", {"build_id": build_id})

    assert unknown.structured == {
        "status": "refused",
        "message": "unknown build_id build_abcdef",
        "fix": "run build first",
    }
    assert malformed.structured["message"] == "build_id is not valid"
    assert vanished.structured["problems"] == ["output directory is missing"]
    _within(unknown, "error")


# ---------------------------------------------------------------------------
# list_capabilities
# ---------------------------------------------------------------------------


def test_capabilities_are_filtered_and_derived_from_profiles(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner())

    namd = server.call("list_capabilities", {"engine": "namd"})
    chitin = server.call("list_capabilities", {"polymer": "chitin"})
    unfiltered = server.call("list_capabilities", {})
    everything = server.call("list_capabilities", {"all": True})

    assert [(row["polymer"], row["force_field"]) for row in namd.structured["rows"]] == [
        ("cellulose", "charmm36"),
        ("cellulose", "charmm-drude"),
        ("chitin", "charmm36"),
    ]
    assert namd.structured["allomorphs"] == {
        "cellulose": ["I-alpha", "I-beta", "II", "III-I"],
        "chitin": ["alpha", "beta"],
    }
    assert {row["force_field"] for row in chitin.structured["rows"]} == set(
        POLYMER_PROFILES["chitin"].force_fields
    )
    openff = next(row for row in chitin.structured["rows"] if row["force_field"] == "openff")
    assert openff["periodic_only"] == ["bulk"]
    assert unfiltered.structured["status"] == "filter_required"
    assert "rows" not in unfiltered.structured
    expected_rows = sum(
        force_field in schemas.FORCE_FIELDS
        for profile in POLYMER_PROFILES.values()
        for force_field in profile.force_fields
    )
    assert len(everything.structured["rows"]) == expected_rows
    for response in (namd, chitin, unfiltered):
        _within(response, "list_capabilities")
    for row in everything.structured["rows"]:
        capability = POLYMER_PROFILES[row["polymer"]].force_fields[row["force_field"]]
        expected_shapes = capability.shapes
        if row["force_field"] in {"charmm-drude", "amoeba"}:
            expected_shapes = frozenset({"slab", "fibril"})
            assert row["chain_boundaries"] == ["finite"]
        assert set(row["shapes"]) == expected_shapes
        assert set(row["engines"]) == capability.engines


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def test_doctor_reports_only_missing_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core.shutil, "which", lambda _name: None)
    ready = CelluloseForgeMCP(ServerConfig(workspace=tmp_path / "a"), diagnostics=_ok_checks())
    missing = CelluloseForgeMCP(
        ServerConfig(workspace=tmp_path / "b"), diagnostics=_ok_checks(missing=("gmx",))
    )

    all_ok = ready.call("doctor", {"engine": "gromacs"})
    gromacs = missing.call("doctor", {"engine": "gromacs"})
    namd = ready.call("doctor", {"engine": "namd"})
    full = missing.call("doctor", {"engine": "gromacs", "detail": "full"})

    assert all_ok.structured == {"status": "ok", "checked": 4}
    assert all_ok.text == "all OK (4 checks)"
    assert gromacs.structured == {
        "status": "missing",
        "checked": 4,
        "missing": [{"name": "gmx", "needed_for": "gmx routes", "fix": "install gmx"}],
    }
    assert [item["name"] for item in namd.structured["missing"]] == [
        "namd",
        "charmm_parameter_file",
    ]
    assert "/home/researcher" not in _serialized(full)
    assert {check["name"] for check in full.structured["checks"]} == {
        "python",
        "numpy",
        "cellulose-forge",
        "gmx",
    }
    for response in (all_ok, gromacs, namd):
        _within(response, "doctor")


def test_doctor_reuses_existing_diagnostics_by_default(tmp_path: Path) -> None:
    server = _server(tmp_path)

    response = server.call("doctor", {"force_field": "none"})

    assert response.structured["checked"] == 3
    _within(response, "doctor")


# ---------------------------------------------------------------------------
# explain_provenance
# ---------------------------------------------------------------------------


def _namd_build(server: CelluloseForgeMCP) -> str:
    response = server.call(
        "build",
        {
            "allomorph": "I-beta",
            "shape": "slab",
            "face": [1, 1, 0],
            "layers": 3,
            "chains_per_layer": 6,
            "degree_polymerization": 6,
            "chain_boundary": "periodic",
            "vacuum": 20,
            "force_field": "charmm36",
            "engines": ["gromacs", "namd"],
            "restrain_layers": [1],
            "restraint_force": [1000, 1000, 1000],
        },
    )
    assert not response.is_error, response.structured
    return str(response.structured["build_id"])


def test_provenance_returns_only_the_requested_topic(tmp_path: Path) -> None:
    parameters = tmp_path / "par_all36_carb.prm"
    server = _server(
        tmp_path, FakeRunner("charmm36_namd_restraints"), charmm_parameter_file=parameters
    )
    build_id = _namd_build(server)

    topics = {
        topic: server.call("explain_provenance", {"build_id": build_id, "topic": topic})
        for topic in ("crystal_source", "force_field", "engine", "restraints", "software")
    }

    crystal = topics["crystal_source"].structured["provenance"]
    assert crystal["doi"] == "10.1021/ja0257319"
    assert crystal["space_group"] == "P2_1"
    force_field = topics["force_field"].structured["provenance"]
    assert force_field["reference_force_field"] == "charmm36-feb2026_cgenff-5.0.ff"
    assert force_field["force_field"] == "CHARMM36"
    engine = topics["engine"].structured["provenance"]
    assert engine["engines"] == ["gromacs", "namd"]
    assert engine["namd_validation"]["pme"] is True
    restraints = topics["restraints"].structured["provenance"]
    assert restraints["force_constants_kj_mol_nm2"] == [1000.0, 1000.0, 1000.0]
    assert restraints["selected_layer_ids"] == [1]
    assert "chain_mapping" not in restraints
    software = topics["software"].structured["provenance"]
    assert software["cellulose_forge"] == "1.3.0"
    assert software["namd_validation.parameter_sha256"].startswith("9acd5f1d")
    for topic, response in topics.items():
        assert response.structured["topic"] == topic
        assert "/home/researcher" not in _serialized(response)
        _within(response, "explain_provenance")
    full = server.call(
        "explain_provenance", {"build_id": build_id, "topic": "restraints", "detail": "full"}
    )
    assert full.structured["provenance"]["layer_mapping"][0] == {
        "chain_ids": [1, 2, 3, 4, 5, 6],
        "layer_id": 1,
    }
    assert "chain_mapping" not in full.structured["provenance"]


def test_provenance_without_restraints(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    built = server.call(
        "build",
        {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3], "force_field": "opls-aa"},
    )
    response = server.call(
        "explain_provenance", {"build_id": built.structured["build_id"], "topic": "restraints"}
    )
    assert response.structured["provenance"] == {"restraints": "none"}


def test_report_settings_under_outputs_are_not_artifacts(tmp_path: Path) -> None:
    report = json.loads((FIXTURES / "openff_gromacs.json").read_text(encoding="utf-8"))
    assert report["outputs"]["validation_platform"] == "Reference"

    server = _server(tmp_path, FakeRunner("openff_gromacs"))
    built = server.call(
        "build",
        {
            "allomorph": "I-beta",
            "shape": "bulk",
            "cells": [3, 3, 3],
            "chain_boundary": "periodic",
            "force_field": "openff",
        },
    )
    build_id = built.structured["build_id"]

    assert built.structured["artifacts"] == [
        "minim.mdp",
        "nvt.mdp",
        "structure.gro",
        "system.top",
    ]
    assert not (server.workspace.root / "builds" / build_id / "Reference").exists()
    assert server.call("check_build", {"build_id": build_id}).structured["status"] == "ok"


# ---------------------------------------------------------------------------
# Six-build session, budgets and determinism
# ---------------------------------------------------------------------------


def _fixture_for(arguments: Sequence[str]) -> str | None:
    force_field = arguments[list(arguments).index("--force-field") + 1]
    if force_field == "none":
        return None
    if force_field == "charmm36":
        return "charmm36_namd_restraints" if "namd" in arguments else "charmm36_gromacs_openmm"
    return {"openff": "openff_gromacs", "opls-aa": "opls_gromacs"}[force_field]


class SessionRunner:
    """Real CLI for coordinate-only builds; stored real reports otherwise."""

    def __init__(self) -> None:
        self.refuse_next = False

    def __call__(self, arguments: Sequence[str], workspace: Path, timeout: float) -> RunResult:
        if self.refuse_next:
            self.refuse_next = False
            return RunResult(
                2,
                "",
                "cellulose-forge: error: the periodic box must exceed 28 angstrom (twice NAMD's "
                "14 angstrom pair-list distance) in every direction; direction 2 is 24.373 "
                "angstrom; increase --cells\n",
            )
        fixture = _fixture_for(arguments)
        if fixture is None:
            return core._default_runner(arguments, workspace, timeout)
        return FakeRunner(fixture, stderr=_EXPERIMENTAL_WARNING if "opls" in fixture else "")(
            arguments, workspace, timeout
        )


_EXPERIMENTAL_WARNING = (
    "/home/researcher/env/cellulose_forge/cli.py:881: UserWarning: OPLS-AA support is "
    "experimental: the topology is validated against the published parameters, but "
    "force-field accuracy for cellulose has not been assessed\n  warnings.warn(\n"
)

_SESSION: tuple[tuple[str, dict[str, Any]], ...] = (
    ("list_capabilities", {"polymer": "cellulose", "engine": "namd"}),
    ("doctor", {"force_field": "none"}),
    ("build", {"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2]}),
    (
        "build",
        {
            "allomorph": "I-beta",
            "shape": "bulk",
            "cells": [3, 3, 3],
            "chain_boundary": "periodic",
            "force_field": "charmm36",
            "engines": ["gromacs", "openmm"],
        },
    ),
    (
        "build",
        {
            "allomorph": "I-beta",
            "shape": "slab",
            "face": [1, 1, 0],
            "layers": 3,
            "chains_per_layer": 6,
            "degree_polymerization": 6,
            "chain_boundary": "periodic",
            "vacuum": 20,
            "force_field": "charmm36",
            "engines": ["gromacs", "namd"],
            "restrain_layers": [1],
            "restraint_force": [1000, 1000, 1000],
        },
    ),
    (
        "build",
        {
            "allomorph": "I-beta",
            "shape": "bulk",
            "cells": [3, 3, 3],
            "chain_boundary": "periodic",
            "force_field": "openff",
        },
    ),
    (
        "build",
        {
            "allomorph": "I-beta",
            "shape": "bulk",
            "cells": [3, 3, 3],
            "chain_boundary": "periodic",
            "force_field": "opls-aa",
        },
    ),
    ("refuse_next", {}),
    (
        "build",
        {
            "allomorph": "I-alpha",
            "shape": "bulk",
            "cells": [4, 4, 5],
            "chain_boundary": "periodic",
            "force_field": "charmm36",
            "engines": ["namd"],
        },
    ),
)


def _run_session(tmp_path: Path) -> list[tuple[str, str, int, ToolResponse]]:
    runner = SessionRunner()
    server = CelluloseForgeMCP(
        ServerConfig(workspace=tmp_path, charmm_parameter_file=tmp_path.parent / "carb.prm"),
        runner=runner,
    )
    log: list[tuple[str, str, int, ToolResponse]] = []
    for name, arguments in _SESSION:
        if name == "refuse_next":
            runner.refuse_next = True
            continue
        response = server.call(name, arguments)
        budget = "error" if response.is_error else name
        log.append((name, budget, response_tokens(response), response))
        if name == "build" and not response.is_error:
            build_id = response.structured["build_id"]
            for follow_up, follow_arguments in (
                ("check_build", {"build_id": build_id}),
                ("explain_provenance", {"build_id": build_id, "topic": "force_field"}),
            ):
                follow = server.call(follow_up, follow_arguments)
                log.append((follow_up, follow_up, response_tokens(follow), follow))
    return log


def test_six_build_session_stays_within_every_budget(tmp_path: Path) -> None:
    log = _run_session(tmp_path / "workspace")

    builds = [entry for entry in log if entry[0] == "build"]
    assert len(builds) == 6
    assert [entry[3].is_error for entry in builds] == [False, False, False, False, False, True]
    assert [entry[3].structured["status"] for entry in log if entry[0] == "check_build"] == [
        "ok"
    ] * 5
    opls = builds[4][3].structured
    assert opls["warnings"] == [
        "OPLS-AA support is experimental: the topology is validated against the published "
        "parameters, but force-field accuracy for cellulose has not been assessed"
    ]
    measured = [
        {"tool": name, "budget": BUDGETS[budget], "tokens": tokens}
        for name, budget, tokens, _ in log
    ]
    (tmp_path / "session_token_estimates.json").write_text(json.dumps(measured, indent=1))
    over = [entry for entry in measured if entry["tokens"] > entry["budget"]]
    assert over == []
    for _name, _budget, _tokens, response in log:
        serialized = _serialized(response)
        assert not any(marker in serialized for marker in _ARTIFACT_MARKERS)
        assert "/home/researcher" not in serialized
        assert str(tmp_path) not in serialized
        assert "Traceback" not in serialized


def test_session_responses_are_deterministic(tmp_path: Path) -> None:
    first = _run_session(tmp_path / "one" / "workspace")
    second = _run_session(tmp_path / "two" / "workspace")

    assert [json.dumps(entry[3].structured) + entry[3].text for entry in first] == [
        json.dumps(entry[3].structured) + entry[3].text for entry in second
    ]


# ---------------------------------------------------------------------------
# Engine constraints in capability rows
# ---------------------------------------------------------------------------


def test_amber_rows_state_that_amber_output_is_finite_only(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner())

    amber = server.call("list_capabilities", {"engine": "amber"})
    charmm = server.call("list_capabilities", {"force_field": "charmm36"})

    assert [
        (row["polymer"], row["force_field"], row.get("finite_only_engines"))
        for row in amber.structured["rows"]
    ] == [("cellulose", "glycam", ["amber"]), ("chitin", "glycam", ["amber"])]
    assert all("finite_only_engines" not in row for row in charmm.structured["rows"])
    _within(amber, "list_capabilities")


# ---------------------------------------------------------------------------
# Shared workspaces: several server instances and processes
# ---------------------------------------------------------------------------


class SlowRunner(FakeRunner):
    """A fake build that takes long enough for other servers to interleave."""

    def __init__(self, fixture: str, delay: float = 0.3) -> None:
        super().__init__(fixture)
        self.delay = delay

    def __call__(self, arguments: Sequence[str], workspace: Path, timeout: float) -> RunResult:
        time.sleep(self.delay)
        return super().__call__(arguments, workspace, timeout)


def _opls_request(cells: int, output: str) -> dict[str, Any]:
    return {
        "allomorph": "I-beta",
        "shape": "bulk",
        "cells": [cells, 3, 3],
        "force_field": "opls-aa",
        "output": output,
    }


def test_two_servers_sharing_a_workspace_do_not_lose_registry_updates(tmp_path: Path) -> None:
    config = ServerConfig(workspace=tmp_path / "shared")
    first = CelluloseForgeMCP(config, runner=SlowRunner("opls_gromacs"))
    second = CelluloseForgeMCP(config, runner=SlowRunner("opls_gromacs"))
    results: dict[str, ToolResponse] = {}

    def run(name: str, server: CelluloseForgeMCP, request: dict[str, Any]) -> None:
        results[name] = server.call("build", request)

    threads = [
        threading.Thread(
            target=run, args=(f"{name}{index}", server, _opls_request(3 + index, f"{name}/{index}"))
        )
        for index in range(3)
        for name, server in (("a", first), ("b", second))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert all(not response.is_error for response in results.values()), results
    registry = first.workspace.load_registry()
    assert len(registry) == 6
    assert sorted(entry["output"] for entry in registry.values()) == [
        "a/0",
        "a/1",
        "a/2",
        "b/0",
        "b/1",
        "b/2",
    ]
    assert first.workspace.read_state()["reservations"] == {}
    for response in results.values():
        build_id = response.structured["build_id"]
        assert second.call("check_build", {"build_id": build_id}).structured["status"] == "ok"


def test_concurrent_builds_into_one_output_are_refused_not_interleaved(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    class BlockingRunner(FakeRunner):
        def __call__(self, arguments: Sequence[str], workspace: Path, timeout: float) -> RunResult:
            started.set()
            release.wait(10)
            return super().__call__(arguments, workspace, timeout)

    config = ServerConfig(workspace=tmp_path / "shared")
    first = CelluloseForgeMCP(config, runner=BlockingRunner("opls_gromacs"))
    second = CelluloseForgeMCP(config, runner=FakeRunner("opls_gromacs"))
    request = _opls_request(3, "same")
    outcome: dict[str, ToolResponse] = {}
    thread = threading.Thread(
        target=lambda: outcome.setdefault("first", first.call("build", request))
    )
    thread.start()
    assert started.wait(10)

    contended = second.call("build", {**request, "overwrite": True})
    in_progress_id = first.workspace.read_state()["reservations"]["same"]["build_id"]
    release.set()
    thread.join()

    assert contended.structured == {
        "status": "refused",
        "message": "output same is being built by another request",
        "fix": "wait, or use the documented --release-reservation recovery command",
    }
    assert outcome["first"].structured["build_id"] == in_progress_id
    assert second.call("check_build", {"build_id": in_progress_id}).structured["status"] == "ok"


_PROCESS_SCRIPT = """
import json, sys
from pathlib import Path
from cellulose_forge.mcp_server.core import CelluloseForgeMCP, ServerConfig

workspace, tag = Path(sys.argv[1]), sys.argv[2]
server = CelluloseForgeMCP(ServerConfig(workspace=workspace))
results = []
for index, cells in enumerate(((1, 1, 2), (1, 2, 1), (2, 1, 1))):
    request = {"allomorph": "I-beta", "shape": "bulk", "cells": list(cells),
               "output": f"{tag}/run{index}"}
    results.append(server.call("build", request).structured)
shared = {"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 1], "output": "shared"}
results.append(server.call("build", shared).structured)
print(json.dumps(results))
"""


def test_two_server_processes_share_one_workspace_with_the_real_cli(tmp_path: Path) -> None:
    workspace = tmp_path / "shared"
    script = tmp_path / "server_process.py"
    script.write_text(_PROCESS_SCRIPT, encoding="utf-8")
    processes = [
        subprocess.Popen(
            [sys.executable, str(script), str(workspace), tag],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for tag in ("alpha", "beta")
    ]
    outputs = [process.communicate(timeout=300) for process in processes]

    assert [process.returncode for process in processes] == [0, 0], outputs
    results = [json.loads(stdout) for stdout, _stderr in outputs]
    for per_process in results:
        assert [item["status"] for item in per_process[:3]] == ["ok", "ok", "ok"]
    shared = [per_process[3] for per_process in results]
    assert sorted(item["status"] for item in shared) == ["ok", "refused"]
    refusal = next(item for item in shared if item["status"] == "refused")
    assert refusal["message"] in {
        "output shared is being built by another request",
        f"output shared already holds {next(i for i in shared if i['status'] == 'ok')['build_id']}",
    }
    server = CelluloseForgeMCP(ServerConfig(workspace=workspace))
    state = server.workspace.read_state()
    assert state["reservations"] == {}
    assert sorted(entry["output"] for entry in state["builds"].values()) == [
        "alpha/run0",
        "alpha/run1",
        "alpha/run2",
        "beta/run0",
        "beta/run1",
        "beta/run2",
        "shared",
    ]
    for build_id in state["builds"]:
        assert server.call("check_build", {"build_id": build_id}).structured["status"] == "ok"


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


@pytest.mark.skipif(sys.platform == "win32", reason="process probing is POSIX-only")
def test_stale_reservation_from_a_dead_server_is_recovered(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    request = _opls_request(3, "run")
    built = server.call("build", request)
    build_id = built.structured["build_id"]
    workspace = server.workspace
    # Simulate a server that died while overwriting "run".
    trash = workspace.trash / f"{build_id}_crashed"
    workspace.trash.mkdir(parents=True, exist_ok=True)
    (workspace.root / "run").rename(trash)
    token = "deadbeef" * 4
    staging = workspace.staging / token
    staging.mkdir()
    (staging / "partial.txt").write_text("half-written", encoding="utf-8")
    state = workspace.read_state()
    state["reservations"]["run"] = {
        "build_id": build_id,
        "host": socket.gethostname(),
        "pid": _dead_pid(),
        "replaced": workspace.relative(trash),
        "staging": workspace.relative(staging),
        "token": token,
    }
    with workspace.locked():
        workspace.write_state(state)

    checked = server.call("check_build", {"build_id": build_id})
    again = server.call("build", request)

    assert checked.structured == {"status": "ok", "build_id": build_id}
    assert not staging.exists()
    assert workspace.read_state()["reservations"] == {}
    assert again.structured["message"] == f"output run already holds {build_id}"


def test_expired_builder_cannot_release_a_replacement_reservation(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    request = _opls_request(3, "run")
    build_id, output, old_staging, old_token = server._reserve(request, "run", overwrite=False)
    old_staging.mkdir()
    (old_staging / "old.txt").write_text("old", encoding="utf-8")

    replacement_token = "cafebabe" * 4
    replacement_staging = server.workspace.staging / replacement_token
    replacement_staging.mkdir()
    (replacement_staging / "new.txt").write_text("new", encoding="utf-8")
    with server.workspace.locked():
        state = server.workspace.read_state()
        state["reservations"]["run"] = {
            "build_id": build_id,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "replaced": None,
            "staging": server.workspace.relative(replacement_staging),
            "token": replacement_token,
        }
        server.workspace.write_state(state)

    with pytest.raises(core.ToolError, match="no longer owns"):
        server._release("run", old_token, None)

    reservation = server.workspace.read_state()["reservations"]["run"]
    assert reservation["token"] == replacement_token
    assert replacement_staging.joinpath("new.txt").read_text(encoding="utf-8") == "new"
    assert not old_staging.exists()
    assert not output.exists()


def test_log_write_failure_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    path_type = type(server.workspace.logs)
    original = path_type.write_text

    def fail_log(path: Path, *args: Any, **kwargs: Any) -> int:
        if path.suffix == ".log":
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "write_text", fail_log)
    response = server.call("build", _opls_request(3, "run"))

    assert response.structured["message"] == "OSError: disk full"
    assert server.workspace.read_state()["reservations"] == {}
    assert not (server.workspace.root / "run").exists()


def test_commit_rename_failure_rolls_back_and_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    path_type = type(server.workspace.staging)
    original = path_type.rename

    def fail_staging_rename(path: Path, target: Path) -> Path:
        if path.parent.name == "staging":
            raise OSError("cross-device link")
        return original(path, target)

    monkeypatch.setattr(path_type, "rename", fail_staging_rename)
    response = server.call("build", _opls_request(3, "run"))

    assert response.structured["message"] == "OSError: cross-device link"
    assert server.workspace.read_state()["reservations"] == {}
    assert not (server.workspace.root / "run").exists()


def test_administrator_can_release_unverifiable_reservation(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"))
    _build_id, output, staging, _token = server._reserve(
        _opls_request(3, "run"), "run", overwrite=False
    )
    staging.mkdir()
    (staging / "partial").write_text("partial", encoding="utf-8")

    server.release_reservation("run")

    assert server.workspace.read_state()["reservations"] == {}
    assert not staging.exists()
    assert not output.exists()


def test_macos_process_identity_is_locale_and_timezone_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.update(kwargs)
        return subprocess.CompletedProcess(args[0], 0, "Mon Nov 16 17:43:21 2026\n", "")

    monkeypatch.setattr(core.sys, "platform", "darwin")
    monkeypatch.setattr(core.Path, "is_file", lambda _path: False)
    monkeypatch.setattr(core.subprocess, "run", fake_run)

    assert core.process_identity(123) == "Mon Nov 16 17:43:21 2026"
    assert captured["env"]["LC_ALL"] == "C"
    assert captured["env"]["TZ"] == "UTC"


_HOLD_LOCK_SCRIPT = """
import sys, time
from filelock import FileLock
lock = FileLock(sys.argv[1], thread_local=False, preserve_lock_file=True)
with lock:
    print("held", flush=True)
    time.sleep(float(sys.argv[2]))
"""


def test_a_lock_held_by_another_process_gives_a_short_refusal(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner("opls_gromacs"), lock_timeout_seconds=0.2)
    script = tmp_path / "hold_lock.py"
    script.write_text(_HOLD_LOCK_SCRIPT, encoding="utf-8")
    holder = subprocess.Popen(
        [sys.executable, str(script), str(server.workspace.lock_path), "3"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        response = server.call("build", _opls_request(3, "run"))
        check = server.call("check_build", {"build_id": "build_abcdef"})
    finally:
        holder.wait(timeout=30)

    assert response.structured == {
        "status": "refused",
        "message": "the MCP workspace is locked by another server (waited 0.2 s)",
        "fix": "retry shortly",
    }
    _within(response, "error")
    assert check.structured["message"] == "unknown build_id build_abcdef"  # reads need no lock
    assert server.workspace.lock_path.exists()  # never deleted, by either process
    assert not (server.workspace.root / "run").exists()
    after = server.call("build", _opls_request(3, "run"))
    assert after.structured["status"] == "ok"


def test_failed_overwrite_restores_the_build_while_another_server_waits(tmp_path: Path) -> None:
    config = ServerConfig(workspace=tmp_path / "shared")
    started, release = threading.Event(), threading.Event()

    class FailingRunner(FakeRunner):
        def __call__(self, arguments: Sequence[str], workspace: Path, timeout: float) -> RunResult:
            started.set()
            release.wait(10)
            return RunResult(2, "", "cellulose-forge: error: simulated refusal\n")

    first = CelluloseForgeMCP(config, runner=FakeRunner("opls_gromacs"))
    request = _opls_request(3, "run")
    build_id = first.call("build", request).structured["build_id"]
    failing = CelluloseForgeMCP(config, runner=FailingRunner())
    observer = CelluloseForgeMCP(config, runner=FakeRunner("opls_gromacs"))
    outcome: dict[str, ToolResponse] = {}
    thread = threading.Thread(
        target=lambda: outcome.setdefault(
            "failed", failing.call("build", {**request, "overwrite": True})
        )
    )
    thread.start()
    assert started.wait(10)

    during_check = observer.call("check_build", {"build_id": build_id})
    during_build = observer.call("build", {**request, "overwrite": True})
    release.set()
    thread.join()

    assert during_check.structured["message"] == f"{build_id} is being rebuilt"
    assert during_build.structured["message"] == "output run is being built by another request"
    assert outcome["failed"].structured["message"] == "simulated refusal"
    assert observer.call("check_build", {"build_id": build_id}).structured == {
        "status": "ok",
        "build_id": build_id,
    }
    state = observer.workspace.read_state()
    assert state["reservations"] == {}
    assert list(state["builds"]) == [build_id]
    assert not any(observer.workspace.trash.iterdir())


def test_registry_reads_never_see_a_partial_write(tmp_path: Path) -> None:
    writer = _server(tmp_path, FakeRunner())
    reader = CelluloseForgeMCP(ServerConfig(workspace=tmp_path / "workspace"))
    stop = threading.Event()
    first_write = threading.Event()
    padding = "x" * 20000

    def write() -> None:
        index = 0
        while not stop.is_set():
            builds = {f"build_{index:06x}": {"output": f"builds/{index}", "padding": padding}}
            with writer.workspace.locked():
                writer.workspace.write_state({"builds": builds, "reservations": {}})
            first_write.set()
            index += 1

    thread = threading.Thread(target=write)
    thread.start()
    assert first_write.wait(10)
    try:
        reads = [reader.workspace.read_state() for _ in range(300)]
    finally:
        stop.set()
        thread.join()

    assert all(len(state["builds"]) <= 1 for state in reads)
    assert any(state["builds"] for state in reads)


def test_every_capability_row_carries_the_same_engine_qualifier(tmp_path: Path) -> None:
    server = _server(tmp_path, FakeRunner())

    everything = server.call("list_capabilities", {"all": True}).structured["rows"]
    cellulose = server.call("list_capabilities", {"polymer": "cellulose"}).structured["rows"]

    marked = {
        (row["polymer"], row["force_field"]): row["finite_only_engines"]
        for row in everything
        if "finite_only_engines" in row
    }
    assert marked == {("cellulose", "glycam"): ["amber"], ("chitin", "glycam"): ["amber"]}
    glycam = next(row for row in cellulose if row["force_field"] == "glycam")
    assert glycam["finite_only_engines"] == ["amber"]
    for row in everything:
        for engine in ("gromacs", "openmm", "lammps", "namd"):
            assert engine not in row.get("finite_only_engines", [])


def test_periodic_amber_build_returns_the_cli_refusal(tmp_path: Path) -> None:
    server = _server(tmp_path)

    response = server.call(
        "build",
        {
            "allomorph": "I-beta",
            "shape": "bulk",
            "cells": [3, 3, 4],
            "chain_boundary": "periodic",
            "force_field": "glycam",
            "engines": ["amber"],
        },
    )

    assert response.is_error
    assert response.structured["status"] == "refused"
    assert response.structured["message"].startswith(
        "native Amber output currently supports finite chains only; Amber does not "
        "minimum-image bonded terms across the periodic chain boundary"
    )
    assert "Traceback" not in _serialized(response)
    assert server.workspace.read_state() == {"builds": {}, "reservations": {}}
    _within(response, "error")


def test_fibril_profile_reaches_the_cli_as_one_comma_separated_value(tmp_path: Path) -> None:
    server = _server(tmp_path)
    arguments = server._cli_arguments(
        {"shape": "fibril", "fibril_profile": [2, 3, 2], "face": [1, 1, 0]}, tmp_path / "out"
    )
    position = arguments.index("--fibril-profile")
    assert arguments[position + 1] == "2,3,2"
    assert arguments[arguments.index("--face") + 1 : arguments.index("--face") + 4] == [
        "1",
        "1",
        "0",
    ]


@pytest.mark.parametrize(
    ("force_field", "engines"),
    [
        ("none", []),
        ("glycam", ["gromacs"]),
        ("charmm-drude", ["namd"]),
        ("amoeba", ["openmm"]),
    ],
)
def test_default_engine_matches_the_cli(force_field: str, engines: list[str]) -> None:
    assert core.normalize_build_request({"force_field": force_field})["engines"] == engines


def test_the_reported_atom_count_is_the_number_of_atoms_written() -> None:
    """Finite coordinate-only builds write chain-end atoms the crystal count omits."""
    finite = {"crystallographic_atom_count": 2688, "written_atom_count": 2736}
    assert core.report_atom_count(finite) == 2736
    assert core.report_atom_count({"crystallographic_atom_count": 672}) == 672
    assert core.report_atom_count({"force_field_atom_count": 10, "written_atom_count": 9}) == 10
    assert core.report_atom_count({"written_atom_count": True}) is None


def test_the_removed_crystal_shape_is_refused_with_its_replacement(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``crystal`` duplicated ``bulk``; a caller that still sends it is told so."""
    request = {
        "polymer": "cellulose",
        "allomorph": "I-beta",
        "shape": "crystal",
        "cells": [2, 2, 2],
    }
    with pytest.raises(core.ToolError) as refused:
        core.validate_build_request(request)
    assert refused.value.message == "shape must be one of: unit-cell, bulk, slab, fibril"
    assert refused.value.fix == 'use "bulk"; the duplicate shape name "crystal" has been removed'
    # Any other unknown value keeps the plain refusal.
    with pytest.raises(core.ToolError) as unknown:
        core.validate_build_request({**request, "shape": "sphere"})
    assert unknown.value.fix is None
    # A malformed value is an ordinary refusal, never an internal error.
    for malformed in ([], {}, ["crystal"], 3, None, True):
        with pytest.raises(core.ToolError) as wrong_type:
            core.validate_build_request({**request, "shape": malformed})
        assert wrong_type.value.status == "refused"
        assert wrong_type.value.fix is None

    from cellulose_forge.cli import main  # noqa: PLC0415

    with pytest.raises(SystemExit):
        main(["build", "--allomorph", "I-beta", "--shape", "crystal", "--output", "x.pdb"])
    assert "has been removed; use --shape bulk" in capsys.readouterr().err
