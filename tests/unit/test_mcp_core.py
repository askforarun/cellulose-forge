"""Tests for the MCP adapter core (no MCP SDK required)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge.doctor import DiagnosticCheck
from cellulose_forge.mcp_server import core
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
    assert config_from_arguments([]).workspace == Path("/tmp/somewhere")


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
    assert openff["periodic_only"] == ["bulk", "crystal"]
    assert unfiltered.structured["status"] == "filter_required"
    assert "rows" not in unfiltered.structured
    expected_rows = sum(len(profile.force_fields) for profile in POLYMER_PROFILES.values())
    assert len(everything.structured["rows"]) == expected_rows
    for response in (namd, chitin, unfiltered):
        _within(response, "list_capabilities")
    for row in everything.structured["rows"]:
        capability = POLYMER_PROFILES[row["polymer"]].force_fields[row["force_field"]]
        assert set(row["shapes"]) == capability.shapes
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
