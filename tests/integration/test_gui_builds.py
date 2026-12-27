"""Real GUI builds, from approval to downloadable bundle.

These exercise the whole path the browser drives: the shared request review,
the real ``cellulose-forge build`` subprocess in its own process group, artifact
verification, the manifest and the deterministic ZIP. The requests are the
smallest useful ones for each shape family, so the suite stays quick while
still building a unit cell, a bulk crystal, a slab and a fibril.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge.forcefields import charmm36_directory
from cellulose_forge.jobs import COMPLETED, CONTROL_DIRECTORY, BuildJobs
from cellulose_forge.mcp_server.core import ServerConfig, ToolError

SHAPES: dict[str, dict[str, Any]] = {
    "unit-cell": {"allomorph": "I-beta", "shape": "unit-cell"},
    "bulk": {"allomorph": "I-beta", "shape": "bulk", "cells": [1, 1, 2]},
    "slab": {
        "allomorph": "I-beta",
        "shape": "slab",
        "face": [1, 1, 0],
        "chains_per_layer": 2,
        "layers": 2,
        "degree_polymerization": 2,
        "chain_boundary": "finite",
    },
    "fibril": {
        "allomorph": "I-beta",
        "shape": "fibril",
        "fibril_model": "18-chain",
        "degree_polymerization": 2,
        "chain_boundary": "finite",
    },
}


@pytest.fixture
def jobs(tmp_path: Path) -> Any:
    """A job service on a fresh workspace, always shut down afterwards."""
    service = BuildJobs(ServerConfig(workspace=tmp_path / "workspace"))
    try:
        yield service
    finally:
        service.shutdown(wait=False)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_coordinate_only_build_is_isolated_auditable_and_downloadable(
    tmp_path: Path, jobs: BuildJobs, shape: str
) -> None:
    created = jobs.create_build(SHAPES[shape])
    status = jobs.wait_for_build(created["build_id"], timeout=600)

    assert status["state"] == COMPLETED, status.get("message")
    assert status["request"]["force_field"] == "none"
    assert status["request"]["engines"] == []
    assert status["atoms"] and status["atoms"] > 0
    assert status["download_available"] is True

    workspace = tmp_path / "workspace"
    directory = workspace / "gui-builds" / created["build_id"]
    names = {item["name"] for item in status["files"]}
    assert "structure.pdb" in names
    assert "structure.build_report.json" in names
    for item in status["files"]:
        path = directory / item["name"]
        assert item["bytes"] == path.stat().st_size
        assert item["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = jobs.build_manifest(created["build_id"])
    assert manifest["request"] == status["request"]
    assert manifest["cli"]["arguments"][:2] == ["cellulose-forge", "build"]
    assert "<output-directory>" in manifest["cli"]["display"]

    download = jobs.build_download(created["build_id"])
    with zipfile.ZipFile(download.path) as archive:
        members = archive.namelist()
        contents = {name: archive.read(name) for name in members}
    assert members == ["build_report.json", "manifest.json", "structure.pdb"]
    assert contents["structure.pdb"] == (directory / "structure.pdb").read_bytes()

    # No member may carry local provenance, including the rewritten report.
    joined = b"".join(contents.values()).decode("utf-8", errors="replace")
    for secret in (str(workspace), str(Path.home()), CONTROL_DIRECTORY, "staging"):
        assert secret not in joined
    report = json.loads(contents["build_report.json"])
    assert not str(report.get("requested_output", "")).startswith("/")


def test_the_same_request_is_built_once_and_reused(jobs: BuildJobs) -> None:
    first = jobs.wait_for_build(jobs.create_build(SHAPES["unit-cell"])["build_id"], timeout=600)
    again = jobs.create_build(dict(SHAPES["unit-cell"]))

    assert again["reused"] is True
    assert again["build_id"] == first["build_id"]
    assert again["files"] == first["files"]


def test_a_refused_request_leaves_no_build_behind(tmp_path: Path, jobs: BuildJobs) -> None:
    # A shared-validator refusal: ``alpha`` is a chitin allomorph, not cellulose.
    with pytest.raises(ToolError) as refused:
        jobs.create_build({"allomorph": "alpha", "shape": "unit-cell"})

    assert refused.value.code == "CF_REQUEST_SCOPE"
    assert not (tmp_path / "workspace").exists()


def test_a_real_charmm36_build_packages_every_report_declared_input(tmp_path: Path) -> None:
    force_field = charmm36_directory()
    if not force_field.is_dir():
        pytest.skip("the pinned CHARMM36 force-field release is not installed")
    service = BuildJobs(
        ServerConfig(
            workspace=tmp_path / "workspace",
            charmm_force_field_directory=force_field,
        )
    )
    request = {
        "allomorph": "I-beta",
        "shape": "bulk",
        "cells": [3, 3, 3],
        "chain_boundary": "periodic",
        "force_field": "charmm36",
        "engines": ["gromacs"],
    }
    try:
        created = service.create_build(request)
        status = service.wait_for_build(created["build_id"], timeout=600)
        assert status["state"] == COMPLETED, status.get("message")
        with zipfile.ZipFile(service.build_download(created["build_id"]).path) as archive:
            names = archive.namelist()
    finally:
        service.shutdown(wait=False)

    assert "structure.gro" in names
    assert "system.top" in names
    assert "charmm36.ff/forcefield.itp" in names
    assert not any(Path(name).is_absolute() or ".." in Path(name).parts for name in names)


def test_a_real_glycam_build_packages_amber_inputs_when_tleap_is_available(
    tmp_path: Path,
) -> None:
    tleap = shutil.which("tleap")
    if tleap is None:
        pytest.skip("AmberTools tleap is not installed")
    service = BuildJobs(ServerConfig(workspace=tmp_path / "workspace", tleap_executable=tleap))
    request = {
        "allomorph": "I-beta",
        "shape": "slab",
        "face": [1, 1, 0],
        "chains_per_layer": 8,
        "layers": 6,
        "degree_polymerization": 2,
        "chain_boundary": "finite",
        "padding_longitudinal": 12,
        "force_field": "glycam",
        "engines": ["amber"],
    }
    try:
        created = service.create_build(request)
        status = service.wait_for_build(created["build_id"], timeout=600)
        assert status["state"] == COMPLETED, status.get("message")
        with zipfile.ZipFile(service.build_download(created["build_id"]).path) as archive:
            names = archive.namelist()
    finally:
        service.shutdown(wait=False)

    assert any(name.endswith(".prmtop") for name in names)
    assert any(name.endswith(".inpcrd") for name in names)
