"""The local build-job lifecycle: isolation, bounds, verification and bundles.

These tests drive :class:`~cellulose_forge.jobs.BuildJobs` directly, mostly
with a stand-in builder command so that cancellation, timeouts, process-group
termination and artifact tampering can be provoked deterministically. Real
coordinate-only builds of every supported shape live in
``tests/integration/test_gui_builds.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from cellulose_forge import jobs as jobs_module
from cellulose_forge import openmm as openmm_module
from cellulose_forge.jobs import (
    _ABSOLUTE_PATH,
    CANCELLED,
    CODE_ARTIFACT_LIMIT,
    CODE_ARTIFACT_UNSAFE,
    CODE_BUILD_FAILED,
    CODE_BUNDLE_LOCAL_PATH,
    CODE_CANCELLED,
    CODE_CONFIGURATION,
    CODE_COORDINATE_ONLY,
    CODE_INCOMPLETE,
    CODE_INTERRUPTED,
    CODE_TIMEOUT,
    COMPLETED,
    CONTROL_DIRECTORY,
    FAILED,
    MANIFEST_VERSION,
    MAXIMUM_ARTIFACTS,
    MAXIMUM_LOG_BYTES,
    OPENFF_RUNTIME_MODULES,
    QUEUED,
    RUNNING,
    BuildJob,
    BuildJobs,
    BuildStateError,
    UnknownBuildError,
    _Bounded,
    _without_portable_interpreter_line,
    request_fingerprint,
)
from cellulose_forge.mcp_server.core import ServerConfig, ToolError

UNIT_CELL: dict[str, Any] = {"allomorph": "I-beta", "shape": "unit-cell"}
BULK: dict[str, Any] = {"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2]}

# A stand-in builder: it writes the artifacts named on its command line and a
# matching build report, so artifact verification sees a realistic build.
WRITE_ARTIFACTS = """
import json, pathlib, sys
directory = pathlib.Path(sys.argv[1])
directory.mkdir(parents=True, exist_ok=True)
names = [name for name in sys.argv[2].split(",") if name]
for name in names:
    (directory / name).write_text(sys.argv[3], encoding="utf-8")
(directory / "structure.build_report.json").write_text(
    json.dumps(
        {
            "allomorph": "I-beta",
            "shape": "unit-cell",
            "polymer": "cellulose",
            "atom_count": 84,
            "md_engines": [],
            "outputs": {f"coordinates_{index}": name for index, name in enumerate(names)},
        }
    ),
    encoding="utf-8",
)
"""

# A build that writes a symbolic link where the report promises a file.
SYMLINK_ARTIFACT = """
import json, os, pathlib, sys
directory = pathlib.Path(sys.argv[1])
directory.mkdir(parents=True, exist_ok=True)
os.symlink(sys.argv[2], directory / "structure.pdb")
(directory / "structure.build_report.json").write_text(
    json.dumps({"outputs": {"coordinates": "structure.pdb"}, "atom_count": 1}),
    encoding="utf-8",
)
"""

# A build that starts a child of its own and then waits, like an external
# engine would. The child's process ID is recorded so a test can prove that
# terminating the build terminated its whole process group.
SPAWN_AND_WAIT = """
import pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
pathlib.Path(sys.argv[2]).write_text(str(child.pid), encoding="utf-8")
time.sleep(300)
"""

# A build whose report records the atom count it is given, so a test can make
# an honest report carry a number that is also the launch's process ID.
COUNTED_REPORT = """
import json, pathlib, sys
directory = pathlib.Path(sys.argv[1])
directory.mkdir(parents=True, exist_ok=True)
(directory / "structure.pdb").write_text("REMARK coordinates\\n", encoding="utf-8")
(directory / "structure.build_report.json").write_text(
    json.dumps({"outputs": {"coordinates": "structure.pdb"}, "atom_count": int(sys.argv[2])}),
    encoding="utf-8",
)
"""

NOISY_FAILURE = """
import sys
sys.stderr.write("failed while reading /opt/forge/secret/params.prm " + "x" * 2000)
raise SystemExit(3)
"""

LOUD_SUCCESS = """
import json, pathlib, sys
directory = pathlib.Path(sys.argv[1])
directory.mkdir(parents=True, exist_ok=True)
(directory / "structure.pdb").write_text("REMARK ok\\n", encoding="utf-8")
(directory / "structure.build_report.json").write_text(
    json.dumps({"outputs": {"coordinates": "structure.pdb"}, "atom_count": 1}), encoding="utf-8"
)
sys.stdout.write("y" * int(sys.argv[2]))
"""

DIRECTORY_ARTIFACT = """
import json, pathlib, sys
directory = pathlib.Path(sys.argv[1])
force_field = directory / "charmm36.ff"
(force_field / "subdir").mkdir(parents=True, exist_ok=True)
(force_field / "forcefield.itp").write_text("; force field\\n", encoding="utf-8")
(force_field / "subdir" / "residues.rtp").write_text("; residues\\n", encoding="utf-8")
(force_field / "subdir" / "reference.build_report.json").write_text(
    "{}\\n", encoding="utf-8"
)
(directory / "structure.pdb").write_text("REMARK coordinates\\n", encoding="utf-8")
(directory / "unreported.txt").write_text("not in the report\\n", encoding="utf-8")
(directory / "build_report.json").write_text(
    json.dumps({
        "outputs": {
            "coordinates": "structure.pdb",
            "gromacs_force_field": "charmm36.ff",
            "reference_metadata": "charmm36.ff/subdir/reference.build_report.json",
        },
        "atom_count": 1,
    }),
    encoding="utf-8",
)
"""

DIRECTORY_SYMLINK = """
import json, os, pathlib, sys
directory = pathlib.Path(sys.argv[1])
force_field = directory / "charmm36.ff"
force_field.mkdir(parents=True, exist_ok=True)
os.symlink(sys.argv[2], force_field / "escaped.itp")
(directory / "build_report.json").write_text(
    json.dumps({"outputs": {"gromacs_force_field": "charmm36.ff"}, "atom_count": 1}),
    encoding="utf-8",
)
"""


def command(script: str, *extra: str) -> Any:
    """A builder command that runs ``script`` with the job directory first."""

    def build(_request: Mapping[str, Any], output: Path) -> Sequence[str]:
        return [sys.executable, "-c", script, str(output), *extra]

    return build


def artifacts(names: Sequence[str], body: str = "REMARK coordinates\n") -> Any:
    """A builder command that writes ``names`` plus a matching report."""
    return command(WRITE_ARTIFACTS, ",".join(names), body)


@contextmanager
def service(workspace: Path, *, builder: Any = None, timeout: float = 120.0) -> Iterator[BuildJobs]:
    """One job service, always shut down so no worker outlives a test."""
    service_jobs = BuildJobs(
        ServerConfig(workspace=workspace, build_timeout_seconds=timeout), command=builder
    )
    try:
        yield service_jobs
    finally:
        service_jobs.shutdown(wait=False)


def settled(service_jobs: BuildJobs, build_id: str) -> dict[str, Any]:
    """Run one build to completion and return its final status."""
    return service_jobs.wait_for_build(build_id, timeout=180)


def finished(service_jobs: BuildJobs, request: Mapping[str, Any]) -> dict[str, Any]:
    """Approve one request and wait for the build to settle."""
    return settled(service_jobs, service_jobs.create_build(request)["build_id"])


def until(predicate: Any, timeout: float = 30.0) -> bool:
    """Poll a predicate; background work is only observable after it happens."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def dead_pid() -> int:
    """The process ID of a child that has already been reaped."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def rewrite_record(workspace: Path, build_id: str, **changes: Any) -> None:
    """Edit one stored job record, as a crashed launch would leave it."""
    path = workspace / CONTROL_DIRECTORY / "jobs.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["jobs"][build_id].update(changes)
    path.write_text(json.dumps(stored), encoding="utf-8")


def store_record(workspace: Path, build_id: str, record: Mapping[str, Any]) -> None:
    """Replace one stored job record, as a worker's own write would."""
    path = workspace / CONTROL_DIRECTORY / "jobs.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["jobs"][build_id] = dict(record)
    path.write_text(json.dumps(stored), encoding="utf-8")


def drop_record(workspace: Path, build_id: str) -> None:
    """Remove one stored job record, as a deletion of that build would."""
    path = workspace / CONTROL_DIRECTORY / "jobs.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["jobs"].pop(build_id, None)
    path.write_text(json.dumps(stored), encoding="utf-8")


def read_record(workspace: Path, build_id: str) -> dict[str, Any]:
    """One stored job record, exactly as the registry holds it."""
    path = workspace / CONTROL_DIRECTORY / "jobs.json"
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))["jobs"][build_id]
    return record


class _ProcessesThatSettle(dict[str, Any]):
    """A process map that replays a concurrent registry write when it is read.

    Reading the map is the step a cancellation takes between deciding there is
    no process to signal and recording the cancellation, so a hook here lands
    one interleaving precisely: the worker's completing write arriving in that
    window. The hook runs once and the map itself stays empty, which is what a
    worker that has already finished and removed its process leaves behind.
    """

    def __init__(self, settle: Any) -> None:
        super().__init__()
        self._settle = settle

    def get(self, key: str, default: Any = None) -> Any:
        settle, self._settle = self._settle, None
        if settle is not None:
            settle()
        return super().get(key, default)


# -- refusals before anything is created ------------------------------------


def test_browsing_and_refusing_never_create_a_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace) as service_jobs:
        with pytest.raises(UnknownBuildError):
            service_jobs.build_status("gui_" + "0" * 24)
        with pytest.raises(ToolError):
            service_jobs.create_build({"allomorph": "I-beta", "shape": "slab"})
        assert service_jobs.recover_interrupted() == []
        assert not workspace.exists()


@pytest.mark.parametrize("force_field", ["charmm36", "glycam", "openff", "opls-aa", "opls-aa-sei"])
def test_supported_force_field_requests_enter_the_same_job_lifecycle(
    tmp_path: Path, force_field: str
) -> None:
    request = {
        **BULK,
        "chain_boundary": "periodic",
        "force_field": force_field,
        "engines": ["gromacs"],
    }
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, request)

    assert built["state"] == COMPLETED
    assert built["request"]["force_field"] == force_field


def test_polarizable_request_remains_outside_the_local_gui(tmp_path: Path) -> None:
    request = {
        "allomorph": "I-beta",
        "shape": "slab",
        "face": [1, 1, 0],
        "chains_per_layer": 4,
        "layers": 2,
        "degree_polymerization": 4,
        "chain_boundary": "finite",
        "padding_longitudinal": 12,
        "force_field": "charmm-drude",
        "engines": ["openmm"],
    }
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        with pytest.raises(ToolError) as refused:
            jobs.create_build(request)

    assert refused.value.code == CODE_COORDINATE_ONLY
    assert not workspace.exists()


OTHER_PYTHON = "/configured/openmm/python"


@pytest.mark.parametrize(
    ("force_field", "engines", "working", "message"),
    [
        # OpenFF runs in the GUI's interpreter for every engine; a separately
        # configured OpenMM interpreter does not help it.
        ("openff", ["gromacs"], {OTHER_PYTHON}, "openff.toolkit"),
        ("openff", ["openmm"], {OTHER_PYTHON}, "openff.toolkit"),
        # OPLS OpenMM output runs in the configured interpreter.
        ("opls-aa", ["openmm"], {sys.executable}, "import openmm"),
        ("opls-aa-sei", ["openmm"], {sys.executable}, "import openmm"),
        ("opls-aa", ["lammps"], {sys.executable}, "import openmm"),
    ],
)
def test_optional_python_runtimes_are_refused_before_reservation(  # noqa: PLR0913
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    force_field: str,
    engines: list[str],
    working: set[str],
    message: str,
) -> None:
    monkeypatch.setattr(jobs_module, "_python_imports", lambda python, *_modules: python in working)
    config = ServerConfig(workspace=tmp_path / "workspace", openmm_python=OTHER_PYTHON)
    jobs = BuildJobs(config)
    request = {
        **BULK,
        "chain_boundary": "periodic",
        "force_field": force_field,
        "engines": engines,
    }
    try:
        with pytest.raises(ToolError) as refused:
            jobs.create_build(request)
    finally:
        jobs.shutdown(wait=False)

    assert refused.value.code == CODE_CONFIGURATION
    assert message in str(refused.value.message)
    assert not config.workspace.exists()


@pytest.mark.parametrize(
    ("force_field", "engines", "openmm_python", "expected"),
    [
        ("openff", ["gromacs"], OTHER_PYTHON, [(sys.executable, OPENFF_RUNTIME_MODULES)]),
        ("openff", ["openmm"], OTHER_PYTHON, [(sys.executable, OPENFF_RUNTIME_MODULES)]),
        ("opls-aa", ["openmm"], OTHER_PYTHON, [(OTHER_PYTHON, ("openmm",))]),
        ("opls-aa-sei", ["openmm"], None, [(sys.executable, ("openmm",))]),
        ("opls-aa", ["gromacs", "lammps"], OTHER_PYTHON, [(OTHER_PYTHON, ("openmm",))]),
        ("charmm36", ["gromacs"], OTHER_PYTHON, []),
    ],
)
def test_each_runtime_probe_asks_the_interpreter_the_build_will_use(  # noqa: PLR0913
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    force_field: str,
    engines: list[str],
    openmm_python: str | None,
    expected: list[tuple[str, tuple[str, ...]]],
) -> None:
    probes: list[tuple[str, tuple[str, ...]]] = []

    def record(python: str, *modules: str) -> bool:
        probes.append((python, modules))
        return True

    monkeypatch.setattr(jobs_module, "_python_imports", record)
    config = ServerConfig(workspace=tmp_path / "workspace", openmm_python=openmm_python)
    jobs = BuildJobs(config)
    request = {**BULK, "chain_boundary": "periodic", "force_field": force_field}
    try:
        jobs._refuse_missing_configuration({**request, "engines": engines})
    finally:
        jobs.shutdown(wait=False)

    assert probes == expected


def test_the_runtime_probe_reports_real_imports() -> None:
    assert jobs_module._python_imports(sys.executable, "json", "pathlib")
    assert not jobs_module._python_imports(sys.executable, "json", "cellulose_forge_no_such_module")
    assert not jobs_module._python_imports("cellulose-forge-test-missing-python", "json")


@pytest.mark.parametrize("force_field", ["opls-aa", "opls-aa-sei"])
@pytest.mark.parametrize("engine", ["gromacs"])
def test_self_contained_opls_outputs_need_no_optional_python_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force_field: str,
    engine: str,
) -> None:
    monkeypatch.setattr(jobs_module, "_python_imports", lambda *_args: False)
    request = {
        **BULK,
        "chain_boundary": "periodic",
        "force_field": force_field,
        "engines": [engine],
    }
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, request)

    assert built["state"] == COMPLETED


def test_real_glycam_build_is_refused_before_reservation_without_tleap(tmp_path: Path) -> None:
    config = ServerConfig(
        workspace=tmp_path / "workspace",
        tleap_executable="cellulose-forge-test-missing-tleap",
    )
    jobs = BuildJobs(config)
    request = {
        **BULK,
        "chain_boundary": "periodic",
        "force_field": "glycam",
        "engines": ["gromacs"],
    }
    try:
        with pytest.raises(ToolError) as refused:
            jobs.create_build(request)
    finally:
        jobs.shutdown(wait=False)

    assert refused.value.code == CODE_CONFIGURATION
    assert not config.workspace.exists()


def test_coordinate_requests_may_not_smuggle_an_engine(tmp_path: Path) -> None:
    # The shared validator refuses this before the coordinate-only gate: an
    # engine without a force field is not a coordinate-only request.
    with service(tmp_path / "workspace") as service_jobs, pytest.raises(ToolError) as refused:
        service_jobs.create_build({**UNIT_CELL, "engines": ["gromacs"]})

    assert refused.value.code == "CF_ENGINE_FORCE_FIELD_MISMATCH"


def test_an_incomplete_request_is_refused_before_a_directory_is_reserved(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace) as service_jobs, pytest.raises(ToolError) as refused:
        service_jobs.create_build({"allomorph": "I-beta", "shape": "slab", "face": [1, 1, 0]})

    assert refused.value.code == CODE_INCOMPLETE
    assert "chains per layer" in str(refused.value.message)
    assert not workspace.exists()


@pytest.mark.parametrize(
    "build_id", ["", "unknown", "../etc/passwd", "gui_" + "0" * 23, "gui_" + "Z" * 24]
)
def test_only_a_server_generated_identifier_can_name_a_build(tmp_path: Path, build_id: str) -> None:
    with service(tmp_path / "workspace") as service_jobs, pytest.raises(UnknownBuildError):
        service_jobs.build_status(build_id)


# -- duplicate submission and reuse -----------------------------------------


def test_an_identical_request_while_running_returns_the_same_job(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    with service(tmp_path / "workspace", builder=command(SPAWN_AND_WAIT, str(marker))) as jobs:
        first = jobs.create_build(UNIT_CELL)
        assert until(marker.is_file)

        second = jobs.create_build(dict(UNIT_CELL))

        assert second["build_id"] == first["build_id"]
        assert second["reused"] is True
        assert second["state"] in {QUEUED, RUNNING}
        assert jobs.cancel_build(first["build_id"])["state"] == CANCELLED


def test_shutdown_terminates_a_running_process_group_and_settles_the_job(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "child.pid"
    service_jobs = BuildJobs(
        ServerConfig(workspace=tmp_path / "workspace", build_timeout_seconds=300),
        command=command(SPAWN_AND_WAIT, str(marker)),
    )
    created = service_jobs.create_build(UNIT_CELL)
    assert until(marker.is_file)
    child_pid = int(marker.read_text(encoding="utf-8"))

    started = time.monotonic()
    service_jobs.shutdown(wait=False)

    assert time.monotonic() - started < 10
    assert until(lambda: not jobs_module._process_is_alive(child_pid, None))
    assert service_jobs.build_status(created["build_id"])["state"] == CANCELLED


def test_a_completed_request_is_reused_and_never_overwritten(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        first = finished(jobs, UNIT_CELL)
        assert first["state"] == COMPLETED
        built = workspace / "gui-builds" / first["build_id"] / "structure.pdb"
        written = built.stat().st_mtime_ns

        again = jobs.create_build(dict(UNIT_CELL))

        assert again["build_id"] == first["build_id"]
        assert again["reused"] is True
        assert again["files"] == first["files"]
        assert built.stat().st_mtime_ns == written
        # After an explicit deletion the same request may be built again.
        jobs.delete_build(first["build_id"])
        rebuilt = finished(jobs, UNIT_CELL)
        assert rebuilt["build_id"] != first["build_id"]
        assert rebuilt["fingerprint"] == first["fingerprint"]


def test_different_requests_get_different_opaque_identifiers(tmp_path: Path) -> None:
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"])) as jobs:
        unit = finished(jobs, UNIT_CELL)
        bulk = finished(jobs, BULK)

    assert unit["build_id"] != bulk["build_id"]
    assert unit["fingerprint"] != bulk["fingerprint"]
    # The identifier is opaque: it carries no part of the request fingerprint.
    assert unit["fingerprint"][:8] not in unit["build_id"]
    assert request_fingerprint(unit["request"]) == unit["fingerprint"]


# -- cancellation, timeout and process groups -------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX-only")
def test_cancelling_a_running_build_terminates_its_whole_process_group(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    with service(tmp_path / "workspace", builder=command(SPAWN_AND_WAIT, str(marker))) as jobs:
        created = jobs.create_build(UNIT_CELL)
        assert until(marker.is_file)
        descendant = int(marker.read_text(encoding="utf-8"))

        cancelled = jobs.cancel_build(created["build_id"])

        assert cancelled["state"] == CANCELLED
        assert cancelled["code"] == CODE_CANCELLED
        assert cancelled["download_available"] is False
        assert until(lambda: not _alive(descendant)), "the build's child outlived its parent"
        assert jobs.build_log(created["build_id"])["state"] == CANCELLED


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover - reparented and not ours
        return True
    return True


def test_a_queued_build_can_be_cancelled_before_it_starts(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    with service(tmp_path / "workspace", builder=command(SPAWN_AND_WAIT, str(marker))) as jobs:
        running = jobs.create_build(UNIT_CELL)
        assert until(marker.is_file)
        queued = jobs.create_build(BULK)
        assert queued["state"] == QUEUED

        cancelled = jobs.cancel_build(queued["build_id"])

        assert cancelled["state"] == CANCELLED
        assert cancelled["code"] == CODE_CANCELLED
        assert jobs.cancel_build(running["build_id"])["state"] == CANCELLED


def test_cancelling_a_finished_build_is_refused(tmp_path: Path) -> None:
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
        with pytest.raises(BuildStateError) as refused:
            jobs.cancel_build(built["build_id"])

    assert "already completed" in str(refused.value.message)


def test_a_cancellation_cannot_overwrite_a_build_that_completed_first(tmp_path: Path) -> None:
    # The window the state check and the cancelling write must share: the
    # record says running when the cancellation starts, and the worker's
    # completing write lands before the cancellation records anything. A check
    # made outside the transaction would be stale by then, and writing the
    # cancellation would discard the completed state and the verified files,
    # leaving the manifest and bundle on disk with nothing referring to them.
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
        build_id = built["build_id"]
        completed = read_record(workspace, build_id)
        bundle = workspace / CONTROL_DIRECTORY / "bundles" / f"{build_id}.zip"
        manifest = workspace / CONTROL_DIRECTORY / "manifests" / f"{build_id}.json"
        assert bundle.is_file() and manifest.is_file()
        rewrite_record(
            workspace,
            build_id,
            state=RUNNING,
            completed_at=None,
            atoms=None,
            files=[],
            report=None,
            manifest=None,
            bundle=None,
        )
        jobs._processes = _ProcessesThatSettle(lambda: store_record(workspace, build_id, completed))

        with pytest.raises(BuildStateError) as refused:
            jobs.cancel_build(build_id)

        assert "already completed" in str(refused.value.message)
        assert read_record(workspace, build_id) == completed
        assert bundle.is_file() and manifest.is_file()
        assert jobs.build_download(build_id).path == bundle
        assert jobs.build_status(build_id)["download_available"] is True
        # A refused cancellation leaves no mark that would skip a later build.
        assert build_id not in jobs._cancelled


def test_a_cancellation_does_not_resurrect_a_build_deleted_in_that_window(tmp_path: Path) -> None:
    # The same window, with the build finished and then deleted inside it: the
    # cancellation has nothing to cancel, so it reports an unknown build rather
    # than storing a record for a build whose files and directory are gone.
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        build_id = finished(jobs, UNIT_CELL)["build_id"]
        rewrite_record(workspace, build_id, state=RUNNING, completed_at=None)
        jobs._processes = _ProcessesThatSettle(lambda: drop_record(workspace, build_id))

        with pytest.raises(UnknownBuildError):
            jobs.cancel_build(build_id)

        registry = (workspace / CONTROL_DIRECTORY / "jobs.json").read_text(encoding="utf-8")
        assert build_id not in json.loads(registry)["jobs"]
        assert build_id not in jobs._cancelled


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX-only")
def test_a_timed_out_build_is_failed_and_leaves_no_descendant(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    builder = command(SPAWN_AND_WAIT, str(marker))
    with service(tmp_path / "workspace", builder=builder, timeout=1.0) as jobs:
        created = jobs.create_build(UNIT_CELL)
        assert until(marker.is_file)
        descendant = int(marker.read_text(encoding="utf-8"))

        timed_out = settled(jobs, created["build_id"])

        assert timed_out["state"] == FAILED
        assert timed_out["code"] == CODE_TIMEOUT
        assert "1 s time limit" in timed_out["message"]
        assert until(lambda: not _alive(descendant)), "a descendant outlived the timeout"


# -- restart recovery --------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="process probing is POSIX-only")
def test_a_restart_fails_jobs_an_earlier_launch_left_running(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
    rewrite_record(
        workspace,
        built["build_id"],
        state=RUNNING,
        pid=dead_pid(),
        process_identity=None,
        completed_at=None,
    )

    with service(workspace) as relaunched:
        recovered = relaunched.recover_interrupted()
        status = relaunched.build_status(built["build_id"])

    assert recovered == []  # construction already recovered it
    assert status["state"] == FAILED
    assert status["code"] == CODE_INTERRUPTED
    assert "interrupted" in status["message"]


def test_a_live_launch_keeps_its_own_running_jobs(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    marker = tmp_path / "child.pid"
    with service(workspace, builder=command(SPAWN_AND_WAIT, str(marker))) as jobs:
        created = jobs.create_build(UNIT_CELL)
        assert until(marker.is_file)
        assert until(lambda: jobs.build_status(created["build_id"])["state"] == RUNNING)

        assert jobs.recover_interrupted() == []
        assert jobs.build_status(created["build_id"])["state"] == RUNNING
        jobs.cancel_build(created["build_id"])


def test_a_record_from_another_host_is_never_reclaimed() -> None:
    elsewhere = BuildJob(
        build_id="gui_" + "0" * 24,
        fingerprint="f",
        request={},
        state=RUNNING,
        created_at="2026-01-01T00:00:00Z",
        host="another-machine",
        pid=1,
    )

    assert jobs_module.owner_is_alive(elsewhere) is True
    assert jobs_module.owner_is_alive(BuildJob.from_dict({**elsewhere.to_dict(), "pid": 0})) is True


# -- artifact verification ---------------------------------------------------


@pytest.mark.parametrize("name", ["", ".", "..", "../escape.pdb"])
def test_an_artifact_name_outside_the_build_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ToolError) as refused:
        BuildJobs._verified_path(tmp_path, name)

    assert refused.value.code == CODE_ARTIFACT_UNSAFE


def test_report_declared_directories_are_expanded_but_unnamed_files_are_excluded(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    request = {
        **BULK,
        "chain_boundary": "periodic",
        "force_field": "charmm36",
        "engines": ["gromacs"],
    }
    with service(workspace, builder=command(DIRECTORY_ARTIFACT)) as jobs:
        built = finished(jobs, request)
        with zipfile.ZipFile(jobs.build_download(built["build_id"]).path) as archive:
            names = archive.namelist()

    assert built["state"] == COMPLETED
    assert "charmm36.ff/forcefield.itp" in names
    assert "charmm36.ff/subdir/residues.rtp" in names
    assert "charmm36.ff/subdir/reference.build_report.json" in names
    assert "structure.pdb" in names
    assert "unreported.txt" not in names


def test_a_symlink_inside_a_report_declared_directory_fails_the_build(tmp_path: Path) -> None:
    outside = tmp_path / "outside.itp"
    outside.write_text("private\n", encoding="utf-8")
    request = {
        **BULK,
        "chain_boundary": "periodic",
        "force_field": "charmm36",
        "engines": ["gromacs"],
    }
    with service(tmp_path / "workspace", builder=command(DIRECTORY_SYMLINK, str(outside))) as jobs:
        status = finished(jobs, request)

    assert status["state"] == FAILED
    assert status["code"] == CODE_ARTIFACT_UNSAFE


def test_a_symlinked_artifact_fails_the_build(tmp_path: Path) -> None:
    outside = tmp_path / "outside.pdb"
    outside.write_text("REMARK outside\n", encoding="utf-8")
    with service(tmp_path / "workspace", builder=command(SYMLINK_ARTIFACT, str(outside))) as jobs:
        status = finished(jobs, UNIT_CELL)

        assert status["state"] == FAILED
        assert status["code"] == CODE_ARTIFACT_UNSAFE
        assert status["download_available"] is False


def test_a_symlink_planted_after_completion_is_neither_served_nor_archived(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    secret = tmp_path / "secret.pdb"
    secret.write_text("REMARK private\n", encoding="utf-8")
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
        directory = workspace / "gui-builds" / built["build_id"]
        # An unnamed symlink is outside the allowlist, so it never joins the bundle.
        (directory / "planted.pdb").symlink_to(secret)
        assert (
            "planted.pdb"
            not in zipfile.ZipFile(jobs.build_download(built["build_id"]).path).namelist()
        )

        # Replacing a verified artifact with a link stops the download instead.
        (directory / "structure.pdb").unlink()
        (directory / "structure.pdb").symlink_to(secret)
        with pytest.raises(ToolError) as refused:
            jobs.build_download(built["build_id"])

    assert refused.value.code == CODE_ARTIFACT_UNSAFE


def test_a_changed_artifact_stops_the_verified_download(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
        path = workspace / "gui-builds" / built["build_id"] / "structure.pdb"
        path.write_text("REMARK tampered\n", encoding="utf-8")

        with pytest.raises(ToolError) as refused:
            jobs.build_download(built["build_id"])

    assert refused.value.code == CODE_ARTIFACT_UNSAFE
    assert "changed after the build was verified" in refused.value.message


def test_a_build_without_a_report_fails(tmp_path: Path) -> None:
    quiet = command("import sys\n")
    with service(tmp_path / "workspace", builder=quiet) as jobs:
        status = finished(jobs, UNIT_CELL)

    assert status["state"] == FAILED
    assert status["code"] == CODE_BUILD_FAILED


def test_a_failing_builder_is_recorded_with_a_bounded_redacted_diagnostic(
    tmp_path: Path,
) -> None:
    with service(tmp_path / "workspace", builder=command(NOISY_FAILURE)) as jobs:
        status = finished(jobs, UNIT_CELL)
        log = jobs.build_log(status["build_id"])

    assert status["state"] == FAILED
    assert status["code"] == CODE_BUILD_FAILED
    assert len(status["message"]) <= jobs_module.MAXIMUM_DIAGNOSTIC_CHARACTERS + 80
    assert "/opt/forge/secret" not in status["message"]
    assert "/opt/forge/secret" not in log["log"]
    assert log["exit_status"] == 3


# -- bounded output and resource ceilings ------------------------------------


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_the_output_sink_keeps_exactly_its_limit(extra: int) -> None:
    sink = _Bounded(10)
    sink.add(b"x" * (10 + extra))

    assert len(sink.text()) == min(10, 10 + extra)
    assert sink.dropped == max(0, extra)


def test_a_loud_build_is_logged_within_the_byte_limit(tmp_path: Path) -> None:
    builder = command(LOUD_SUCCESS, str(MAXIMUM_LOG_BYTES * 2))
    with service(tmp_path / "workspace", builder=builder) as jobs:
        status = finished(jobs, UNIT_CELL)
        log = jobs.build_log(status["build_id"])

    assert status["state"] == COMPLETED
    assert log["bytes_limit"] == MAXIMUM_LOG_BYTES
    assert len(log["log"]) <= MAXIMUM_LOG_BYTES
    assert "output truncated" in log["log"] or len(log["log"]) == MAXIMUM_LOG_BYTES


@pytest.mark.parametrize("count", [MAXIMUM_ARTIFACTS - 1, MAXIMUM_ARTIFACTS])
def test_the_artifact_count_is_bounded_at_its_exact_limit(tmp_path: Path, count: int) -> None:
    # The report counts as one artifact, so ``count`` coordinate files plus the
    # report is the boundary the packager accepts.
    names = [f"structure_{index:03d}.pdb" for index in range(count)]
    with service(tmp_path / "workspace", builder=artifacts(names)) as jobs:
        status = finished(jobs, UNIT_CELL)

    if count + 1 <= MAXIMUM_ARTIFACTS:
        assert status["state"] == COMPLETED
        assert len(status["files"]) == count + 1
    else:
        assert status["state"] == FAILED
        assert status["code"] == CODE_ARTIFACT_LIMIT


def test_an_oversized_artifact_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs_module, "MAXIMUM_ARTIFACT_BYTES", 8)
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"], "x" * 9)) as jobs:
        status = finished(jobs, UNIT_CELL)

    assert status["state"] == FAILED
    assert status["code"] == CODE_ARTIFACT_LIMIT


def test_an_oversized_build_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs_module, "MAXIMUM_BUNDLE_BYTES", 64)
    names = ["structure_a.pdb", "structure_b.pdb"]
    with service(tmp_path / "workspace", builder=artifacts(names, "x" * 40)) as jobs:
        status = finished(jobs, UNIT_CELL)

    assert status["state"] == FAILED
    assert status["code"] == CODE_ARTIFACT_LIMIT


# -- manifest, checksums and the bundle --------------------------------------


def test_the_manifest_records_checksums_and_a_sanitized_command(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
        manifest = jobs.build_manifest(built["build_id"])
        report = jobs.build_report(built["build_id"])

    assert manifest["manifest_version"] == MANIFEST_VERSION
    assert manifest["status"] == COMPLETED
    assert manifest["request"] == built["request"]
    assert manifest["cellulose_forge_version"]
    assert manifest["created_at"] and manifest["started_at"] and manifest["completed_at"]
    assert manifest["cli"]["arguments"][:2] == ["cellulose-forge", "build"]
    assert "<output-directory>" in manifest["cli"]["display"]
    assert manifest["bundle_members"] == ["build_report.json", "manifest.json", "structure.pdb"]
    assert report["report"]["outputs"] == {"coordinates_0": "structure.pdb"}

    for item in manifest["files"]:
        path = workspace / "gui-builds" / built["build_id"] / item["name"]
        assert item["bytes"] == path.stat().st_size
        assert item["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_bundle_is_deterministic_and_carries_only_the_allowlist(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
        download = jobs.build_download(built["build_id"])
        first = download.path.read_bytes()
        record = jobs._lookup(built["build_id"])
        jobs._write_bundle(record)
        second = download.path.read_bytes()

    assert first == second, "the same verified build must package to the same bytes"
    assert download.filename == f"cellulose-forge-{built['build_id']}.zip"
    assert download.media_type == "application/zip"
    with zipfile.ZipFile(download.path) as archive:
        names = archive.namelist()
        assert names == ["build_report.json", "manifest.json", "structure.pdb"]
        assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        members = {name: archive.read(name).decode("utf-8") for name in names}
    assert CONTROL_DIRECTORY not in str(members)
    assert "jobs.json" not in str(members)
    assert str(workspace) not in str(members)
    assert str(Path.home()) not in str(members)
    assert json.loads(members["manifest.json"])["build_id"] == built["build_id"]


def test_a_coordinate_file_carrying_a_local_path_refuses_the_bundle(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    leaky = "REMARK parameters from /opt/forge/params.prm\n"
    with service(workspace, builder=artifacts(["structure.pdb"], leaky)) as jobs:
        built = finished(jobs, UNIT_CELL)

        assert built["state"] == COMPLETED
        assert built["download_available"] is False
        assert built["bundle"]["code"] == CODE_BUNDLE_LOCAL_PATH
        assert "structure.pdb" in built["bundle"]["message"]
        with pytest.raises(ToolError) as refused:
            jobs.build_download(built["build_id"])
        assert refused.value.code == CODE_BUNDLE_LOCAL_PATH
        # The protected local build stays available for inspection.
        assert (workspace / "gui-builds" / built["build_id"] / "structure.pdb").is_file()


@pytest.mark.parametrize("local_path", ["/srv/project/file.prm", "/gpfs/work/params.dat"])
def test_arbitrary_posix_roots_are_refused_from_bundles(tmp_path: Path, local_path: str) -> None:
    with service(
        tmp_path / "workspace",
        builder=artifacts(["structure.pdb"], f"REMARK parameters from {local_path}\n"),
    ) as jobs:
        built = finished(jobs, UNIT_CELL)

    assert built["state"] == COMPLETED
    assert built["bundle"]["code"] == CODE_BUNDLE_LOCAL_PATH


RUNNER_LINE = "#!/usr/bin/env python3"


def test_a_generated_runner_with_the_standard_interpreter_line_bundles(tmp_path: Path) -> None:
    runner = f"{RUNNER_LINE}\nimport openmm\n"
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"], runner)) as jobs:
        built = finished(jobs, UNIT_CELL)

        assert built["state"] == COMPLETED
        assert built["download_available"] is True
        with zipfile.ZipFile(jobs.build_download(built["build_id"]).path) as archive:
            assert archive.read("structure.pdb").decode("utf-8") == runner


def test_the_real_openmm_runner_template_passes_the_bundle_scan() -> None:
    rendered = openmm_module._RUNNER.encode("utf-8")
    assert rendered.startswith(RUNNER_LINE.encode() + b"\n")
    assert not _ABSOLUTE_PATH.search(_without_portable_interpreter_line(rendered))
    # The pattern itself is unchanged: it still sees the line when asked to.
    assert _ABSOLUTE_PATH.search(rendered.decode("utf-8"))


@pytest.mark.parametrize(
    "content",
    [
        f"{RUNNER_LINE} /srv/project/tool.py\nprint()\n",  # text appended to the line
        "#!/srv/envs/forge/bin/python\nprint()\n",  # an interpreter at a local path
        "#!/usr/bin/env python\nprint()\n",  # not the listed line
        f"{RUNNER_LINE}\r\nprint()\n",  # carriage return
        f"print()\n{RUNNER_LINE}\n",  # the same text on a later line
        f"{RUNNER_LINE}\nLOADER = '/usr/bin/env'\n",  # the same path in the body
        f"{RUNNER_LINE}\nopen('/srv/project/file.prm')\n",  # a local path after the line
        f" {RUNNER_LINE}\nprint()\n",  # leading whitespace
        RUNNER_LINE,  # no terminating newline
    ],
)
def test_only_the_exact_first_interpreter_line_is_set_aside(tmp_path: Path, content: str) -> None:
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"], content)) as jobs:
        built = finished(jobs, UNIT_CELL)

    assert built["state"] == COMPLETED
    assert built["bundle"]["code"] == CODE_BUNDLE_LOCAL_PATH


def test_an_identity_on_the_interpreter_line_is_still_refused(tmp_path: Path) -> None:
    # The identity scan reads the whole member, first line included.
    content = f"{RUNNER_LINE}\n# written under {Path.home()}\n"
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"], content)) as jobs:
        built = finished(jobs, UNIT_CELL)

    assert built["bundle"]["code"] == CODE_BUNDLE_LOCAL_PATH


def test_a_report_count_equal_to_the_process_id_still_bundles(tmp_path: Path) -> None:
    # A number is not provenance. An honest report whose atom count happens to
    # equal the launch's process ID must still package, so the bundle scan
    # looks for local text and absolute paths only.
    with service(tmp_path / "workspace", builder=command(COUNTED_REPORT, str(os.getpid()))) as jobs:
        built = finished(jobs, UNIT_CELL)

        assert built["state"] == COMPLETED
        assert built["atoms"] == os.getpid()
        assert built["download_available"] is True
        assert "bundle" not in built
        with zipfile.ZipFile(jobs.build_download(built["build_id"]).path) as archive:
            report = json.loads(archive.read("build_report.json"))

    assert report["atom_count"] == os.getpid()


def test_a_coordinate_file_naming_the_home_directory_refuses_the_bundle(tmp_path: Path) -> None:
    leaky = f"REMARK written under {Path.home()}\n"
    with service(tmp_path / "workspace", builder=artifacts(["structure.pdb"], leaky)) as jobs:
        built = finished(jobs, UNIT_CELL)

    assert built["state"] == COMPLETED
    assert built["bundle"]["code"] == CODE_BUNDLE_LOCAL_PATH


def test_results_are_refused_until_a_build_completes(tmp_path: Path) -> None:
    with service(tmp_path / "workspace", builder=command(NOISY_FAILURE)) as jobs:
        built = finished(jobs, UNIT_CELL)
        for operation in (jobs.build_manifest, jobs.build_report, jobs.build_download):
            with pytest.raises(BuildStateError):
                operation(built["build_id"])


# -- persistence and deletion -------------------------------------------------


def test_the_registry_persists_the_request_state_and_timestamps(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
    stored = json.loads((workspace / CONTROL_DIRECTORY / "jobs.json").read_text(encoding="utf-8"))

    assert stored["schema_version"] == 1
    record = stored["jobs"][built["build_id"]]
    assert record["state"] == COMPLETED
    assert record["request"] == built["request"]
    assert record["created_at"] and record["completed_at"]
    assert record["output"] == f"gui-builds/{built['build_id']}"
    assert not (workspace / CONTROL_DIRECTORY / "jobs.json.tmp").exists()

    # A new launch reads the same record without rebuilding anything.
    with service(workspace) as relaunched:
        assert relaunched.build_status(built["build_id"])["state"] == COMPLETED


def test_deleting_a_build_removes_its_files_bundle_and_record(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    with service(workspace, builder=artifacts(["structure.pdb"])) as jobs:
        built = finished(jobs, UNIT_CELL)
        bundle = jobs.build_download(built["build_id"]).path
        directory = workspace / "gui-builds" / built["build_id"]
        assert directory.is_dir() and bundle.is_file()

        assert jobs.delete_build(built["build_id"])["state"] == "deleted"

        assert not directory.exists()
        assert not bundle.exists()
        control = workspace / CONTROL_DIRECTORY
        assert list(control.glob(f"*/{built['build_id']}*")) == []
        with pytest.raises(UnknownBuildError):
            jobs.build_status(built["build_id"])


def test_deleting_a_running_build_is_refused(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    with service(tmp_path / "workspace", builder=command(SPAWN_AND_WAIT, str(marker))) as jobs:
        created = jobs.create_build(UNIT_CELL)
        assert until(marker.is_file)

        with pytest.raises(BuildStateError) as refused:
            jobs.delete_build(created["build_id"])

        assert "cancel it first" in str(refused.value.fix)
        jobs.cancel_build(created["build_id"])
        assert jobs.delete_build(created["build_id"])["state"] == "deleted"


# -- declared codes ------------------------------------------------------------


def test_job_refusal_codes_are_unique_declared_and_described() -> None:
    codes = [refusal.code for refusal in jobs_module.JOB_REFUSALS]

    assert len(codes) == len(set(codes))
    for refusal in jobs_module.JOB_REFUSALS:
        assert refusal.code.startswith("CF_GUI_")
        assert refusal.summary.endswith(".")
    declared = {
        value
        for name, value in vars(jobs_module).items()
        if name.startswith("CODE_") and isinstance(value, str)
    }
    assert declared == set(codes)
