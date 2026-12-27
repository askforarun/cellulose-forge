"""Local build-job lifecycle for approved GUI builds.

This module owns everything that happens *after* a request has been reviewed
and the user has approved it: reserving an isolated job directory, running one
bounded build at a time, verifying what the builder wrote, and packaging a
reproducible bundle. It is adapter-neutral on purpose. The web application
wires HTTP methods onto :class:`BuildJobs`; it does not own a second copy of
any lifecycle rule, and a future adapter can reuse the same object.

Three boundaries are deliberate and load-bearing:

* **Nothing is created until a build is approved.** Reviewing, refusing and
  asking about an unknown build touch no directory, so a user who never builds
  leaves no workspace behind.
* **The builder is executed, never a shell.** :func:`cellulose_forge.service.
  cli_arguments` produces the argument array and it is passed to the builder as
  a list, in a dedicated POSIX process group, with bounded output and a
  deadline. Cancelling or timing out terminates and waits for the whole group,
  because an external engine's children are not ours to leak.
* **Only an explicit allowlist leaves the job directory.** Every served or
  archived file must be a regular, non-symlink file whose resolved path is
  still inside its own job directory, and every bundle member is scanned for
  local provenance before it is packaged.

The local GUI accepts every non-polarizable force field exposed by the shared
capability model. Parameter sources, optional Python environments and executable
choices remain launch-time configuration: browser input can select a scientific
workflow, but can never select a program or local path.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cellulose_forge import __version__
from cellulose_forge.limitations import limitation_codes
from cellulose_forge.mcp_server.core import (
    Redactor,
    ServerConfig,
    ToolError,
    compact_json,
    find_report,
    load_report,
    process_identity,
    report_artifacts,
    report_atom_count,
)
from cellulose_forge.refusals import Refusal
from cellulose_forge.service import cli_arguments, cli_preview, review_build_request

# Where one launch keeps its private control data, and where approved builds
# write. Both are created on the first approved build and never before.
CONTROL_DIRECTORY = ".cellulose_forge_gui"
BUILD_ROOT = "gui-builds"

# Server-generated, opaque and pattern-checked, so a build ID can never be a
# path fragment, a traversal or a user-selected output location.
BUILD_ID_PREFIX = "gui_"
BUILD_ID_BYTES = 12
BUILD_ID_PATTERN = re.compile(r"^gui_[0-9a-f]{24}$")

# Versioned so a stored registry, fingerprint or manifest stays readable.
REGISTRY_VERSION = 1
FINGERPRINT_VERSION = 1
MANIFEST_VERSION = 1

# Job states. ``queued`` is real: one launch runs one build at a time, so an
# approved request may wait, and a user may cancel it before it ever starts.
QUEUED = "queued"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"
ACTIVE_STATES = frozenset({QUEUED, RUNNING})
FINISHED_STATES = frozenset({COMPLETED, FAILED, CANCELLED})

# Resource ceilings. Every one is a named constant with a boundary test.
CONCURRENT_BUILDS = 1
MAXIMUM_LOG_BYTES = 64 * 1024
# A CHARMM36 bundle contains the pinned local ``charmm36.ff`` tree (currently
# 63 files) as well as engine inputs. The ceiling is still deliberately finite
# and is applied after report-declared directories are expanded.
MAXIMUM_ARTIFACTS = 256
MAXIMUM_ARTIFACT_BYTES = 256 * 1024 * 1024
MAXIMUM_BUNDLE_BYTES = 512 * 1024 * 1024
MAXIMUM_DIAGNOSTIC_CHARACTERS = 300
TERMINATION_GRACE_SECONDS = 5.0
TERMINATION_POLL_SECONDS = 0.05
READER_JOIN_SECONDS = 10.0

GUI_FORCE_FIELDS = frozenset({"none", "charmm36", "glycam", "openff", "opls-aa", "opls-aa-sei"})
MANIFEST_NAME = "manifest.json"
REPORT_NAME = "build_report.json"

# Usernames shorter than this are not scanned for: a two-character token
# matches ordinary scientific text and would refuse honest bundles.
MINIMUM_SCANNED_TOKEN = 3

CODE_PLATFORM = "CF_GUI_PLATFORM_UNSUPPORTED"
CODE_COORDINATE_ONLY = "CF_GUI_COORDINATE_ONLY"
CODE_CONFIGURATION = "CF_GUI_BUILD_CONFIGURATION"
CODE_INCOMPLETE = "CF_GUI_REQUEST_INCOMPLETE"
CODE_UNKNOWN_BUILD = "CF_GUI_UNKNOWN_BUILD"
CODE_BUILD_STATE = "CF_GUI_BUILD_STATE"
CODE_INTERRUPTED = "CF_GUI_BUILD_INTERRUPTED"
CODE_TIMEOUT = "CF_GUI_BUILD_TIMEOUT"
CODE_CANCELLED = "CF_GUI_BUILD_CANCELLED"
CODE_BUILD_FAILED = "CF_GUI_BUILD_FAILED"
CODE_ARTIFACT_UNSAFE = "CF_GUI_ARTIFACT_UNSAFE"
CODE_ARTIFACT_LIMIT = "CF_GUI_ARTIFACT_LIMIT"
CODE_BUNDLE_LOCAL_PATH = "CF_GUI_BUNDLE_LOCAL_PATH"
CODE_BUNDLE_MISSING = "CF_GUI_BUNDLE_MISSING"
CODE_REGISTRY = "CF_GUI_REGISTRY_UNREADABLE"

# Declared here rather than in :mod:`cellulose_forge.refusals`, whose table
# documents coded *CLI* refusals; these are local build-service codes.
JOB_REFUSALS: tuple[Refusal, ...] = (
    Refusal(CODE_PLATFORM, "Local GUI builds are not supported on this operating system yet."),
    Refusal(
        CODE_COORDINATE_ONLY,
        "The local GUI builds coordinate-only and supported non-polarizable force-field requests.",
    ),
    Refusal(CODE_CONFIGURATION, "A required launch-time program or parameter source is missing."),
    Refusal(CODE_INCOMPLETE, "The approved request is still missing a required value."),
    Refusal(CODE_UNKNOWN_BUILD, "No local build has that identifier."),
    Refusal(CODE_BUILD_STATE, "The build is in a state that does not allow this action."),
    Refusal(CODE_INTERRUPTED, "The build was interrupted when CelluloseForge stopped."),
    Refusal(CODE_TIMEOUT, "The build exceeded the configured time limit and was terminated."),
    Refusal(CODE_CANCELLED, "The build was cancelled from the local interface."),
    Refusal(CODE_BUILD_FAILED, "The builder refused the request or exited unsuccessfully."),
    Refusal(CODE_ARTIFACT_UNSAFE, "A build artifact is not a regular file inside its build."),
    Refusal(CODE_ARTIFACT_LIMIT, "The build wrote more or larger files than the bundle allows."),
    Refusal(CODE_BUNDLE_LOCAL_PATH, "A file still carries a local path, so no bundle was made."),
    Refusal(CODE_BUNDLE_MISSING, "This build has no downloadable bundle."),
    Refusal(CODE_REGISTRY, "The local build registry cannot be read."),
)

JOB_CODES = frozenset(refusal.code for refusal in JOB_REFUSALS)


class UnknownBuildError(ToolError):
    """No build has this identifier (HTTP 404)."""

    def __init__(self, build_id: str) -> None:
        super().__init__(
            "refused",
            f"no local build {build_id!r}",
            "start a build, or reload the page",
            CODE_UNKNOWN_BUILD,
        )


class BuildStateError(ToolError):
    """The action does not apply to the build's current state (HTTP 409)."""

    def __init__(self, message: str, fix: str) -> None:
        super().__init__("refused", message, fix, CODE_BUILD_STATE)


def _now() -> str:
    """A UTC timestamp with second resolution, stable across platforms."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def request_fingerprint(request: Mapping[str, Any]) -> str:
    """The deterministic identity of one normalized request.

    Two approvals of the same scientific request share a fingerprint, which is
    how a duplicate submission finds the running or completed job instead of
    building it twice. The build ID stays opaque and server-generated: a client
    must never be able to derive or guess one from the request.
    """
    material = compact_json(
        {"version": FINGERPRINT_VERSION, "request": dict(sorted(request.items()))}
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _checksum(path: Path) -> tuple[int, str]:
    """Byte size and SHA-256 of one regular file."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


@dataclass(frozen=True)
class BuildFile:
    """One verified artifact: its name inside the build, size and checksum."""

    name: str
    bytes: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready form for a manifest or status payload."""
        return {"name": self.name, "bytes": self.bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class BuildJob:
    """One persisted job: its request, state, timestamps and verified files.

    Paths are stored relative to the workspace or the control directory so a
    record never carries a local absolute path, and never leaves this module.
    """

    build_id: str
    fingerprint: str
    request: dict[str, Any]
    state: str
    created_at: str
    owner: str = ""
    host: str = ""
    pid: int = 0
    process_identity: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    code: str | None = None
    message: str | None = None
    output: str = ""
    log: str | None = None
    report: str | None = None
    manifest: str | None = None
    bundle: str | None = None
    bundle_code: str | None = None
    bundle_message: str | None = None
    exit_status: int | None = None
    atoms: int | None = None
    files: tuple[BuildFile, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """The stored form, with deterministic key order."""
        stored = {
            key: getattr(self, key) for key in sorted(self.__dataclass_fields__) if key != "files"
        }
        stored["files"] = [item.as_dict() for item in self.files]
        return stored

    @classmethod
    def from_dict(cls, stored: Mapping[str, Any]) -> BuildJob:
        """Read one stored record, ignoring anything a later version adds."""
        known = {key: value for key, value in stored.items() if key in cls.__dataclass_fields__}
        files = known.pop("files", [])
        request = known.pop("request", {})
        job = cls(
            build_id=str(known.pop("build_id", "")),
            fingerprint=str(known.pop("fingerprint", "")),
            request=dict(request) if isinstance(request, Mapping) else {},
            state=str(known.pop("state", FAILED)),
            created_at=str(known.pop("created_at", "")),
            **known,
        )
        return replace(
            job,
            files=tuple(
                BuildFile(str(item["name"]), int(item["bytes"]), str(item["sha256"]))
                for item in files
                if isinstance(item, Mapping) and {"name", "bytes", "sha256"} <= set(item)
            ),
        )

    def status_payload(self) -> dict[str, Any]:
        """The client-facing view: no path, no command, no local configuration."""
        payload: dict[str, Any] = {
            "status": "ok",
            "build_id": self.build_id,
            "state": self.state,
            "fingerprint": self.fingerprint,
            "request": self.request,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "atoms": self.atoms,
            "files": [item.as_dict() for item in self.files],
            "download_available": self.state == COMPLETED and self.bundle is not None,
        }
        if self.code is not None:
            payload["code"] = self.code
            payload["message"] = self.message
        if self.bundle_code is not None:
            payload["bundle"] = {
                "available": False,
                "code": self.bundle_code,
                "message": self.bundle_message,
            }
        return payload


@dataclass(frozen=True)
class BuildDownload:
    """A verified bundle ready to be served as an attachment."""

    path: Path
    filename: str
    media_type: str = "application/zip"
    bytes: int = 0


@dataclass
class _Outcome:
    """What one build subprocess produced, with bounded output."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False
    truncated: bool = False


class _Bounded:
    """A byte sink that keeps at most ``limit`` bytes and counts the rest."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._data = bytearray()
        self._guard = threading.Lock()
        self.dropped = 0

    def add(self, chunk: bytes) -> None:
        """Append what still fits; count what does not."""
        with self._guard:
            room = self._limit - len(self._data)
            if room > 0:
                self._data.extend(chunk[:room])
            self.dropped += max(0, len(chunk) - max(room, 0))

    def text(self) -> str:
        """The kept bytes as text; undecodable bytes are replaced, never raised."""
        with self._guard:
            return bytes(self._data).decode("utf-8", errors="replace")


def _drain(stream: Any, sink: _Bounded) -> None:
    """Read one pipe to the end so the child never blocks on a full buffer."""
    try:
        while chunk := stream.read(65536):
            sink.add(chunk)
    except (OSError, ValueError):  # pragma: no cover - pipe closed under us
        pass
    finally:
        with suppress(OSError, ValueError):
            stream.close()


def owner_is_alive(job: BuildJob) -> bool:
    """Whether the launch that recorded an active job may still be running it.

    A job is only reclaimed when its owner can be *proved* gone: a different
    host, an unreadable process table or an unprivileged probe all count as
    alive, because two writers in one job directory is the worse failure.
    """
    if job.host != socket.gethostname():
        return True
    if job.pid <= 0:
        return False
    if job.pid == os.getpid() or sys.platform == "win32":
        return True
    return _process_is_alive(job.pid, job.process_identity)


def _process_is_alive(pid: int, recorded: str | None) -> bool:
    """Whether one recorded process is still the process that was recorded."""
    try:
        os.kill(pid, 0)  # signal 0 probes existence only
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    current = process_identity(pid)
    if recorded is not None and current is not None:
        return recorded == current
    return True


def default_command(request: Mapping[str, Any], output: Path, config: ServerConfig) -> list[str]:
    """The argument array that builds ``request`` into ``output``.

    The flags come from the one shared request-to-flag mapping, and the array
    is handed to the builder as a list: no shell, no interpolated command
    string and no request value that can become another flag.
    """
    return [
        sys.executable,
        "-m",
        "cellulose_forge.cli",
        "build",
        *cli_arguments(request, output, config),
    ]


# What the OpenFF Sage writer imports in the GUI's own interpreter. It builds
# the OpenMM system in-process for every engine, GROMACS-only output included,
# and never uses the separately configured OpenMM interpreter.
OPENFF_RUNTIME_MODULES = ("openff.toolkit", "openff.interchange", "openmm")


def _python_imports(executable: str, *modules: str) -> bool:
    """Whether one configured interpreter can import optional runtimes.

    This probe runs before a job directory is reserved.  It uses an argument
    array, inherits no browser-controlled path, captures all output and has a
    short deadline so a broken environment cannot stall the local service.
    The module names are constants of this module, never request values.
    """
    try:
        result = subprocess.run(
            [executable, "-c", f"import {', '.join(modules)}"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


JobCommand = Callable[[Mapping[str, Any], Path], Sequence[str]]


class BuildJobs:
    """The build-job lifecycle of one local launch.

    One instance owns one workspace. Construction recovers jobs that a previous
    launch left active, but creates nothing: a launch that is only browsed
    leaves the filesystem untouched.
    """

    def __init__(self, config: ServerConfig, *, command: JobCommand | None = None) -> None:
        self.config = config
        self._root = Path(config.workspace).expanduser()
        self._uses_default_command = command is None
        self._command = command or (
            lambda request, output: default_command(request, output, self.config)
        )
        self._owner = secrets.token_hex(8)
        self._guard = threading.Lock()
        self._registry_guard = threading.Lock()
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._cancelled: set[str] = set()
        self._futures: dict[str, Future[None]] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._redactor: Redactor | None = None
        self.recover_interrupted()

    # -- locations ----------------------------------------------------------

    @property
    def control(self) -> Path:
        """The private control area; reading it never creates it."""
        return self._root / CONTROL_DIRECTORY

    @property
    def registry_path(self) -> Path:
        """The job registry file."""
        return self.control / "jobs.json"

    def _build_root(self) -> Path:
        return self._root / BUILD_ROOT

    def job_directory(self, job: BuildJob) -> Path:
        """The absolute job directory of one record."""
        return self._root / job.output

    def _redact(self, value: str) -> str:
        if self._redactor is None:
            self._redactor = Redactor(self._root)
        return self._redactor.text(value)

    def _ensure_control(self) -> None:
        """Create the workspace and control area for the first approved build."""
        self._root.mkdir(parents=True, exist_ok=True)
        if not self._root.is_dir():
            raise ToolError("error", "the configured workspace is not a directory")
        for directory in (self.control, self.control / "logs", self.control / "staging"):
            directory.mkdir(parents=True, exist_ok=True)
        self._redactor = Redactor(self._root)

    # -- registry -----------------------------------------------------------

    def _read_jobs(self) -> dict[str, BuildJob]:
        """Every stored job, or nothing when no build has ever been approved."""
        if not self.registry_path.is_file() or self.registry_path.is_symlink():
            return {}
        try:
            stored = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ToolError(
                "error",
                "the local build registry cannot be read",
                "stop the GUI and remove the control directory in your workspace",
                CODE_REGISTRY,
            ) from error
        records = stored.get("jobs", {}) if isinstance(stored, Mapping) else {}
        return {
            str(build_id): BuildJob.from_dict(record)
            for build_id, record in sorted(records.items())
            if isinstance(record, Mapping)
        }

    def _write_jobs(self, jobs: Mapping[str, BuildJob]) -> None:
        """Replace the registry atomically (the caller holds the lock)."""
        payload = {
            "schema_version": REGISTRY_VERSION,
            "jobs": {build_id: job.to_dict() for build_id, job in sorted(jobs.items())},
        }
        temporary = self.registry_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.registry_path)

    @contextmanager
    def _transaction(self) -> Iterator[dict[str, BuildJob]]:
        """Read, modify and write the registry under one exclusive lock.

        The lock is a native OS lock held only for a registry transaction,
        never for a whole build, so a running build never blocks a status poll.
        """
        from filelock import FileLock  # noqa: PLC0415 - optional only at runtime

        self._ensure_control()
        lock = FileLock(self.control / "jobs.lock", thread_local=False, preserve_lock_file=True)
        with self._registry_guard, lock.acquire(timeout=self.config.lock_timeout_seconds):
            jobs = self._read_jobs()
            yield jobs
            self._write_jobs(jobs)

    def _store(self, job: BuildJob) -> BuildJob:
        """Persist one record, keeping whatever else the registry holds."""
        with self._transaction() as jobs:
            jobs[job.build_id] = job
        return job

    @staticmethod
    def _validated_build_id(build_id: str) -> str:
        """One identifier that is safe to look up, or a 404."""
        if not isinstance(build_id, str) or not BUILD_ID_PATTERN.fullmatch(build_id):
            raise UnknownBuildError(str(build_id))
        return build_id

    def _lookup(self, build_id: str) -> BuildJob:
        """One job by identifier, refusing anything that is not a build ID.

        This is a snapshot read, taken without the registry lock: it is right
        for reporting a state, and wrong for deciding one. An action that
        changes a job's state must re-read it inside :meth:`_transaction`.
        """
        job = self._read_jobs().get(self._validated_build_id(build_id))
        if job is None:
            raise UnknownBuildError(build_id)
        return job

    # -- startup recovery ---------------------------------------------------

    def recover_interrupted(self) -> list[str]:
        """Fail jobs an earlier launch left queued or running.

        A record that claims to be running after its launch died is a lie the
        interface would otherwise poll forever, so it is closed with a stable
        code. Nothing is created: with no registry there is nothing to recover.
        """
        if not self.registry_path.is_file():
            return []
        recovered: list[str] = []
        with self._transaction() as jobs:
            for build_id, job in sorted(jobs.items()):
                if job.state not in ACTIVE_STATES or owner_is_alive(job):
                    continue
                jobs[build_id] = replace(
                    job,
                    state=FAILED,
                    code=CODE_INTERRUPTED,
                    message="the build was interrupted when CelluloseForge stopped",
                    completed_at=_now(),
                )
                recovered.append(build_id)
        return recovered

    # -- creation -----------------------------------------------------------

    def _refuse_unsupported_platform(self) -> None:
        if sys.platform == "win32":
            raise ToolError(
                "refused",
                "local GUI builds are not supported on Windows yet",
                "use the command line, or run the GUI on macOS or Linux",
                CODE_PLATFORM,
            )

    @staticmethod
    def _refuse_force_field_request(request: Mapping[str, Any]) -> None:
        """Accept only the force fields whose GUI bundles are verified."""
        force_field = str(request.get("force_field", "none"))
        engines = [str(engine) for engine in request.get("engines", [])]
        if force_field in GUI_FORCE_FIELDS:
            return
        raise ToolError(
            "refused",
            "the local GUI builds coordinate-only and supported non-polarizable requests; "
            f"this request asks for force field {force_field} and engines "
            f"{', '.join(engines) or 'none'}",
            "choose a supported non-polarizable force field, or run this request from the "
            "command line",
            CODE_COORDINATE_ONLY,
        )

    def _refuse_missing_configuration(self, request: Mapping[str, Any]) -> None:
        """Fail before reservation when a real build cannot start locally."""
        if not self._uses_default_command:
            return
        force_field = str(request.get("force_field", "none"))
        engines = {str(engine) for engine in request.get("engines", [])}
        if force_field == "glycam" and shutil.which(self.config.tleap_executable) is None:
            raise ToolError(
                "refused",
                f"GLYCAM needs the configured tleap executable {self.config.tleap_executable!r}",
                "install AmberTools or restart the GUI with --tleap-executable",
                CODE_CONFIGURATION,
            )
        if force_field == "openff" and not _python_imports(sys.executable, *OPENFF_RUNTIME_MODULES):
            raise ToolError(
                "refused",
                "OpenFF Sage needs the Python environment running the GUI to import "
                f"{', '.join(OPENFF_RUNTIME_MODULES)}",
                "start the GUI from the environment created with environment-openff.yml",
                CODE_CONFIGURATION,
            )
        # The OPLS OpenMM writer and LAMMPS converter run OpenMM in the
        # configured interpreter, falling back to the GUI's own. GROMACS-only
        # output does not need that optional runtime.
        if force_field in {"opls-aa", "opls-aa-sei"} and {"openmm", "lammps"} & engines:
            executable = self.config.openmm_python or sys.executable
            if not _python_imports(executable, "openmm"):
                raise ToolError(
                    "refused",
                    f"{force_field} OpenMM output needs an interpreter that can import openmm",
                    "restart the GUI with --openmm-python pointing to that interpreter",
                    CODE_CONFIGURATION,
                )
        if "namd" in engines and self.config.charmm_parameter_file is None:
            raise ToolError(
                "refused",
                "NAMD output needs a launch-time CHARMM parameter file",
                "restart the GUI with --charmm-parameter-file",
                CODE_CONFIGURATION,
            )

    def create_build(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Approve one request: reserve a job directory and queue the build.

        An identical request that is still queued or running returns that job,
        and an identical request that already completed returns its verified
        build. Neither is rebuilt and neither is overwritten; a user who wants
        a fresh build deletes the old one first.
        """
        self._refuse_unsupported_platform()
        review = review_build_request(request)
        normalized: dict[str, Any] = dict(review["request"])
        self._refuse_force_field_request(normalized)
        self._refuse_missing_configuration(normalized)
        if review["status"] != "ok":
            questions = "; ".join(item["question"] for item in review["requirements"])
            raise ToolError(
                "refused",
                f"the request is not complete enough to build: {questions}",
                "check the request again and supply the missing values",
                CODE_INCOMPLETE,
            )
        fingerprint = request_fingerprint(normalized)
        existing = self._reusable(self._read_jobs(), fingerprint)
        if existing is not None:
            return self._reused(existing)
        created, reserved = self._reserve(normalized, fingerprint)
        if not reserved:
            # Another approval of the same request won the reservation.
            return self._reused(created)
        self._start(created.build_id)
        return created.status_payload()

    @staticmethod
    def _reusable(jobs: Mapping[str, BuildJob], fingerprint: str) -> BuildJob | None:
        """The job an identical request should return to, if there is one."""
        matches = [job for job in jobs.values() if job.fingerprint == fingerprint]
        active = [job for job in matches if job.state in ACTIVE_STATES]
        completed = [job for job in matches if job.state == COMPLETED]
        chosen = sorted(active or completed, key=lambda job: (job.created_at, job.build_id))
        return chosen[-1] if chosen else None

    @staticmethod
    def _reused(job: BuildJob) -> dict[str, Any]:
        return {**job.status_payload(), "reused": True}

    def _reserve(self, request: Mapping[str, Any], fingerprint: str) -> tuple[BuildJob, bool]:
        """Claim a unique job directory under one registry transaction.

        The second value says whether this call reserved the job. Only the
        caller that reserved it starts a worker, so two approvals racing on one
        fingerprint can never submit the same build twice.
        """
        with self._transaction() as jobs:
            existing = self._reusable(jobs, fingerprint)
            if existing is not None:
                return existing, False
            root = self._build_root()
            if root.is_symlink():
                raise ToolError(
                    "error",
                    "the build directory in your workspace is a symbolic link",
                    code=CODE_ARTIFACT_UNSAFE,
                )
            root.mkdir(parents=True, exist_ok=True)
            build_id = self._free_build_id(jobs)
            directory = root / build_id
            # Exclusive creation proves this launch owns the directory.
            directory.mkdir()
            job = BuildJob(
                build_id=build_id,
                fingerprint=fingerprint,
                request=dict(request),
                state=QUEUED,
                created_at=_now(),
                owner=self._owner,
                host=socket.gethostname(),
                pid=os.getpid(),
                process_identity=process_identity(os.getpid()),
                output=f"{BUILD_ROOT}/{build_id}",
            )
            jobs[build_id] = job
            return job, True

    def _free_build_id(self, jobs: Mapping[str, BuildJob]) -> str:
        for _attempt in range(8):
            build_id = BUILD_ID_PREFIX + secrets.token_hex(BUILD_ID_BYTES)
            if build_id not in jobs and not (self._build_root() / build_id).exists():
                return build_id
        raise ToolError("error", "could not reserve a unique build directory")

    # -- execution ----------------------------------------------------------

    def _start(self, build_id: str) -> None:
        with self._guard:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=CONCURRENT_BUILDS, thread_name_prefix="cellulose-forge-build"
                )
            self._futures[build_id] = self._pool.submit(self._run, build_id)

    def wait_for_build(self, build_id: str, timeout: float | None = None) -> dict[str, Any]:
        """Block until one queued or running build settles, then report it.

        Polling the status endpoint is how a browser follows a build; this is
        for a caller that is driving the service directly.
        """
        with self._guard:
            future = self._futures.get(build_id)
        if future is not None:
            future.result(timeout=timeout)
        return self._lookup(build_id).status_payload()

    def _run(self, build_id: str) -> None:
        """One build, from queued to a finished state. Never raises."""
        try:
            job = self._lookup(build_id)
            with self._guard:
                cancelled = build_id in self._cancelled
            if cancelled:
                self._finish_cancelled(job)
                return
            if job.state != QUEUED:  # pragma: no cover - only one worker starts a job
                return
            job = self._store(replace(job, state=RUNNING, started_at=_now()))
            outcome = self._execute(job)
            self._finish(job, outcome)
        except Exception as error:  # a worker thread must never die silently
            with suppress(ToolError, OSError):
                job = self._lookup(build_id)
                self._store(
                    replace(
                        job,
                        state=FAILED,
                        code=CODE_BUILD_FAILED,
                        message=self._redact(f"{type(error).__name__}: {error}".strip(": ")),
                        completed_at=_now(),
                    )
                )
        finally:
            with self._guard:
                self._processes.pop(build_id, None)

    def _execute(self, job: BuildJob) -> _Outcome:
        """Run the builder in its own process group with bounded output."""
        arguments = list(self._command(job.request, self.job_directory(job)))
        options: dict[str, Any] = {
            "cwd": str(self._root),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if sys.platform != "win32":
            # A dedicated session and process group: an external engine's own
            # children can then be terminated with their parent.
            options["start_new_session"] = True
        out, err = _Bounded(MAXIMUM_LOG_BYTES), _Bounded(MAXIMUM_LOG_BYTES)
        with self._guard:
            if job.build_id in self._cancelled:
                return _Outcome(-1, "", "", cancelled=True)
            # An argument array, never a shell and never an interpolated string.
            process = subprocess.Popen(arguments, **options)
            self._processes[job.build_id] = process
        readers = [
            threading.Thread(target=_drain, args=(stream, sink), daemon=True)
            for stream, sink in ((process.stdout, out), (process.stderr, err))
        ]
        for reader in readers:
            reader.start()
        timed_out = False
        try:
            process.wait(timeout=self.config.build_timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._terminate(process)
        for reader in readers:
            reader.join(READER_JOIN_SECONDS)
        with self._guard:
            cancelled = job.build_id in self._cancelled
        return _Outcome(
            returncode=process.returncode if process.returncode is not None else -1,
            stdout=out.text(),
            stderr=err.text(),
            timed_out=timed_out,
            cancelled=cancelled and not timed_out,
            truncated=bool(out.dropped or err.dropped),
        )

    def _terminate(self, process: subprocess.Popen[bytes]) -> None:
        """Terminate the build's whole process group and wait for it.

        Signalling only the direct child leaves an external engine's children
        running; the group is signalled, the leader is reaped, and the group is
        then polled until no member remains.
        """
        if sys.platform == "win32":  # pragma: no cover - GUI builds are refused there
            process.kill()
            process.wait()
            return
        try:
            group = os.getpgid(process.pid)
        except (ProcessLookupError, PermissionError):
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=TERMINATION_GRACE_SECONDS)
            return
        self._signal_group(group, signal.SIGTERM)
        try:
            process.wait(timeout=TERMINATION_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            self._signal_group(group, signal.SIGKILL)
            process.wait()
        # The leader is reaped, so a surviving group member is a descendant.
        if not _group_has_exited(group, TERMINATION_GRACE_SECONDS):
            self._signal_group(group, signal.SIGKILL)
            _group_has_exited(group, TERMINATION_GRACE_SECONDS)

    @staticmethod
    def _signal_group(group: int, number: int) -> None:
        if group <= 1:  # pragma: no cover - never our own or the init group
            return
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(group, number)

    # -- completion ---------------------------------------------------------

    def _write_log(self, job: BuildJob, outcome: _Outcome) -> str:
        """Record one bounded, redacted log beside the control data."""
        relative = f"logs/{job.build_id}.log"
        body = "\n".join(
            (
                f"exit status: {outcome.returncode}"
                + (" (timed out)" if outcome.timed_out else "")
                + (" (cancelled)" if outcome.cancelled else "")
                + (" (output truncated)" if outcome.truncated else ""),
                "--- stdout ---",
                self._redact(outcome.stdout),
                "--- stderr ---",
                self._redact(outcome.stderr),
            )
        )
        (self.control / relative).write_text(body, encoding="utf-8")
        return relative

    def _finish_cancelled(self, job: BuildJob) -> None:
        self._store(
            replace(
                job,
                state=CANCELLED,
                code=CODE_CANCELLED,
                message="the build was cancelled before it started",
                completed_at=_now(),
            )
        )

    def _finish(self, job: BuildJob, outcome: _Outcome) -> None:
        """Record the finished state, then verify, manifest and package."""
        log = self._write_log(job, outcome)
        job = replace(job, log=log, exit_status=outcome.returncode, completed_at=_now())
        failure = self._failure(outcome)
        if failure is not None:
            state = CANCELLED if outcome.cancelled else FAILED
            self._store(replace(job, state=state, code=failure[0], message=failure[1]))
            return
        try:
            self._store(self._verify_and_package(job))
        except ToolError as error:
            self._store(
                replace(
                    job,
                    state=FAILED,
                    code=error.code or CODE_BUILD_FAILED,
                    message=self._redact(error.message),
                )
            )

    def _failure(self, outcome: _Outcome) -> tuple[str, str] | None:
        """The stable code and message for an unsuccessful run, if it failed."""
        if outcome.cancelled:
            return CODE_CANCELLED, "the build was cancelled from the local interface"
        if outcome.timed_out:
            return (
                CODE_TIMEOUT,
                f"the build exceeded the {self.config.build_timeout_seconds:g} s time limit "
                "and its process group was terminated",
            )
        if outcome.returncode != 0:
            diagnostic = self._redact((outcome.stderr or outcome.stdout).strip())
            if len(diagnostic) > MAXIMUM_DIAGNOSTIC_CHARACTERS:
                diagnostic = "..." + diagnostic[-MAXIMUM_DIAGNOSTIC_CHARACTERS:]
            return (
                CODE_BUILD_FAILED,
                f"the builder exited with status {outcome.returncode}: {diagnostic}".rstrip(": "),
            )
        return None

    def _verify_and_package(self, job: BuildJob) -> BuildJob:
        """Verify artifacts, write the manifest and build the bundle."""
        directory = self.job_directory(job)
        report_path = find_report(directory)
        if report_path is None:
            raise ToolError("failed", "the build wrote no build report", code=CODE_BUILD_FAILED)
        report = load_report(directory)
        files = self._verify_artifacts(directory, report_path, report)
        sanitized = self._write_sanitized_report(job, report)
        job = replace(
            job,
            state=COMPLETED,
            code=None,
            message=None,
            report=sanitized,
            atoms=report_atom_count(report),
            files=files,
        )
        manifest = self._write_manifest(job)
        job = replace(job, manifest=manifest)
        try:
            return replace(job, bundle=self._write_bundle(job))
        except ToolError as error:
            # A bundle refusal keeps the protected local build for inspection;
            # only the download is withheld, with the offending file named.
            return replace(
                job,
                bundle=None,
                bundle_code=error.code or CODE_BUNDLE_LOCAL_PATH,
                bundle_message=self._redact(error.message),
            )

    def _verify_artifacts(
        self, directory: Path, report_path: Path, report: Mapping[str, Any]
    ) -> tuple[BuildFile, ...]:
        """Check every artifact the report names, and the report itself."""
        resolved_directory = directory.resolve()
        names: set[str] = {report_path.name}
        for declared in report_artifacts(report).values():
            path = self._verified_declared_path(resolved_directory, declared)
            if path.is_dir():
                for child in sorted(path.rglob("*")):
                    relative = child.relative_to(resolved_directory).as_posix()
                    if child.is_symlink():
                        raise self._unsafe_artifact(relative)
                    if child.is_file():
                        names.add(relative)
            else:
                names.add(declared)
        if len(names) > MAXIMUM_ARTIFACTS:
            raise ToolError(
                "failed",
                f"the build wrote {len(names)} artifacts; at most {MAXIMUM_ARTIFACTS} are packaged",
                code=CODE_ARTIFACT_LIMIT,
            )
        total = 0
        files: list[BuildFile] = []
        for name in sorted(names):
            path = self._verified_path(resolved_directory, name)
            size, digest = _checksum(path)
            if size > MAXIMUM_ARTIFACT_BYTES:
                raise ToolError(
                    "failed",
                    f"artifact {name} is larger than the {MAXIMUM_ARTIFACT_BYTES} byte limit",
                    code=CODE_ARTIFACT_LIMIT,
                )
            total += size
            if total > MAXIMUM_BUNDLE_BYTES:
                raise ToolError(
                    "failed",
                    f"the build is larger than the {MAXIMUM_BUNDLE_BYTES} byte bundle limit",
                    code=CODE_ARTIFACT_LIMIT,
                )
            files.append(BuildFile(name, size, digest))
        return tuple(files)

    @staticmethod
    def _unsafe_artifact(name: str) -> ToolError:
        return ToolError(
            "failed",
            f"artifact {name} is not a regular file inside its own build",
            "inspect the build directory in your workspace",
            CODE_ARTIFACT_UNSAFE,
        )

    @classmethod
    def _verified_declared_path(cls, resolved_directory: Path, name: str) -> Path:
        """A report-declared file or directory contained by the build."""
        unsafe = cls._unsafe_artifact(name)
        candidate = Path(name)
        if not name or candidate.is_absolute() or ".." in candidate.parts or name in {".", ".."}:
            raise unsafe
        path = resolved_directory / candidate
        current = resolved_directory
        for part in candidate.parts:
            current = current / part
            if current.is_symlink():
                raise unsafe
        if not path.exists() or not path.resolve().is_relative_to(resolved_directory):
            raise unsafe
        if not (path.is_file() or path.is_dir()):
            raise unsafe
        return path

    @classmethod
    def _verified_path(cls, resolved_directory: Path, name: str) -> Path:
        """One artifact path that is safe to read, serve and archive."""
        path = cls._verified_declared_path(resolved_directory, name)
        if not path.is_file():
            raise cls._unsafe_artifact(name)
        return path

    def _write_sanitized_report(self, job: BuildJob, report: Mapping[str, Any]) -> str:
        """Rewrite the report into bundle staging with local paths redacted.

        The raw report stays in the protected job directory. Only this copy is
        served or packaged, so a recorded launch-time path never reaches the
        browser or a downloaded bundle.
        """
        if self._redactor is None:  # pragma: no cover - set by _ensure_control
            self._redactor = Redactor(self._root)
        staged = self.control / "staging" / job.build_id
        staged.mkdir(parents=True, exist_ok=True)
        sanitized = self._redactor.value(dict(report))
        (staged / REPORT_NAME).write_text(
            json.dumps(sanitized, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        return f"staging/{job.build_id}/{REPORT_NAME}"

    def _write_manifest(self, job: BuildJob) -> str:
        """Write the versioned reproducibility manifest for one build.

        ``files`` describes what the builder itself wrote, so its checksums can
        be compared against the protected job directory. ``bundle_members``
        names what the archive contains: the same coordinate files, plus this
        manifest and the *rewritten* report, whose bytes differ from the raw
        report by design because local paths were redacted out of it.
        """
        request = job.request
        raw_report = find_report(self.job_directory(job))
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "build_id": job.build_id,
            "fingerprint": job.fingerprint,
            "status": job.state,
            "cellulose_forge_version": __version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(terse=True),
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "request": request,
            "cli": cli_preview(request).as_dict(),
            "report": REPORT_NAME,
            "report_source": None if raw_report is None else raw_report.name,
            "files": [item.as_dict() for item in job.files],
            "bundle_members": list(self._bundle_member_names(job)),
            "limitations": limitation_codes(
                force_field=str(request.get("force_field", "none")),
                polymer=str(request.get("polymer", "cellulose")),
                shape=str(request.get("shape", "")),
                engines=[str(engine) for engine in request.get("engines", [])],
            ),
            "request_preflight": "ok",
            "artifact_check": "ok",
        }
        relative = f"manifests/{job.build_id}.json"
        path = self.control / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return relative

    # -- bundle -------------------------------------------------------------

    def _bundle_member_names(self, job: BuildJob) -> tuple[str, ...]:
        """The explicit report-derived allowlist for one build.

        Membership is a decision, not a directory listing: the manifest, the
        sanitized report and the verified files the report named. The control
        data, registry, logs, staging names and anything the build left behind
        unnamed are therefore excluded by construction rather than by filtering.
        """
        raw_report = find_report(self.job_directory(job))
        raw_report_name = None if raw_report is None else raw_report.name
        artifacts = {item.name for item in job.files if item.name != raw_report_name}
        return tuple(sorted({MANIFEST_NAME, REPORT_NAME, *artifacts}))

    def _bundle_members(self, job: BuildJob) -> dict[str, Path]:
        """Each allowlisted member name with the file it is packaged from."""
        directory = self.job_directory(job).resolve()
        generated = {MANIFEST_NAME: job.manifest, REPORT_NAME: job.report}
        return {
            name: (
                self.control / str(generated[name])
                if name in generated
                else self._verified_path(directory, name)
            )
            for name in self._bundle_member_names(job)
        }

    def _prohibited_tokens(self) -> tuple[str, ...]:
        """Local provenance that must not appear in any bundle member."""
        tokens = {
            str(self._root),
            os.path.realpath(self._root),
            str(Path.home()),
            socket.gethostname(),
            CONTROL_DIRECTORY,
        }
        tokens.add(os.environ.get("USER") or os.environ.get("USERNAME") or "")
        return tuple(sorted(token for token in tokens if len(token) >= MINIMUM_SCANNED_TOKEN))

    def _refuse_local_provenance(self, name: str, content: bytes) -> None:
        """Refuse a member that still carries a local path or identity.

        An engine-native file is never rewritten to make a bundle portable, so
        a file that leaks its origin stops the bundle and is named instead.

        What counts as provenance is local *text*: this workspace, the home
        directory, the host name, the control directory and the account name,
        plus anything shaped like an absolute path. The launch's process ID is
        deliberately not scanned for. A bare integer carries no provenance on
        its own, and a report whose atom, chain or residue count happened to
        equal it would have had its honest bundle refused. One piece of
        path-shaped text is not local either: the standard interpreter line of
        a generated runner, which is the same on every machine. Only that exact
        first line is set aside; the identity scan still reads it, and the
        path scan reads everything after it. Paths recorded in a
        report are removed by :class:`~cellulose_forge.mcp_server.core.
        Redactor` before it is staged, so this scan is the check on what that
        rewrite and the allowlist left, not the only defence.

        The refusal names the member and the kind of leak, never the offending
        text itself: a message about a local path must not quote one.
        """
        text = content.decode("utf-8", errors="replace")
        if any(token in text for token in self._prohibited_tokens()):
            offending = "a local path or identity"
        elif _ABSOLUTE_PATH.search(_without_portable_interpreter_line(content)):
            offending = "an absolute local path"
        else:
            return
        raise ToolError(
            "failed",
            f"{name} still contains {offending}, so no bundle was created",
            "inspect the build in your workspace; the files themselves are unchanged",
            CODE_BUNDLE_LOCAL_PATH,
        )

    def _write_bundle(self, job: BuildJob) -> str:
        """Write the deterministic ZIP for one verified build."""
        members = self._bundle_members(job)
        contents: dict[str, bytes] = {}
        total = 0
        for name, path in sorted(members.items()):
            data = path.read_bytes()
            total += len(data)
            if total > MAXIMUM_BUNDLE_BYTES:
                raise ToolError(
                    "failed",
                    f"the bundle is larger than the {MAXIMUM_BUNDLE_BYTES} byte limit",
                    code=CODE_ARTIFACT_LIMIT,
                )
            self._refuse_local_provenance(name, data)
            contents[name] = data
        relative = f"bundles/{job.build_id}.zip"
        path = self.control / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".zip.tmp")
        # Fixed member order, timestamps and modes make the ZIP container
        # deterministic for this verified build. Manifest content intentionally
        # records build-specific identifiers and timestamps.
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in sorted(contents.items()):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                info.create_system = 3
                archive.writestr(info, data)
        temporary.replace(path)
        return relative

    # -- client operations --------------------------------------------------

    def build_status(self, build_id: str) -> dict[str, Any]:
        """The current state of one build."""
        return self._lookup(build_id).status_payload()

    def build_log(self, build_id: str) -> dict[str, Any]:
        """A bounded, redacted view of what the builder printed."""
        job = self._lookup(build_id)
        text = ""
        if job.log is not None:
            path = self.control / job.log
            if path.is_file() and not path.is_symlink():
                text = path.read_text(encoding="utf-8", errors="replace")[-MAXIMUM_LOG_BYTES:]
        return {
            "status": "ok",
            "build_id": job.build_id,
            "state": job.state,
            "code": job.code,
            "exit_status": job.exit_status,
            "bytes_limit": MAXIMUM_LOG_BYTES,
            "log": text,
        }

    def build_report(self, build_id: str) -> dict[str, Any]:
        """The sanitized build report of one completed build."""
        job = self._require_completed(build_id)
        path = self.control / str(job.report)
        if not path.is_file() or path.is_symlink():
            raise ToolError(
                "error", "the sanitized build report is missing", code=CODE_BUNDLE_MISSING
            )
        return {
            "status": "ok",
            "build_id": job.build_id,
            "report": json.loads(path.read_text(encoding="utf-8")),
        }

    def build_manifest(self, build_id: str) -> dict[str, Any]:
        """The reproducibility manifest of one completed build."""
        job = self._require_completed(build_id)
        path = self.control / str(job.manifest)
        if not path.is_file() or path.is_symlink():
            raise ToolError("error", "the build manifest is missing", code=CODE_BUNDLE_MISSING)
        manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return manifest

    def _require_completed(self, build_id: str) -> BuildJob:
        job = self._lookup(build_id)
        if job.state != COMPLETED:
            raise BuildStateError(
                f"build {build_id} is {job.state}, so it has no result yet",
                "wait for the build to finish, or start it again",
            )
        return job

    def build_download(self, build_id: str) -> BuildDownload:
        """The verified bundle of one completed build.

        The artifacts are re-verified against their recorded checksums first:
        a file replaced or symlinked after the build is neither served nor
        silently re-archived.
        """
        job = self._require_completed(build_id)
        if job.bundle is None:
            raise ToolError(
                "refused",
                job.bundle_message or "this build has no downloadable bundle",
                "inspect the build in your workspace",
                job.bundle_code or CODE_BUNDLE_MISSING,
            )
        directory = self.job_directory(job).resolve()
        for item in job.files:
            path = self._verified_path(directory, item.name)
            size, digest = _checksum(path)
            if (size, digest) != (item.bytes, item.sha256):
                raise ToolError(
                    "failed",
                    f"artifact {item.name} changed after the build was verified",
                    "delete this build and run it again",
                    CODE_ARTIFACT_UNSAFE,
                )
        bundle = self.control / job.bundle
        if not bundle.is_file() or bundle.is_symlink():
            raise ToolError("error", "the bundle file is missing", code=CODE_BUNDLE_MISSING)
        return BuildDownload(
            path=bundle,
            filename=f"cellulose-forge-{job.build_id}.zip",
            bytes=bundle.stat().st_size,
        )

    def build_structure(self, build_id: str) -> BuildDownload:
        """A verified PDB coordinate file suitable for the local viewer."""
        job = self._require_completed(build_id)
        candidates = [item for item in job.files if Path(item.name).suffix.lower() == ".pdb"]
        preferred = sorted(
            candidates,
            key=lambda item: (Path(item.name).name != "structure.pdb", item.name),
        )
        if not preferred:
            raise ToolError(
                "refused",
                "this build has no PDB coordinate file for the browser viewer",
                "download the verified bundle and open its coordinates in a molecular viewer",
                CODE_BUNDLE_MISSING,
            )
        item = preferred[0]
        directory = self.job_directory(job).resolve()
        path = self._verified_path(directory, item.name)
        size, digest = _checksum(path)
        if (size, digest) != (item.bytes, item.sha256):
            raise ToolError(
                "failed",
                f"artifact {item.name} changed after the build was verified",
                "delete this build and run it again",
                CODE_ARTIFACT_UNSAFE,
            )
        return BuildDownload(path, Path(item.name).name, "chemical/x-pdb", size)

    def cancel_build(self, build_id: str) -> dict[str, Any]:
        """Stop one queued or running build and its whole process group.

        The state check and the cancellation of a build that has not started
        are one registry transaction. Checked and written separately, a worker
        could finish the build in between, and the cancellation would then be
        derived from a record that is already stale: writing it would replace
        the completed state, drop the verified files from the record and leave
        the manifest and bundle the build had already written in the control
        directory with nothing referring to them, so not even a later deletion
        would remove them. Inside the transaction the record is re-read under
        the same lock the completing write takes, so a build that finished
        first is refused rather than rewritten.
        """
        self._validated_build_id(build_id)
        with self._guard:
            # Marked before the state is read, so a worker about to launch this
            # build sees the withdrawal rather than starting it.
            self._cancelled.add(build_id)
            process = self._processes.get(build_id)
        try:
            with self._transaction() as jobs:
                job = jobs.get(build_id)
                if job is None:
                    raise UnknownBuildError(build_id)
                if job.state not in ACTIVE_STATES:
                    raise BuildStateError(
                        f"build {build_id} is already {job.state}",
                        "delete it instead, or start a new build",
                    )
                if process is None:
                    # Not started: it is closed here, and the worker will skip
                    # it rather than starting a withdrawn build.
                    jobs[build_id] = replace(
                        job,
                        state=CANCELLED,
                        code=CODE_CANCELLED,
                        message="the build was cancelled before it started",
                        completed_at=_now(),
                    )
        except ToolError:
            # Nothing was cancelled, so the mark must not outlive the refusal.
            with self._guard:
                self._cancelled.discard(build_id)
            raise
        if process is not None:
            self._terminate(process)
            future = self._futures.get(build_id)
            if future is not None:
                # The worker still has to record the cancelled state; waiting
                # for it means the reply already shows the settled build.
                with suppress(Exception):
                    future.result(timeout=TERMINATION_GRACE_SECONDS * 2)
        return self._lookup(build_id).status_payload()

    def delete_build(self, build_id: str) -> dict[str, Any]:
        """Remove one finished build, its bundle and its control data."""
        job = self._lookup(build_id)
        if job.state not in FINISHED_STATES:
            raise BuildStateError(
                f"build {build_id} is {job.state}",
                "cancel it first, then delete it",
            )
        directory = self.job_directory(job)
        if (
            directory.is_dir()
            and not directory.is_symlink()
            and directory.resolve().is_relative_to(self._build_root().resolve())
        ):
            shutil.rmtree(directory)
        for relative in (job.bundle, job.manifest, job.log):
            if relative is not None:
                with suppress(OSError):
                    (self.control / relative).unlink(missing_ok=True)
        staged = self.control / "staging" / job.build_id
        if staged.is_dir() and not staged.is_symlink():
            shutil.rmtree(staged)
        with self._transaction() as jobs:
            jobs.pop(build_id, None)
        with self._guard:
            self._cancelled.discard(build_id)
            self._futures.pop(build_id, None)
        return {"status": "ok", "build_id": build_id, "state": "deleted"}

    def shutdown(self, *, wait: bool = True) -> None:
        """Stop accepting work and cancel every queued or running build.

        Executor workers are non-daemon threads, so merely shutting down the
        pool with ``wait=False`` still leaves the interpreter waiting for a
        running builder at process exit. Settle each known job through the
        normal cancellation path first: that closes queued registry records
        and terminates a running builder's complete process group.
        """
        with self._guard:
            pool = self._pool
            build_ids = tuple(self._futures)
        for build_id in build_ids:
            with suppress(ToolError):
                self.cancel_build(build_id)
        with self._guard:
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=wait, cancel_futures=True)


# The absolute-path shape the shared redaction layer recognizes, reused here so
# a bundle scan and a redacted message agree on what a local path looks like.
# Require a root and a following path component. This catches arbitrary POSIX
# and Windows roots (including HPC paths such as ``/gpfs`` and ``/srv``) while
# avoiding URLs and force-field notation such as ``NAD+/NADH`` or ``/INDO``.
_PATH_COMPONENT = r"[^/\s'\"(),;:<>]+"
_ABSOLUTE_PATH = re.compile(
    rf"(?<![\w.~<>:/+\-])(?:"
    rf"[A-Za-z]:[\\/](?:{_PATH_COMPONENT}[\\/])*{_PATH_COMPONENT}"
    rf"|/(?!/)(?:{_PATH_COMPONENT}/)+{_PATH_COMPONENT})"
)


# Interpreter lines that name no local location. A generated runner starts with
# one so it can be executed directly; it is identical on every machine.
PORTABLE_INTERPRETER_LINES = frozenset({b"#!/usr/bin/env python3"})


def _without_portable_interpreter_line(content: bytes) -> str:
    """The text the absolute-path scan reads for one bundle member.

    The whole member, unless its first line is byte-for-byte a known portable
    interpreter line ended by a newline; then that line alone is left out.
    Anything appended to the line, a different interpreter, a carriage return
    or the same text on a later line is scanned as usual.
    """
    first, newline, rest = content.partition(b"\n")
    if newline and first in PORTABLE_INTERPRETER_LINES:
        content = rest
    return content.decode("utf-8", errors="replace")


def _group_has_exited(group: int, grace: float) -> bool:
    """Whether every member of a process group is gone, within ``grace``."""
    deadline = time.monotonic() + grace
    while True:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # pragma: no cover - not ours to wait for
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(TERMINATION_POLL_SECONDS)
