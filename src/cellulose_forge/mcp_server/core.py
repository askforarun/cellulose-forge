"""MCP-independent core of the CelluloseForge MCP server.

This module is a thin adapter around the existing CLI and Python API. It never
constructs, parameterizes or validates a molecular system itself: builds run
the ``cellulose-forge build`` command in a subprocess, capability answers come
from :mod:`cellulose_forge.polymer_profiles`, and environment answers come from
:mod:`cellulose_forge.doctor`. Everything here returns compact, JSON-ready
dictionaries; the MCP SDK glue lives in :mod:`cellulose_forge.mcp_server.server`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from cellulose_forge import __version__
from cellulose_forge.mcp_server import schemas
from cellulose_forge.refusals import parse_coded_refusal
from cellulose_forge.request_model import (
    ALLOMORPH_DEFINITIONS,
    REQUEST_LIMIT_CODE,
    REQUEST_SCOPE_CODE,
    RequestLimitError,
    RequestScopeError,
    builder_refused_fields,
    check_request_limits,
    check_request_scope,
    inapplicable_fields,
)

CONTROL_DIRECTORY = ".cellulose_forge_mcp"
WORKSPACE_LOCK_TIMEOUT_SECONDS = 30.0
DEFAULT_BUILD_ROOT = "builds"
DIAGNOSTIC_CHARACTERS = 400
# 58 characters of framing + 2 x (message + fix) must stay within 600 (150 tokens).
ERROR_MESSAGE_AND_FIX_CHARACTERS = 268
MAXIMUM_ERROR_FIX_CHARACTERS = 130
MAXIMUM_OUTPUT_PATH_CHARACTERS = 200
MAXIMUM_WARNINGS = 5
MAXIMUM_WARNING_CHARACTERS = 160
_BUILD_ID_DIGITS = 6
_MAXIMUM_BUILD_ID_DIGITS = 16
_REPORT_NAMES = ("build_report.json", "structure.build_report.json")
_ORTHOGONAL_ANGLE_DEGREES = 90.0
_ANGLE_TOLERANCE_DEGREES = 1e-3
_GRO_ORTHORHOMBIC_VALUES = 3
_GRO_TRICLINIC_VALUES = 9
_CRYST1_MINIMUM_LENGTH = 54
_PREFIXED_ABSOLUTE_PATH = re.compile(r"(?<![\w.~<>-])(?:[A-Za-z]:[\\/]|/)[^\s'\"(),;:<>]+")
_WARNING_LINE = re.compile(r"(?:^|\s)(\w+Warning): (.+)$")
_REMEDY_VERBS = (
    "increase",
    "decrease",
    "use",
    "pass",
    "install",
    "set",
    "choose",
    "add",
    "remove",
    "run",
    "generate",
    "restart",
    "reduce",
    "provide",
)
_ENGINE_ARTIFACT_PREFIXES = {
    "gromacs": "gromacs_",
    "openmm": "openmm_",
    "lammps": "lammps_",
    "namd": "namd_",
    "amber": "amber_",
}


class ToolError(Exception):
    """A one-line, client-facing refusal or failure."""

    def __init__(
        self, status: str, message: str, fix: str | None = None, code: str | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.fix = fix
        self.code = code


@dataclass(frozen=True)
class ToolResponse:
    """Structured content, a one-line text summary, and the MCP error flag."""

    structured: dict[str, Any]
    text: str
    is_error: bool = False


@dataclass(frozen=True)
class RunResult:
    """Outcome of one build subprocess."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


BuildRunner = Callable[[Sequence[str], Path, float], RunResult]


def _default_runner(arguments: Sequence[str], workspace: Path, timeout: float) -> RunResult:
    """Run ``cellulose-forge build`` with the server's own interpreter."""
    command = [sys.executable, "-m", "cellulose_forge.cli", "build", *arguments]
    try:
        completed = subprocess.run(
            command,
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        return RunResult(
            returncode=-1,
            stdout=_as_text(error.stdout),
            stderr=_as_text(error.stderr),
            timed_out=True,
        )
    return RunResult(completed.returncode, completed.stdout, completed.stderr)


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


@dataclass(frozen=True)
class ServerConfig:
    """Launch-time configuration. MCP clients cannot change any of these."""

    workspace: Path
    charmm_parameter_file: Path | None = None
    charmm_force_field_directory: Path | None = None
    drude_toppar_directory: Path | None = None
    amoeba_source_directory: Path | None = None
    tleap_executable: str = "tleap"
    parmed_python: str | None = None
    openmm_python: str | None = None
    lammps_executable: str = "lmp"
    namd_executable: str = "namd3"
    build_timeout_seconds: float = 3600.0
    lock_timeout_seconds: float = WORKSPACE_LOCK_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        """Anchor a relative workspace once, before any worker changes directory."""
        object.__setattr__(self, "workspace", self.workspace.expanduser().resolve())


def estimate_tokens(value: object) -> int:
    """Deterministic token estimate: ceil(characters / 4) of compact JSON."""
    text = value if isinstance(value, str) else compact_json(value)
    return math.ceil(len(text) / 4)


def compact_json(value: object) -> str:
    """Serialize without whitespace, preserving insertion order."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def response_tokens(response: ToolResponse) -> int:
    """Estimated tokens a client reads: structured content plus the text line."""
    return estimate_tokens(compact_json(response.structured) + response.text)


# ---------------------------------------------------------------------------
# Redaction and messages
# ---------------------------------------------------------------------------


class Redactor:
    """Rewrite local absolute paths so results stay portable and private."""

    def __init__(self, workspace: Path) -> None:
        self._workspace = str(workspace)
        self._home = str(Path.home())

    def text(self, value: str) -> str:
        """Redact one string."""
        for root in sorted({self._workspace, os.path.realpath(self._workspace)}, key=len)[::-1]:
            value = value.replace(root + os.sep, "").replace(root, ".")

        def replace(match: re.Match[str]) -> str:
            name = re.split(r"[\\/]", match.group(0).rstrip("\\/"))[-1]
            return f"<local>/{name}" if name else "<local>"

        return _PREFIXED_ABSOLUTE_PATH.sub(replace, value)

    def value(self, value: Any) -> Any:
        """Redact every string inside a JSON-like value."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {key: self.value(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [self.value(item) for item in value]
        return value


def _split_fix(message: str) -> tuple[str, str | None]:
    """Separate a trailing CLI remedy ("...; increase --cells") from a message."""
    head, separator, tail = message.rpartition("; ")
    if separator and tail.split(" ", 1)[0].lower() in _REMEDY_VERBS:
        return head, tail
    return message, None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def error_response(error: ToolError) -> ToolResponse:
    """Render a refusal or failure as one compact, actionable result."""
    # The text line repeats message and fix, so they share one character budget
    # that keeps the whole response within the 150-token error budget.
    fix = _clip(" ".join(error.fix.split()), MAXIMUM_ERROR_FIX_CHARACTERS) if error.fix else ""
    message = _clip(" ".join(error.message.split()), ERROR_MESSAGE_AND_FIX_CHARACTERS - len(fix))
    structured: dict[str, Any] = {"status": error.status, "message": message}
    if error.code is not None:
        structured["code"] = error.code
    text = f"{error.status}: {message}"
    if fix:
        structured["fix"] = fix
        text += f" Fix: {fix}"
    return ToolResponse(structured, text, is_error=True)


def _tail(text: str, limit: int = DIAGNOSTIC_CHARACTERS) -> str:
    stripped = text.strip()
    return stripped if len(stripped) <= limit else "..." + stripped[-limit:]


def _cli_refusal(stderr: str) -> str | None:
    """Return the argparse refusal text from a CLI exit-2 diagnostic."""
    for line in reversed(stderr.strip().splitlines()):
        marker = ": error: "
        if marker in line:
            return line.split(marker, 1)[1].strip()
    return None


def _exception_line(stderr: str) -> str | None:
    """Return the final ``Type: message`` line of a Python traceback."""
    lines = [line.strip() for line in stderr.strip().splitlines() if line.strip()]
    if not lines or not any(line.startswith("Traceback") for line in lines):
        return None
    final = lines[-1]
    exception_type, separator, message = final.partition(": ")
    return message if separator and exception_type.replace(".", "").isidentifier() else final


def _warnings(stderr: str, redactor: Redactor) -> list[str]:
    found: list[str] = []
    for line in stderr.splitlines():
        match = _WARNING_LINE.search(line.strip())
        if match is None:
            continue
        message = redactor.text(match.group(2).strip())
        if len(message) > MAXIMUM_WARNING_CHARACTERS:
            message = message[: MAXIMUM_WARNING_CHARACTERS - 3] + "..."
        if message not in found:
            found.append(message)
    return found[:MAXIMUM_WARNINGS]


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def _type_ok(expected: str, value: Any) -> bool:
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    return True


def _validate_value(name: str, specification: Mapping[str, Any], value: Any) -> None:
    # NaN compares false against every bound, so it must be refused explicitly.
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolError("refused", f"{name} must be a finite number", code=REQUEST_LIMIT_CODE)
    if "enum" in specification and value not in specification["enum"]:
        choices = ", ".join(str(item) for item in specification["enum"])
        # The value is untrusted and may be unhashable (a list or an object).
        replacement = (
            schemas.REMOVED_SHAPES.get(value)
            if name == "shape" and isinstance(value, str)
            else None
        )
        fix = (
            f'use "{replacement}"; the duplicate shape name "{value}" has been removed'
            if replacement is not None
            else None
        )
        raise ToolError("refused", f"{name} must be one of: {choices}", fix)
    expected = specification.get("type")
    if expected is not None and not _type_ok(expected, value):
        raise ToolError("refused", f"{name} must be {expected}")
    if "minimum" in specification and value < specification["minimum"]:
        raise ToolError("refused", f"{name} must be >= {specification['minimum']}")
    if "pattern" in specification and not re.fullmatch(specification["pattern"], value):
        raise ToolError("refused", f"{name} is not valid")
    if expected == "array":
        minimum = specification.get("minItems")
        maximum = specification.get("maxItems")
        if minimum is not None and len(value) < minimum:
            raise ToolError("refused", f"{name} needs at least {minimum} values")
        if maximum is not None and len(value) > maximum:
            raise ToolError("refused", f"{name} takes at most {maximum} values")
        if specification.get("uniqueItems") and len(set(map(str, value))) != len(value):
            raise ToolError("refused", f"{name} values must be unique")
        for item in value:
            _validate_value(name, specification.get("items", {}), item)


def validate_arguments(
    schema: Mapping[str, Any], arguments: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Validate tool arguments against the compact schema subset used here."""
    values = dict(arguments or {})
    properties: Mapping[str, Any] = schema["properties"]
    unknown = sorted(set(values) - set(properties))
    if unknown:
        raise ToolError("refused", f"unknown argument(s): {', '.join(unknown)}")
    missing = [name for name in schema.get("required", ()) if values.get(name) is None]
    if missing:
        raise ToolError("refused", f"missing required argument(s): {', '.join(missing)}")
    cleaned: dict[str, Any] = {}
    for name, value in values.items():
        if value is None:
            continue
        _validate_value(name, properties[name], value)
        cleaned[name] = value
    return cleaned


def validate_build_request(
    arguments: Mapping[str, Any] | None, schema: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Validate a build request against the schema and shared resource ceilings."""
    cleaned = validate_arguments(schemas.BUILD_SCHEMA if schema is None else schema, arguments)
    _check_limits(cleaned)
    return cleaned


# Engine the command-line builder writes when a force-field request names none.
_DEFAULT_ENGINES = {"none": (), "charmm-drude": ("namd",), "amoeba": ("openmm",)}


def normalize_build_request(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Return the request defaults used by the CLI and recorded build identity."""
    request = {
        key: value
        for key, value in sorted(arguments.items())
        if key not in {"detail", "overwrite", "output"}
    }
    request.setdefault("polymer", "cellulose")
    request.setdefault("force_field", "none")
    # Mirror the CLI default engine for each force field.
    if not request.get("engines"):
        request["engines"] = list(_DEFAULT_ENGINES.get(request["force_field"], ("gromacs",)))
    return dict(sorted(request.items()))


def _refuse_polarizable_scope(request: Mapping[str, Any]) -> None:
    """The CLI's polarizable checks, which it runs before reading the crystal."""
    from cellulose_forge.limitations import POLARIZABLE_SCOPES  # noqa: PLC0415

    force_field = str(request["force_field"])
    scope = POLARIZABLE_SCOPES.get(force_field)
    if scope is None:
        return
    shape = str(request.get("shape", ""))
    boundary = request.get("chain_boundary")
    if any(engine not in scope.engines for engine in request["engines"]):
        supported = ", ".join(sorted(scope.engines))
        raise ToolError(
            "refused",
            f"{force_field} supports only these engines: {supported}",
            code="CF_ENGINE_FORCE_FIELD_MISMATCH",
        )
    outside_scope = request["polymer"] not in scope.polymers or shape not in scope.shapes
    # The CLI tests the Drude chain boundary before the polymer and shape.
    if outside_scope and force_field != "charmm-drude":
        raise ToolError(
            "refused",
            f"{force_field} does not support this polymer and shape combination",
            code="CF_POLARIZABLE_SCOPE",
        )
    if boundary is not None and boundary not in scope.chain_boundaries:
        raise ToolError(
            "refused",
            f"{force_field} does not support {boundary} chains",
            f"use chain_boundary {' or '.join(sorted(scope.chain_boundaries))}",
            "CF_CHAIN_BOUNDARY_SCOPE",
        )
    if outside_scope:
        raise ToolError(
            "refused",
            f"{force_field} does not support this polymer and shape combination",
            code="CF_POLARIZABLE_SCOPE",
        )
    if force_field == "amoeba" and shape == "slab" and request.get("allomorph") == "I-alpha":
        raise ToolError(
            "refused",
            "AMOEBA I-alpha slabs are temporarily unsupported; the I-alpha 36-chain "
            "fibril remains supported",
            code=REQUEST_SCOPE_CODE,
        )


def preflight_build_request(
    arguments: Mapping[str, Any], *, refuse_ignored_fields: bool = True
) -> dict[str, Any]:
    """Apply the builder's own refusals without constructing a system.

    The checks run in the order the command-line builder applies them, and a
    refusal carries the code the builder gives it. Refusals the builder leaves
    uncoded are reported as ``CF_REQUEST_SCOPE``. A request that passes here and
    has no missing requirement is one the builder accepts.

    The builder silently ignores some values that do not belong to the shape,
    such as ``vacuum`` on a bulk crystal. With ``refuse_ignored_fields`` those
    are refused as well, which is the deliberate, stricter behaviour of
    interactive forms; without it only the fields the builder refuses are.
    """
    from cellulose_forge.polymer_profiles import (  # noqa: PLC0415
        capability_error,
        engine_capability_error,
    )

    request = normalize_build_request(arguments)
    polymer = str(request["polymer"])
    allomorph = str(request.get("allomorph", ""))
    shape = str(request.get("shape", ""))
    force_field = str(request["force_field"])
    engines = tuple(str(value) for value in request["engines"])
    boundary_value = request.get("chain_boundary")
    chain_boundary = str(boundary_value) if boundary_value is not None else None

    engine_error = engine_capability_error(polymer, force_field, engines)
    if engine_error is not None:
        raise ToolError("refused", engine_error, code="CF_ENGINE_FORCE_FIELD_MISMATCH")
    _refuse_polarizable_scope(request)

    if allomorph and allomorph not in ALLOMORPH_DEFINITIONS.get(polymer, {}):
        supported = ", ".join(ALLOMORPH_DEFINITIONS.get(polymer, {}))
        raise ToolError(
            "refused",
            f"{allomorph!r} is not a {polymer} allomorph; choose {supported}",
            code=REQUEST_SCOPE_CODE,
        )

    unsupported = capability_error(polymer, force_field, shape, engines, chain_boundary)
    if unsupported is not None:
        # The same mapping the CLI applies to this diagnostic.
        if "periodic chains" in unsupported or "finite chains" in unsupported:
            code = "CF_CHAIN_BOUNDARY_SCOPE"
        elif force_field in {"charmm-drude", "amoeba"}:
            code = "CF_POLARIZABLE_SCOPE"
        else:
            code = REQUEST_SCOPE_CODE
        raise ToolError("refused", unsupported, code=code)

    stale = (
        inapplicable_fields(request) if refuse_ignored_fields else builder_refused_fields(request)
    )
    if stale:
        raise ToolError(
            "refused",
            f"{shape} requests do not take: {', '.join(stale)}",
            "remove fields left over from another shape",
            REQUEST_SCOPE_CODE,
        )

    if shape in {"unit-cell", "bulk"} and chain_boundary == "finite":
        raise ToolError(
            "refused",
            f"{shape} requires periodic chains",
            code="CF_CHAIN_BOUNDARY_SCOPE",
        )
    try:
        check_request_scope(request)
    except RequestScopeError as error:
        raise ToolError("refused", error.message, error.fix, error.code) from error
    return request


def _check_limits(request: Mapping[str, Any]) -> None:
    try:
        check_request_limits(request)
    except RequestLimitError as error:
        raise ToolError("refused", error.message, error.fix, REQUEST_LIMIT_CODE) from error


def capability_rows(arguments: Mapping[str, Any]) -> ToolResponse:
    """Return the capability rows that match the filters.

    This reads only the declared polymer profiles. It needs no workspace and
    no server configuration, so read-only adapters can call it directly.
    """
    from cellulose_forge import cli  # noqa: PLC0415 - avoid import cost at server start
    from cellulose_forge.limitations import POLARIZABLE_SCOPES  # noqa: PLC0415
    from cellulose_forge.polymer_profiles import (  # noqa: PLC0415
        _ENGINE_ORDER,
        _SHAPE_ORDER,
        POLYMER_PROFILES,
        capability_error,
    )

    filters = {
        key: arguments[key]
        for key in ("polymer", "shape", "force_field", "engine")
        if key in arguments
    }
    structured: dict[str, Any]
    if not filters and not arguments.get("all", False):
        structured = {
            "status": "filter_required",
            "polymers": list(POLYMER_PROFILES),
            "force_fields": list(schemas.FORCE_FIELDS),
            "hint": "filter by polymer, shape, force_field or engine, or pass all=true",
        }
        return ToolResponse(structured, "filter_required: pass a filter or all=true")
    allomorphs = {
        "cellulose": list(cli._CELLULOSE_ALLOMORPHS),
        "chitin": list(cli._CHITIN_ALLOMORPHS),
        "mannan": list(cli._MANNAN_ALLOMORPHS),
    }
    rows: list[dict[str, Any]] = []
    for polymer, profile in POLYMER_PROFILES.items():
        if filters.get("polymer", polymer) != polymer:
            continue
        for force_field, capability in profile.force_fields.items():
            # Advertise only what the build tool accepts; backends that need
            # user-supplied parameter directories are not exposed here yet.
            if force_field not in schemas.FORCE_FIELDS:
                continue
            if filters.get("force_field", force_field) != force_field:
                continue
            shapes = [shape for shape in _SHAPE_ORDER if shape in capability.shapes]
            engines = [engine for engine in _ENGINE_ORDER if engine in capability.engines]
            polarizable_scope = POLARIZABLE_SCOPES.get(force_field)
            if polarizable_scope is not None:
                shapes = [shape for shape in shapes if shape in polarizable_scope.shapes]
                engines = [engine for engine in engines if engine in polarizable_scope.engines]
            if "shape" in filters and filters["shape"] not in shapes:
                continue
            if "engine" in filters and filters["engine"] not in engines:
                continue
            row: dict[str, Any] = {
                "polymer": polymer,
                "force_field": force_field,
                "shapes": shapes,
                "engines": engines,
            }
            if polarizable_scope is not None:
                row["chain_boundaries"] = sorted(polarizable_scope.chain_boundaries)
            periodic_only = [
                shape
                for shape in shapes
                if capability_error(polymer, force_field, shape, (), "finite") is not None
                and capability_error(polymer, force_field, shape, (), "periodic") is None
            ]
            if periodic_only:
                row["periodic_only"] = periodic_only
            finite_only = [engine for engine in engines if engine in capability.finite_only_engines]
            if finite_only:
                row["finite_only_engines"] = finite_only
            rows.append(row)
    polymers = sorted({row["polymer"] for row in rows}, key=list(POLYMER_PROFILES).index)
    structured = {
        "status": "ok",
        "rows": rows,
        "allomorphs": {polymer: allomorphs[polymer] for polymer in polymers},
    }
    return ToolResponse(structured, f"ok: {len(rows)} capability row(s)")


# ---------------------------------------------------------------------------
# Workspace, paths and registry
# ---------------------------------------------------------------------------


class Workspace:
    """A configured root that contains every output, log and the registry."""

    def __init__(self, root: Path, lock_timeout: float = WORKSPACE_LOCK_TIMEOUT_SECONDS) -> None:
        if not str(root):
            raise ValueError("an MCP workspace root is required")
        root = Path(root).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        if not root.is_dir():
            raise ValueError(f"MCP workspace is not a directory: {root}")
        self.root = root.resolve()
        self.control = self.root / CONTROL_DIRECTORY
        self.logs = self.control / "logs"
        self.trash = self.control / "replaced"
        self.staging = self.control / "staging"
        self.registry_path = self.control / "registry.json"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)
        # Threads of one server share the thread lock; separate server processes
        # (one per MCP client) share the workspace file lock.
        self._thread_lock = threading.Lock()
        # Import filelock here so that importing this
        # module never fails, and the launcher can print the install hint instead.
        from filelock import FileLock, Timeout  # noqa: PLC0415

        # A native OS lock on a pathname that is never unlinked: a process can
        # only wait for another's active lock, never delete or age it out, and
        # filesystems without OS locking fail loudly instead of falling back to
        # a reclaimable "soft" lock.
        self.lock_path = self.control / "workspace.lock"
        self.lock_timeout = lock_timeout
        self._file_lock = FileLock(self.lock_path, thread_local=False, preserve_lock_file=True)
        self._lock_timeout: type[Exception] = Timeout

    def relative(self, path: Path) -> str:
        """Workspace-relative POSIX path for results."""
        return path.resolve().relative_to(self.root).as_posix()

    def resolve_output(self, requested: str) -> Path:
        """Resolve a client-supplied output directory strictly inside the workspace."""
        if not requested or len(requested) > MAXIMUM_OUTPUT_PATH_CHARACTERS:
            raise ToolError("refused", "output must be a short workspace-relative path")
        if "\\" in requested or "\x00" in requested or requested.startswith("~"):
            raise ToolError("refused", "output must be a plain workspace-relative path")
        pure = PurePosixPath(requested)
        if pure.is_absolute() or re.match(r"^[A-Za-z]:", requested):
            raise ToolError(
                "refused",
                "absolute output paths are not allowed",
                "use a workspace-relative path such as builds/my_slab",
            )
        # Inspect the raw components: PurePosixPath silently drops "." and "//".
        parts = tuple(requested.removesuffix("/").split("/"))
        if any(part in {"", ".", ".."} for part in parts):
            raise ToolError("refused", "output must not contain '.' or '..' components")
        if any(part.startswith(".") for part in parts):
            raise ToolError("refused", "output must not use hidden directories")
        candidate = self.root.joinpath(*parts)
        if candidate.is_symlink():
            raise ToolError("refused", "output must not be a symbolic link")
        resolved = candidate.resolve()
        if resolved == self.root or not resolved.is_relative_to(self.root):
            raise ToolError("refused", "output resolves outside the MCP workspace")
        if resolved.is_relative_to(self.control):
            raise ToolError("refused", "output must not be inside the server control directory")
        return resolved

    def read_state(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Read committed builds and in-progress reservations (empty when absent)."""
        if not self.registry_path.is_file():
            return {"builds": {}, "reservations": {}}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ToolError(
                "error",
                "the MCP build registry is unreadable",
                "inspect .cellulose_forge_mcp/registry.json",
            ) from error
        data = data if isinstance(data, dict) else {}
        state: dict[str, dict[str, dict[str, Any]]] = {}
        for key in ("builds", "reservations"):
            value = data.get(key, {})
            state[key] = value if isinstance(value, dict) else {}
        return state

    def load_registry(self) -> dict[str, dict[str, Any]]:
        """Committed builds only."""
        return self.read_state()["builds"]

    def write_state(self, state: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> None:
        """Write the registry atomically with deterministic ordering (caller holds the lock)."""
        payload = {
            "schema_version": 1,
            "builds": dict(sorted(state["builds"].items())),
            "reservations": dict(sorted(state["reservations"].items())),
        }
        temporary = self.registry_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.registry_path)

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Exclusive access to the registry across threads and server processes.

        Held only for short registry transactions, never for a whole build.
        """
        with self._thread_lock:
            try:
                self._file_lock.acquire(timeout=self.lock_timeout)
            except self._lock_timeout as error:
                raise ToolError(
                    "refused",
                    "the MCP workspace is locked by another server "
                    f"(waited {self.lock_timeout:g} s)",
                    "retry shortly",
                ) from error
            try:
                yield
            finally:
                self._file_lock.release()


def _owner(builds: Mapping[str, Mapping[str, Any]], relative_output: str) -> str | None:
    """The registered build that occupies an output directory, if any."""
    return next(
        (key for key, entry in sorted(builds.items()) if entry.get("output") == relative_output),
        None,
    )


def _digest(request: Mapping[str, Any], output: str | None) -> str:
    material = compact_json({"request": request, "output": output})
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def allocate_build_id(
    request: Mapping[str, Any], output: str | None, registry: Mapping[str, Mapping[str, Any]]
) -> str:
    """Return the stable ID for a request/output pair, lengthening on collision."""
    digest = _digest(request, output)
    for digits in range(_BUILD_ID_DIGITS, _MAXIMUM_BUILD_ID_DIGITS + 1, 2):
        candidate = f"build_{digest[:digits]}"
        entry = registry.get(candidate)
        if entry is None or entry.get("digest") == digest:
            return candidate
    raise ToolError("error", "could not allocate a unique build ID")


# ---------------------------------------------------------------------------
# Build-report helpers (read-only views of existing reports)
# ---------------------------------------------------------------------------


def find_report(directory: Path) -> Path | None:
    """Locate the build report written by the CLI."""
    for name in _REPORT_NAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def load_report(directory: Path) -> dict[str, Any]:
    """Read a build report, or raise a one-line ToolError."""
    path = find_report(directory)
    if path is None:
        raise ToolError("error", "build report is missing", "rebuild with overwrite=true")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ToolError("error", "build report is not valid JSON") from error
    if not isinstance(report, dict):
        raise ToolError("error", "build report is not a JSON object")
    return report


def process_identity(pid: int) -> str | None:
    """Return a start identity that distinguishes reused process IDs."""
    stat = Path(f"/proc/{pid}/stat")
    boot_id = Path("/proc/sys/kernel/random/boot_id")
    if stat.is_file() and boot_id.is_file():
        try:
            # Field 22 is the process start time in clock ticks.  The command
            # name may contain spaces, so split only after its final ')'.
            fields = stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
            return f"{boot_id.read_text(encoding='utf-8').strip()}:{fields[19]}"
        except (OSError, IndexError):
            return None
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ("ps", "-p", str(pid), "-o", "lstart="),
                capture_output=True,
                check=False,
                env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        value = result.stdout.strip()
        return value or None
    return None


def report_engines(report: Mapping[str, Any]) -> list[str]:
    """Engines recorded by any report flavour."""
    engines = report.get("md_engines", report.get("engines", []))
    return [str(engine) for engine in engines] if isinstance(engines, list) else []


def report_atom_count(report: Mapping[str, Any]) -> int | None:
    """Atom count recorded by any report flavour."""
    # A finite coordinate-only build writes chain-end atoms the crystal count
    # omits, so the count of atoms actually written is preferred over it.
    for key in (
        "force_field_atom_count",
        "atom_count",
        "written_atom_count",
        "crystallographic_atom_count",
    ):
        value = report.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def report_artifacts(report: Mapping[str, Any]) -> dict[str, str]:
    """Artifact role -> file name, keeping only file-name entries.

    Some reports also record settings under ``outputs`` (for example OpenFF's
    ``validation_platform: "Reference"``); every CelluloseForge artifact has an
    extension, so names without one are not files.
    """
    outputs = report.get("outputs", {})
    if not isinstance(outputs, Mapping):
        return {}
    return {
        str(role): name
        for role, name in outputs.items()
        if isinstance(name, str)
        and "." in name.strip(".")
        and "/" not in name
        and "\\" not in name
        and " " not in name
    }


def _gro_box(path: Path) -> list[float] | None:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return None
    values = [float(value) * 10.0 for value in lines[-1].split()]
    if len(values) == _GRO_ORTHORHOMBIC_VALUES:
        return [*values, 90.0, 90.0, 90.0]
    if len(values) != _GRO_TRICLINIC_VALUES:
        return None
    vectors = (
        (values[0], values[3], values[4]),
        (values[5], values[1], values[6]),
        (values[7], values[8], values[2]),
    )
    lengths = [math.sqrt(sum(component**2 for component in vector)) for vector in vectors]

    def angle(first: int, second: int) -> float:
        dot = sum(a * b for a, b in zip(vectors[first], vectors[second], strict=True))
        cosine = max(-1.0, min(1.0, dot / (lengths[first] * lengths[second])))
        return math.degrees(math.acos(cosine))

    return [*lengths, angle(1, 2), angle(0, 2), angle(0, 1)]


def _pdb_box(path: Path) -> list[float] | None:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("CRYST1") and len(line) >= _CRYST1_MINIMUM_LENGTH:
                return [float(line[start:end]) for start, end in _CRYST1_FIELDS]
            if line.startswith(("ATOM", "HETATM")):
                return None
    return None


_CRYST1_FIELDS = ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))
_CIF_CELL_KEYS = (
    "_cell.length_a",
    "_cell.length_b",
    "_cell.length_c",
    "_cell.angle_alpha",
    "_cell.angle_beta",
    "_cell.angle_gamma",
)


def _cif_box(path: Path) -> list[float] | None:
    found: dict[str, float] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 2 and parts[0] in _CIF_CELL_KEYS:  # noqa: PLR2004
                found[parts[0]] = float(parts[1])
            if len(found) == len(_CIF_CELL_KEYS):
                return [found[key] for key in _CIF_CELL_KEYS]
            if line.startswith(("ATOM", "HETATM")):
                break
    return None


def build_box(directory: Path, artifacts: Mapping[str, str]) -> dict[str, list[float]] | None:
    """Read only the cell record of a coordinate file; never its atoms."""
    candidates = [artifacts.get("gromacs_coordinates"), artifacts.get("coordinates")]
    for name in candidates:
        if not name:
            continue
        path = directory / name
        if not path.is_file():
            continue
        try:
            if name.endswith(".gro"):
                box = _gro_box(path)
            elif name.endswith(".cif"):
                box = _cif_box(path)
            else:
                box = _pdb_box(path)
        except (OSError, ValueError):
            box = None
        if box is None:
            continue
        result = {"lengths_angstrom": [round(value, 2) for value in box[:3]]}
        angles = [round(value, 2) for value in box[3:]]
        if any(
            abs(angle - _ORTHOGONAL_ANGLE_DEGREES) > _ANGLE_TOLERANCE_DEGREES for angle in box[3:]
        ):
            result["angles_degrees"] = angles
        return result
    return None


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------


@dataclass
class CelluloseForgeMCP:
    """Implements the five tools on top of the existing CelluloseForge API/CLI."""

    config: ServerConfig
    runner: BuildRunner = _default_runner
    diagnostics: Callable[..., tuple[Any, ...]] | None = None
    workspace: Workspace = field(init=False)
    redactor: Redactor = field(init=False)

    def __post_init__(self) -> None:
        self.workspace = Workspace(self.config.workspace, self.config.lock_timeout_seconds)
        self.redactor = Redactor(self.workspace.root)

    # -- dispatch -----------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, Any] | None) -> ToolResponse:
        """Run one tool; every failure becomes a one-line error result."""
        handlers: dict[str, Callable[[dict[str, Any]], ToolResponse]] = {
            "build": self.build,
            "list_capabilities": self.list_capabilities,
            "check_build": self.check_build,
            "doctor": self.doctor,
            "explain_provenance": self.explain_provenance,
        }
        schema = {tool: tool_schema for tool, _description, tool_schema in schemas.TOOLS}
        if name not in handlers:
            return error_response(ToolError("refused", f"unknown tool {name!r}"))
        try:
            validated = (
                validate_build_request(arguments)
                if name == "build"
                else validate_arguments(schema[name], arguments)
            )
            return handlers[name](validated)
        except ToolError as error:
            return error_response(
                ToolError(
                    error.status,
                    self.redactor.text(error.message),
                    self.redactor.text(error.fix) if error.fix else None,
                    error.code,
                )
            )
        except Exception as error:
            message = self.redactor.text(str(error).splitlines()[0] if str(error) else "")
            return error_response(
                ToolError("error", f"{type(error).__name__}: {message}".rstrip(": "))
            )

    # -- build --------------------------------------------------------------

    def _check_server_configuration(self, request: Mapping[str, Any]) -> None:
        """Refuse requests that need launch-time configuration the server lacks."""
        from cellulose_forge.limitations import POLARIZABLE_SCOPES  # noqa: PLC0415

        force_field = request.get("force_field")
        scope = POLARIZABLE_SCOPES.get(str(force_field))
        if scope is not None:
            if request.get("polymer", "cellulose") not in scope.polymers:
                choices = ", ".join(sorted(scope.polymers))
                raise ToolError(
                    "refused",
                    f"{force_field} currently supports only: {choices}",
                    code="CF_POLARIZABLE_SCOPE",
                )
            if request.get("shape") not in scope.shapes:
                choices = ", ".join(sorted(scope.shapes))
                raise ToolError(
                    "refused",
                    f"{force_field} agent builds support only these shapes: {choices}",
                    code="CF_POLARIZABLE_SCOPE",
                )
            boundary = request.get("chain_boundary")
            if boundary is not None and boundary not in scope.chain_boundaries:
                choices = ", ".join(sorted(scope.chain_boundaries))
                raise ToolError(
                    "refused",
                    f"{force_field} periodic-chain output is construction-only and is not "
                    "exposed through MCP",
                    f"use chain_boundary={choices}",
                    "CF_CHAIN_BOUNDARY_SCOPE",
                )
            requested_engines = set(request.get("engines", []))
            unsupported_engines = requested_engines.difference(scope.engines)
            if unsupported_engines:
                choices = ", ".join(sorted(scope.engines))
                raise ToolError(
                    "refused",
                    f"{force_field} MCP builds support only these engines: {choices}",
                    code="CF_ENGINE_FORCE_FIELD_MISMATCH",
                )
        if (
            force_field == "charmm36"
            and "namd" in request.get("engines", [])
            and self.config.charmm_parameter_file is None
        ):
            raise ToolError(
                "refused",
                "NAMD output needs the canonical CHARMM carbohydrate parameter file",
                "restart the MCP server with --charmm-parameter-file",
            )
        if force_field == "charmm-drude" and self.config.drude_toppar_directory is None:
            raise ToolError(
                "refused",
                "CHARMM Drude output needs the pinned 2023 toppar streams",
                "restart the MCP server with --drude-toppar-directory",
            )
        if force_field == "amoeba" and self.config.amoeba_source_directory is None:
            raise ToolError(
                "refused",
                "AMOEBA output needs the audited parameter source directory",
                "restart the MCP server with --amoeba-source-directory",
            )

    def _cli_arguments(self, request: Mapping[str, Any], output: Path) -> list[str]:
        """The builder flags for this request, from the shared request-to-flag mapping."""
        # Imported inside the method: the service module imports this one.
        from cellulose_forge.service import cli_arguments  # noqa: PLC0415

        return cli_arguments(request, output, self.config)

    def _reservation_alive(self, reservation: Mapping[str, Any]) -> bool:
        """Whether the server process that reserved an output may still be building."""
        pid = reservation.get("pid")
        same_host = reservation.get("host") == socket.gethostname()
        if same_host and isinstance(pid, int) and sys.platform != "win32":
            if pid == os.getpid():
                return True
            try:
                os.kill(pid, 0)  # signal 0 probes existence; never sent on Windows
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            recorded = reservation.get("process_identity")
            current = process_identity(pid)
            if isinstance(recorded, str) and current is not None:
                return recorded == current
            return True
        # Never reclaim a reservation merely because it is old. On Windows or
        # another host sharing the workspace we cannot prove that its owner is
        # dead; treating it as live is safer than allowing two writers.
        return True

    def _rollback(self, relative_output: str, staging: str | None, replaced: str | None) -> None:
        """Remove this reservation's staging output and restore its predecessor."""
        output = self.workspace.root / relative_output
        if staging is not None:
            staged = self.workspace.root / staging
            if staged.is_dir() and not staged.is_symlink():
                shutil.rmtree(staged)
        if replaced is not None:
            previous = self.workspace.root / replaced
            if previous.is_dir() and not output.exists():
                previous.rename(output)

    def _recover_stale_reservations(self, state: dict[str, dict[str, dict[str, Any]]]) -> None:
        """Undo and persist reservations left by a server that died mid-build (lock held)."""
        stale = [
            relative_output
            for relative_output, reservation in sorted(state["reservations"].items())
            if not self._reservation_alive(reservation)
        ]
        for relative_output in stale:
            reservation = state["reservations"].pop(relative_output)
            self._rollback(relative_output, reservation.get("staging"), reservation.get("replaced"))
        if stale:
            self.workspace.write_state(state)

    def _reserve(
        self, request: Mapping[str, Any], requested_output: str | None, *, overwrite: bool
    ) -> tuple[str, Path, Path, str]:
        """Claim an output directory for one build (short critical section)."""
        workspace = self.workspace
        with workspace.locked():
            state = workspace.read_state()
            self._recover_stale_reservations(state)
            builds, reservations = state["builds"], state["reservations"]
            build_id = allocate_build_id(request, requested_output, builds)
            output = workspace.resolve_output(
                f"{DEFAULT_BUILD_ROOT}/{build_id}" if requested_output is None else requested_output
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            relative_output = workspace.relative(output)
            if relative_output in reservations:
                raise ToolError(
                    "refused",
                    f"output {relative_output} is being built by another request",
                    "wait, or use the documented --release-reservation recovery command",
                )
            owner = _owner(builds, relative_output)
            if output.exists() or output.is_symlink():
                if owner is None:
                    raise ToolError(
                        "refused",
                        f"output {relative_output} exists and was not created by this server",
                        "choose another output",
                    )
                if not overwrite:
                    raise ToolError(
                        "refused",
                        f"output {relative_output} already holds {owner}",
                        "use check_build, or pass overwrite=true",
                    )
            replaced: str | None = None
            if output.exists():
                workspace.trash.mkdir(parents=True, exist_ok=True)
                target = workspace.trash / f"{owner}_{uuid.uuid4().hex[:8]}"
                output.rename(target)
                replaced = workspace.relative(target)
            token = uuid.uuid4().hex
            staging = workspace.staging / token
            reservations[relative_output] = {
                "build_id": build_id,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "process_identity": process_identity(os.getpid()),
                "replaced": replaced,
                "staging": workspace.relative(staging),
                "token": token,
            }
            workspace.write_state(state)
        return build_id, output, staging, token

    def _release(self, relative_output: str, token: str, entry: Mapping[str, Any] | None) -> None:
        """Commit a finished build, or roll back a failed one, and drop its reservation."""
        workspace = self.workspace
        with workspace.locked():
            state = workspace.read_state()
            reservation = state["reservations"].get(relative_output)
            if reservation is None or reservation.get("token") != token:
                staged = workspace.staging / token
                if staged.is_dir() and not staged.is_symlink():
                    shutil.rmtree(staged)
                raise ToolError(
                    "failed",
                    "the build no longer owns its workspace reservation",
                    "run the build again",
                )
            replaced = reservation.get("replaced")
            staging = reservation.get("staging")
            try:
                if entry is None:
                    self._rollback(relative_output, staging, replaced)
                else:
                    # Re-resolve while holding the lock to catch a swapped
                    # symlink or changed parent immediately before commit.
                    output = workspace.resolve_output(relative_output)
                    staged = workspace.root / str(staging)
                    if output.exists() or output.is_symlink() or not staged.is_dir():
                        raise ToolError(
                            "failed",
                            "the reserved output changed before the build could be committed",
                            "choose another output and rebuild",
                        )
                    staged.rename(output)
                    owner = _owner(state["builds"], relative_output)
                    if owner is not None:
                        del state["builds"][owner]
                    state["builds"][str(entry["build_id"])] = {
                        key: value for key, value in entry.items() if key != "build_id"
                    }
                    if replaced is not None and (workspace.root / replaced).is_dir():
                        # The new build is already committed. Failure to remove
                        # old trash must not roll it back or strand the registry.
                        try:
                            shutil.rmtree(workspace.root / replaced)
                        except OSError:
                            pass
            except BaseException:
                # Best-effort rollback must also persist removal of the failed
                # reservation, otherwise a live server can block the path forever.
                self._rollback(relative_output, staging, replaced)
                state["reservations"].pop(relative_output, None)
                workspace.write_state(state)
                raise
            state["reservations"].pop(relative_output, None)
            workspace.write_state(state)

    def release_reservation(self, requested_output: str) -> None:
        """Administratively recover one unverifiable crashed reservation."""
        workspace = self.workspace
        with workspace.locked():
            output = workspace.resolve_output(requested_output)
            relative_output = workspace.relative(output)
            state = workspace.read_state()
            reservation = state["reservations"].pop(relative_output, None)
            if reservation is None:
                raise ToolError("refused", f"output {relative_output} is not reserved")
            self._rollback(relative_output, reservation.get("staging"), reservation.get("replaced"))
            workspace.write_state(state)

    def build(self, arguments: dict[str, Any]) -> ToolResponse:
        """Run one validated build and return a compact summary."""
        detail = arguments.get("detail", "summary")
        overwrite = bool(arguments.get("overwrite", False))
        request = normalize_build_request(arguments)
        # Direct callers bypass ``call``; the ceilings still apply to them.
        _check_limits(request)
        # Defence in depth behind the schema: no list value may introduce
        # another command-line flag. Checked before any output is reserved.
        for key, value in request.items():
            if isinstance(value, list) and any(
                isinstance(item, str) and item.startswith("-") for item in value
            ):
                raise ToolError("refused", f"{key} is not valid")
        requested_output = arguments.get("output")
        workspace = self.workspace
        self._check_server_configuration(request)
        build_id, output, staging, token = self._reserve(
            request, requested_output, overwrite=overwrite
        )
        relative_output = workspace.relative(output)
        staged_log = workspace.logs / f"{build_id}.{token[:8]}.log"
        try:
            result = self.runner(
                self._cli_arguments(request, staging),
                workspace.root,
                self.config.build_timeout_seconds,
            )
            staged_log.write_text(
                "\n".join(
                    (
                        f"exit status: {result.returncode}"
                        + (" (timed out)" if result.timed_out else ""),
                        "--- stdout ---",
                        result.stdout,
                        "--- stderr ---",
                        result.stderr,
                    )
                ),
                encoding="utf-8",
            )
            # Logs remain reservation-specific permanently. A stale or failed
            # builder can therefore never overwrite the committed build's log.
            log = workspace.relative(staged_log)
            if result.returncode != 0 or result.timed_out or find_report(staging) is None:
                raise self._build_failure(result, workspace.relative(staged_log))
            # Read the staged report before commit, so a later overwrite cannot
            # change the successful response being assembled.
            report = load_report(staging)
            self._release(
                relative_output,
                token,
                {
                    "build_id": build_id,
                    "cellulose_forge_version": __version__,
                    "digest": _digest(request, requested_output),
                    "log": log,
                    "output": relative_output,
                    "request": request,
                },
            )
        except BaseException:
            try:
                self._release(relative_output, token, None)
            except ToolError as release_error:
                if "no longer owns" not in release_error.message:
                    raise
            raise
        stderr = result.stderr
        summary = self._build_summary(
            build_id, output, report, request=request, stderr=stderr, log=log, detail=detail
        )
        engines = "+".join(summary["engines"]) or "coordinates"
        text = (
            f"ok {build_id}: {summary['polymer']} {summary['allomorph']} {summary['shape']}, "
            f"{summary['atoms']} atoms, {engines} -> {summary['output']}"
        )
        return ToolResponse(summary, text)

    def _build_failure(self, result: RunResult, log: str) -> ToolError:
        if result.timed_out:
            return ToolError(
                "failed",
                f"build exceeded the {self.config.build_timeout_seconds:g} s server timeout",
                f"see {log}",
            )
        refusal = _cli_refusal(result.stderr) if result.returncode == 2 else None  # noqa: PLR2004
        if refusal is not None:
            code, refusal = parse_coded_refusal(refusal)
            message, fix = _split_fix(self.redactor.text(refusal))
            return ToolError("refused", message, fix, code)
        exception = _exception_line(result.stderr)
        if exception is not None:
            message, fix = _split_fix(self.redactor.text(exception))
            return ToolError("failed", message, fix or f"see {log}")
        if result.returncode == 0:
            return ToolError("failed", "build finished without a build report", f"see {log}")
        diagnostic = _tail(self.redactor.text(result.stderr or result.stdout), 160)
        return ToolError(
            "failed",
            f"build exited with status {result.returncode}: {diagnostic}".rstrip(": "),
            f"see {log}",
        )

    def _build_summary(  # noqa: PLR0913
        self,
        build_id: str,
        output: Path,
        report: Mapping[str, Any],
        *,
        request: Mapping[str, Any],
        stderr: str,
        log: str,
        detail: str,
    ) -> dict[str, Any]:
        artifacts = report_artifacts(report)
        summary: dict[str, Any] = {
            "status": "ok",
            "build_id": build_id,
            "output": self.workspace.relative(output),
            "polymer": str(report.get("polymer", request.get("polymer", "cellulose"))),
            "allomorph": str(report.get("allomorph", request.get("allomorph"))),
            "shape": str(report.get("shape", request.get("shape"))),
            "atoms": report_atom_count(report),
            "box": build_box(output, artifacts),
            "engines": report_engines(report),
            "warnings": _warnings(stderr, self.redactor),
            "artifacts": sorted(set(artifacts.values())),
        }
        from cellulose_forge.limitations import limitation_codes  # noqa: PLC0415

        # Codes only: the agent can expand them with list_capabilities limits=true.
        limits = limitation_codes(
            force_field=str(request.get("force_field", "none")),
            polymer=summary["polymer"],
            shape=summary["shape"],
            engines=summary["engines"],
        )
        if limits:
            summary["limits"] = limits
        if detail == "full":
            report_name = find_report(output)
            summary.update(
                {
                    "force_field": self.redactor.value(_force_field_label(report)),
                    "chain_boundary": report.get("chain_boundary"),
                    "chains": report.get("chain_count"),
                    "degree_polymerization": report.get("degree_polymerization"),
                    "validation": _validation_statuses(report),
                    "artifact_roles": dict(sorted(artifacts.items())),
                    "report": report_name.name if report_name else None,
                    "log": log,
                }
            )
        return summary

    # -- list_capabilities --------------------------------------------------

    def _limitations(self, filters: Mapping[str, Any]) -> ToolResponse:
        """Declared limits: the general ones, or those specific to a filter."""
        from cellulose_forge.limitations import LIMITATIONS, limitations_for  # noqa: PLC0415

        force_field = filters.get("force_field")
        polymer = filters.get("polymer")
        if force_field is not None and polymer is None:
            polymer = "cellulose"
        shape = filters.get("shape")
        engine = filters.get("engine")
        if force_field is None and polymer is None and shape is None and engine is None:
            limits = tuple(
                limit for limit in LIMITATIONS if limit.general and limit.applies(audience="mcp")
            )
            hint = "add polymer, force_field, shape or engine for specific limits"
        else:
            limits = tuple(
                limit
                for limit in limitations_for(
                    force_field=force_field,
                    polymer=polymer,
                    shape=shape,
                    engine=engine,
                    audience="mcp",
                )
                if limit.force_fields or limit.polymers or limit.shapes or limit.engines
                if shape is not None or not limit.shapes
                if force_field is not None or not limit.force_fields
                if polymer is not None or force_field is not None or not limit.polymers
                if engine is not None or not limit.engines
            )
            hint = "general limits: call limits=true without a filter"
        structured = {
            "status": "ok",
            "limits": [{"code": limit.code, "summary": limit.summary} for limit in limits],
            "hint": hint,
        }
        return ToolResponse(structured, f"ok: {len(limits)} limitation(s)")

    def list_capabilities(self, arguments: dict[str, Any]) -> ToolResponse:
        """Return matching capability rows, or declared limits with ``limits=true``."""
        if arguments.get("limits", False):
            return self._limitations(arguments)
        return self._capability_rows(arguments)

    def _capability_rows(self, arguments: dict[str, Any]) -> ToolResponse:
        """Return only the capability rows that match the filters."""
        return capability_rows(arguments)

    # -- check_build --------------------------------------------------------

    def _lookup(self, build_id: str) -> tuple[dict[str, Any], Path]:
        state = self.workspace.read_state()
        entry = state["builds"].get(build_id)
        if entry is None:
            raise ToolError("refused", f"unknown build_id {build_id}", "run build first")
        relative_output = str(entry.get("output", ""))
        if relative_output in state["reservations"]:
            with self.workspace.locked():
                state = self.workspace.read_state()
                self._recover_stale_reservations(state)
        if relative_output in state["reservations"]:
            raise ToolError(
                "refused",
                f"{build_id} is being rebuilt",
                "wait, then call check_build again",
            )
        output = self.workspace.resolve_output(relative_output)
        return entry, output

    def check_build(self, arguments: dict[str, Any]) -> ToolResponse:
        """Report missing artifacts and report inconsistencies only."""
        build_id = arguments["build_id"]
        entry, output = self._lookup(build_id)
        full = arguments.get("detail", "summary") == "full"
        problems: list[str] = []
        checks: dict[str, Any] = {}
        report: dict[str, Any] | None = None
        if not output.is_dir():
            problems.append("output directory is missing")
        else:
            try:
                report = load_report(output)
            except ToolError as error:
                problems.append(error.message)
        if report is not None:
            artifacts = report_artifacts(report)
            missing = sorted(name for name in artifacts.values() if not (output / name).exists())
            problems.extend(f"missing artifact {name}" for name in missing)
            request = entry.get("request", {})
            engines = report_engines(report)
            if sorted(engines) != sorted(request.get("engines", [])):
                problems.append("report engines differ from the request")
            for engine in engines:
                prefix = _ENGINE_ARTIFACT_PREFIXES.get(engine)
                if prefix and not any(role.startswith(prefix) for role in artifacts):
                    problems.append(f"no {engine} artifacts recorded")
            problems.extend(
                f"report {key} differs from the request"
                for key in ("allomorph", "shape")
                if key in report and report[key] != request.get(key)
            )
            if report_atom_count(report) is None:
                problems.append("report has no atom count")
            if full:
                counted = _count_atoms(output, artifacts)
                checks["atoms_in_report"] = report_atom_count(report)
                checks["atoms_in_coordinates"] = counted
                if counted is not None and counted != report_atom_count(report):
                    problems.append("coordinate atom count differs from the report")
                version = report.get("cellulose_forge_version", report.get("version"))
                checks["built_with"] = version
                checks["server_version"] = __version__
                checks["artifacts_checked"] = len(artifacts)
                checks["validation"] = _validation_statuses(report)
                failed = [name for name, status in checks["validation"].items() if not status]
                problems.extend(f"{name} did not pass" for name in failed)
        structured: dict[str, Any] = {
            "status": "ok" if not problems else "problems",
            "build_id": build_id,
        }
        if problems:
            structured["problems"] = problems
        if full:
            structured["checks"] = self.redactor.value(checks)
        text = f"{structured['status']} {build_id}" + (
            f": {len(problems)} problem(s)" if problems else ""
        )
        return ToolResponse(structured, text, is_error=False)

    # -- doctor -------------------------------------------------------------

    def doctor(self, arguments: dict[str, Any]) -> ToolResponse:
        """Report only the components that are missing for the requested route."""
        names = _doctor_names(arguments.get("engine"), arguments.get("force_field"))
        checks = self._run_checks()
        selected = [check for check in checks if names is None or check["name"] in names]
        missing = [check for check in selected if not check["ok"]]
        full = arguments.get("detail", "summary") == "full"
        structured: dict[str, Any] = {
            "status": "ok" if not missing else "missing",
            "checked": len(selected),
        }
        if missing:
            structured["missing"] = [
                {
                    key: value
                    for key, value in (
                        ("name", check["name"]),
                        ("needed_for", check["required_for"]),
                        ("fix", check["fix"]),
                    )
                    if value
                }
                for check in missing
            ]
        if full:
            structured["checks"] = [
                {"name": check["name"], "ok": check["ok"], "detail": check["detail"]}
                for check in selected
            ]
        structured = self.redactor.value(structured)
        text = (
            f"all OK ({len(selected)} checks)"
            if not missing
            else "missing: " + ", ".join(item["name"] for item in structured["missing"])
        )
        return ToolResponse(structured, text)

    def _run_checks(self) -> list[dict[str, Any]]:
        from cellulose_forge.doctor import run_diagnostics  # noqa: PLC0415

        config = self.config
        diagnostics = self.diagnostics or run_diagnostics
        checks = [
            {
                "name": check.name,
                "required_for": check.required_for,
                "ok": check.ok,
                "detail": check.detail,
                "fix": check.fix,
            }
            for check in diagnostics(
                tleap_executable=config.tleap_executable,
                parmed_python=config.parmed_python,
                openmm_python=config.openmm_python,
                lammps_executable=config.lammps_executable,
            )
        ]
        checks.extend(self._adapter_checks())
        return checks

    def _adapter_checks(self) -> list[dict[str, Any]]:
        """Checks for routes the CLI doctor does not cover (NAMD, OpenFF)."""
        from cellulose_forge.namd import validate_charmm_parameter_file  # noqa: PLC0415

        config = self.config
        namd = shutil.which(config.namd_executable)
        checks: list[dict[str, Any]] = [
            {
                "name": "namd",
                "required_for": "running --md-engine namd output",
                "ok": namd is not None,
                "detail": f"found at {namd}" if namd else f"'{config.namd_executable}' not on PATH",
                "fix": None if namd else "install NAMD 3 or set --namd-executable",
            }
        ]
        parameter_ok = False
        parameter_detail = "not configured"
        if config.charmm_parameter_file is not None:
            try:
                validate_charmm_parameter_file(config.charmm_parameter_file)
                parameter_ok, parameter_detail = True, "canonical February 2026 file"
            except ValueError as error:
                parameter_detail = str(error).split("(", 1)[0].strip()
        checks.append(
            {
                "name": "charmm_parameter_file",
                "required_for": "--md-engine namd builds",
                "ok": parameter_ok,
                "detail": parameter_detail,
                "fix": None
                if parameter_ok
                else "restart the MCP server with --charmm-parameter-file par_all36_carb.prm",
            }
        )
        openff = all(_importable(name) for name in ("openff.toolkit", "openff.interchange"))
        checks.append(
            {
                "name": "openff",
                "required_for": "--force-field openff builds",
                "ok": openff,
                "detail": "importable" if openff else "openff-toolkit/interchange not importable",
                "fix": None if openff else "conda env create -f environment-openff.yml",
            }
        )
        return checks

    # -- explain_provenance -------------------------------------------------

    def explain_provenance(self, arguments: dict[str, Any]) -> ToolResponse:
        """Return exactly one provenance topic of one build."""
        build_id = arguments["build_id"]
        topic = arguments["topic"]
        _entry, output = self._lookup(build_id)
        report = load_report(output)
        full = arguments.get("detail", "summary") == "full"
        extractor = _PROVENANCE[topic]
        content = _compact(extractor(report), depth=2 if full else 1)
        structured = {
            "status": "ok",
            "build_id": build_id,
            "topic": topic,
            "provenance": self.redactor.value(content),
        }
        return ToolResponse(structured, f"ok {build_id}: {topic}")


# ---------------------------------------------------------------------------
# Report views shared by build, check_build and explain_provenance
# ---------------------------------------------------------------------------


def _force_field_label(report: Mapping[str, Any]) -> Any:
    value = report.get("force_field")
    if isinstance(value, Mapping):
        return {key: value[key] for key in ("file", "version") if key in value}
    return value


def _validation_statuses(report: Mapping[str, Any]) -> dict[str, bool]:
    """name -> passed, for every report section that states a pass/fail outcome."""
    statuses: dict[str, bool] = {}
    for key, value in sorted(report.items()):
        if not isinstance(value, Mapping):
            continue
        if isinstance(value.get("passed"), bool):
            statuses[key] = bool(value["passed"])
        elif value.get("status") in {"passed", "failed"}:
            statuses[key] = value["status"] == "passed"
    return statuses


def _count_atoms(directory: Path, artifacts: Mapping[str, str]) -> int | None:
    gro = artifacts.get("gromacs_coordinates")
    if gro and (directory / gro).is_file():
        with (directory / gro).open(encoding="utf-8") as handle:
            handle.readline()
            try:
                return int(handle.readline().strip())
            except ValueError:
                return None
    pdb = artifacts.get("coordinates")
    if pdb and pdb.endswith(".pdb") and (directory / pdb).is_file():
        with (directory / pdb).open(encoding="utf-8", errors="replace") as handle:
            return sum(1 for line in handle if line.startswith(("ATOM", "HETATM")))
    return None


_SCALAR = str | int | float | bool
_MAXIMUM_LIST_ITEMS = 6
_MAXIMUM_STRING_CHARACTERS = 160
_MAXIMUM_KEYS = 12
_BULKY_KEYS = frozenset({"chain_mapping", "geometry_annotations", "substituent_order"})


def _is_scalar_list(value: Any) -> bool:
    return isinstance(value, list | tuple) and all(
        item is None or isinstance(item, _SCALAR) for item in value
    )


def _compact(value: Any, depth: int) -> Any:  # noqa: PLR0911
    """Keep scalars and short scalar lists; descend into mappings up to ``depth``.

    Lists of mappings become an entry count unless depth remains, so long
    per-chain tables never reach the client.
    """
    if value is None or isinstance(value, _SCALAR):
        if isinstance(value, str) and len(value) > _MAXIMUM_STRING_CHARACTERS:
            return value[: _MAXIMUM_STRING_CHARACTERS - 3] + "..."
        if isinstance(value, float):
            return round(value, 6)
        return value
    if _is_scalar_list(value):
        items = [_compact(item, 0) for item in value[:_MAXIMUM_LIST_ITEMS]]
        extra = len(value) - _MAXIMUM_LIST_ITEMS
        return items + ([f"+{extra} more"] if extra > 0 else [])
    if isinstance(value, list | tuple):
        if depth <= 0:
            return f"{len(value)} entries"
        return [_compact(item, depth - 1) for item in value[:_MAXIMUM_LIST_ITEMS]]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if key in _BULKY_KEYS:
                continue
            if (
                depth <= 0
                and isinstance(item, Mapping | list | tuple)
                and not _is_scalar_list(item)
            ):
                continue
            result[str(key)] = _compact(item, depth - 1)
            if len(result) == _MAXIMUM_KEYS:
                break
        return result
    return str(value)


def _pick(report: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {key: report[key] for key in keys if key in report and report[key] is not None}


def _crystal_source(report: Mapping[str, Any]) -> dict[str, Any]:
    picked = _pick(report, ("polymer", "allomorph", "residue_name", "o6_conformation"))
    picked.setdefault("polymer", "cellulose")
    source = report.get("crystallographic_source")
    if isinstance(source, Mapping):
        picked.update({key: value for key, value in source.items() if value is not None})
        return picked
    try:
        from cellulose_forge import cli  # noqa: PLC0415
        from cellulose_forge.crystallography import load_allomorph  # noqa: PLC0415

        polymer = str(picked["polymer"])
        names = {
            "cellulose": cli._CELLULOSE_ALLOMORPHS,
            "chitin": cli._CHITIN_ALLOMORPHS,
            "mannan": cli._MANNAN_ALLOMORPHS,
        }[polymer]
        definition = load_allomorph(names[str(report.get("allomorph"))], polymer=polymer)
    except (KeyError, ValueError, FileNotFoundError):
        return picked
    picked.update(
        {
            "space_group": definition.space_group,
            "citation": definition.citation,
            "doi": definition.doi,
            "temperature_k": definition.temperature_k,
        }
    )
    return {key: value for key, value in picked.items() if value is not None}


def _force_field(report: Mapping[str, Any]) -> dict[str, Any]:
    picked = _pick(
        report,
        (
            "force_field",
            "charmm36_release",
            "reference_force_field",
            "topology_source",
            "status",
            "experimental",
            "validation_scope",
            "charge_method",
            "dispersion_correction",
            "parameters",
        ),
    )
    if isinstance(picked.get("reference_force_field"), str):
        picked["reference_force_field"] = PurePosixPath(picked["reference_force_field"]).name
    return picked


def _engine(report: Mapping[str, Any]) -> dict[str, Any]:
    extra = {"engine_validation", "dispersion_correction"}
    picked: dict[str, Any] = {"engines": report_engines(report)}
    picked.update(
        {
            key: value
            for key, value in sorted(report.items())
            if (key.endswith("_validation") and key != "chirality_validation") or key in extra
        }
    )
    return picked


def _restraints(report: Mapping[str, Any]) -> dict[str, Any]:
    restraints = report.get("position_restraints")
    if not isinstance(restraints, Mapping):
        return {"restraints": "none"}
    return dict(restraints)


def _software(report: Mapping[str, Any]) -> dict[str, Any]:
    picked: dict[str, Any] = {
        "cellulose_forge": report.get("cellulose_forge_version", report.get("version")),
    }

    def visit(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(f"{prefix}.{key}" if prefix else str(key), item)
        elif isinstance(value, str | int | float) and any(
            token in prefix.rsplit(".", 1)[-1] for token in ("version", "release", "sha256")
        ):
            picked[prefix] = value

    for key, item in report.items():
        if key not in {"cellulose_forge_version", "version"}:
            visit(key, item)
    return {key: value for key, value in picked.items() if value is not None}


_PROVENANCE: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "crystal_source": _crystal_source,
    "force_field": _force_field,
    "engine": _engine,
    "restraints": _restraints,
    "software": _software,
}


def _importable(module: str) -> bool:
    """Whether a dotted module is importable, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _doctor_names(engine: str | None, force_field: str | None) -> set[str] | None:
    if engine is None and force_field is None:
        return None
    names = {"python", "numpy", "cellulose-forge"}
    names |= {
        "glycam": {"tleap", "parmed"},
        "charmm36": {"charmm36"},
        "openff": {"openff"},
    }.get(force_field or "", set())
    names |= {
        "gromacs": {"gmx"},
        "openmm": {"openmm"},
        "lammps": {"openmm", "lammps"},
        "amber": {"tleap", "parmed"},
        "namd": {"namd", "charmm_parameter_file", "charmm36"},
    }.get(engine or "", set())
    return names
