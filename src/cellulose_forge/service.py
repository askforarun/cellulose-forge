"""Adapter-neutral build-request services shared by the MCP server and web GUI.

Every adapter answers the same two questions before anything is built: *what is
the equivalent command line?* and *is this request complete enough to build?*
Both answers live here so no adapter keeps a second copy of the flag mapping or
of the review payload.

Nothing in this module builds a structure, writes a file, creates a workspace or
runs a shell. :func:`cli_arguments` is the one place that maps a request onto
``cellulose-forge build`` flags; the MCP build path and the display-only
:func:`cli_preview` both call it. The preview replaces the server-owned output
location and every launch-time parameter source or interpreter with a documented
placeholder, so it never discloses the local launch configuration.
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

from cellulose_forge.limitations import limitations_for_request
from cellulose_forge.mcp_server import schemas
from cellulose_forge.mcp_server.core import (
    ServerConfig,
    normalize_build_request,
    preflight_build_request,
    validate_build_request,
)
from cellulose_forge.request_model import missing_requirements

# The console script and subcommand a preview reproduces.
CLI_PROGRAM = "cellulose-forge"
CLI_SUBCOMMAND = "build"

# Fields the local server owns; a form never supplies them.
SERVER_OWNED_BUILD_FIELDS = frozenset({"output", "overwrite", "detail"})

# Documented stand-ins for everything a display-only command line must not
# disclose: the server-owned output location, and the launch-time parameter
# sources and interpreters. Each token is explained in ``PLACEHOLDER_NOTES``.
OUTPUT_PLACEHOLDER = "<output-directory>"
CHARMM_PARAMETER_PLACEHOLDER = "<charmm-parameter-file>"
CHARMM_DIRECTORY_PLACEHOLDER = "<charmm36-force-field-directory>"
DRUDE_TOPPAR_PLACEHOLDER = "<drude-2023-toppar-directory>"
AMOEBA_SOURCE_PLACEHOLDER = "<amoeba-parameter-source-directory>"
TLEAP_PLACEHOLDER = "<tleap-executable>"
PARMED_PYTHON_PLACEHOLDER = "<parmed-python>"
OPENMM_PYTHON_PLACEHOLDER = "<openmm-python>"

PLACEHOLDER_NOTES: Mapping[str, str] = {
    OUTPUT_PLACEHOLDER: (
        "the build writes into a directory chosen by CelluloseForge; pass your own path here"
    ),
    CHARMM_PARAMETER_PLACEHOLDER: (
        "the canonical CHARMM carbohydrate parameter file, set when CelluloseForge is started"
    ),
    CHARMM_DIRECTORY_PLACEHOLDER: (
        "the CHARMM36 GROMACS force-field directory, set when CelluloseForge is started"
    ),
    DRUDE_TOPPAR_PLACEHOLDER: (
        "the pinned CHARMM Drude 2023 toppar directory, set when CelluloseForge is started"
    ),
    AMOEBA_SOURCE_PLACEHOLDER: (
        "the audited AMOEBA parameter source directory, set when CelluloseForge is started"
    ),
    TLEAP_PLACEHOLDER: "the tleap executable used for GLYCAM reference generation",
    PARMED_PYTHON_PLACEHOLDER: (
        "an optional Python interpreter that can import ParmEd; omit it to use the default"
    ),
    OPENMM_PYTHON_PLACEHOLDER: (
        "an optional Python interpreter that can import OpenMM; omit it to use the default"
    ),
}

# The launch configuration a preview shows. Values are placeholders, so the
# preview is the same on every machine and discloses no local location. It is
# never used to run anything.
PREVIEW_CONFIG = ServerConfig(
    workspace=Path(OUTPUT_PLACEHOLDER),
    charmm_parameter_file=Path(CHARMM_PARAMETER_PLACEHOLDER),
    charmm_force_field_directory=Path(CHARMM_DIRECTORY_PLACEHOLDER),
    drude_toppar_directory=Path(DRUDE_TOPPAR_PLACEHOLDER),
    amoeba_source_directory=Path(AMOEBA_SOURCE_PLACEHOLDER),
    tleap_executable=TLEAP_PLACEHOLDER,
    parmed_python=PARMED_PYTHON_PLACEHOLDER,
    openmm_python=OPENMM_PYTHON_PLACEHOLDER,
)


def cli_arguments(request: Mapping[str, Any], output: PurePath, config: ServerConfig) -> list[str]:
    """The ``cellulose-forge build`` flags for one normalized request.

    This is the single request-to-flag mapping. The arguments are returned as a
    list that is passed to the builder without a shell; request values are never
    interpolated into a command string.
    """
    arguments: list[str] = []
    for key, value in request.items():
        if key == "engines":
            for engine in value:
                arguments.extend(("--md-engine", str(engine)))
            continue
        flag = "--" + key.replace("_", "-")
        # The CLI reads fibril row counts as one comma-separated value.
        items = [",".join(str(item) for item in value)] if key == "fibril_profile" else value
        if isinstance(items, list):
            arguments.extend((flag, *(str(item) for item in items)))
        else:
            arguments.extend((flag, str(value)))
    engines = request.get("engines", [])
    force_field = request.get("force_field")
    if "namd" in engines and config.charmm_parameter_file is not None:
        arguments.extend(("--charmm-parameter-file", str(config.charmm_parameter_file)))
    if force_field == "charmm36" and config.charmm_force_field_directory is not None:
        arguments.extend(
            ("--charmm-force-field-directory", str(config.charmm_force_field_directory))
        )
    if force_field == "charmm-drude" and config.drude_toppar_directory is not None:
        arguments.extend(("--drude-toppar-directory", str(config.drude_toppar_directory)))
    if force_field == "amoeba" and config.amoeba_source_directory is not None:
        arguments.extend(("--amoeba-source-directory", str(config.amoeba_source_directory)))
    if force_field == "glycam":
        arguments.extend(("--tleap-executable", config.tleap_executable))
        if config.parmed_python:
            arguments.extend(("--parmed-python", config.parmed_python))
    if config.openmm_python and {"openmm", "lammps"} & set(engines):
        arguments.extend(("--openmm-python", config.openmm_python))
    target = output / "structure.pdb" if force_field == "none" else output
    arguments.extend(("--output", str(target)))
    return arguments


@dataclass(frozen=True)
class CliPreview:
    """A display-only command line: the argument array and its shell spelling."""

    arguments: tuple[str, ...]
    display: str
    placeholders: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready form for an adapter response."""
        return {
            "arguments": list(self.arguments),
            "display": self.display,
            "placeholders": [{"token": token, "note": note} for token, note in self.placeholders],
        }


def cli_preview(request: Mapping[str, Any]) -> CliPreview:
    """The equivalent command line for a request, for display only.

    The result depends on the request alone: the real output location and every
    launch-time parameter source and interpreter are replaced by the documented
    placeholders of :data:`PLACEHOLDER_NOTES`, so the same request previews
    identically on every machine. Optional interpreters appear as placeholders
    even when a local launch configuration leaves them unset; a user resolving
    the command removes the ones they do not need.

    The ``display`` string is shell-quoted with :func:`shlex.join` for reading
    and copying. Nothing here runs a shell: the array is the authoritative form.
    """
    normalized = normalize_build_request(request)
    arguments = [
        CLI_PROGRAM,
        CLI_SUBCOMMAND,
        *cli_arguments(normalized, PurePath(OUTPUT_PLACEHOLDER), PREVIEW_CONFIG),
    ]
    used = tuple(
        (token, note)
        for token, note in PLACEHOLDER_NOTES.items()
        if any(token in argument for argument in arguments)
    )
    return CliPreview(tuple(arguments), shlex.join(arguments), used)


def web_build_schema() -> dict[str, Any]:
    """The shared build schema without the fields the local server owns."""
    return {
        **schemas.BUILD_SCHEMA,
        "properties": {
            name: specification
            for name, specification in schemas.BUILD_SCHEMA["properties"].items()
            if name not in SERVER_OWNED_BUILD_FIELDS
        },
        "required": [
            name
            for name in schemas.BUILD_SCHEMA.get("required", ())
            if name not in SERVER_OWNED_BUILD_FIELDS
        ],
    }


def review_build_request(
    arguments: Mapping[str, Any],
    *,
    schema: Mapping[str, Any] | None = None,
    refuse_ignored_fields: bool = True,
) -> dict[str, Any]:
    """Review a request without constructing anything.

    The payload holds the normalized request, the requirements it has not met
    yet with their stable keys and questions, the registry limitations that
    apply to it, and the equivalent command line once the request is complete
    enough to build. ``status`` is ``ok`` for a complete request and
    ``incomplete`` while a requirement is unmet; ``cli`` is ``None`` until then.

    Refusals are raised as
    :class:`~cellulose_forge.mcp_server.core.ToolError` by the shared
    validators, carrying the builder's own code; the caller maps them onto its
    own error envelope. ``schema`` defaults to :func:`web_build_schema`, which
    refuses the fields the local server owns. ``refuse_ignored_fields`` keeps
    the stricter interactive-form policy: a value the builder would silently
    drop is refused rather than shown as part of an accepted request.

    No structure is built, no workspace is created and no file is written.
    Launch-configuration readiness is deliberately not reported here: it is not
    a property of the request and is answered by the environment check.
    """
    cleaned = validate_build_request(arguments, web_build_schema() if schema is None else schema)
    normalized = preflight_build_request(cleaned, refuse_ignored_fields=refuse_ignored_fields)
    requirements = missing_requirements(normalized)
    shape = normalized.get("shape")
    limitations = limitations_for_request(
        force_field=str(normalized["force_field"]),
        polymer=str(normalized["polymer"]),
        shape=None if shape is None else str(shape),
        engines=[str(engine) for engine in normalized["engines"]],
        audience="web",
    )
    return {
        "status": "ok" if not requirements else "incomplete",
        "request": normalized,
        "requirements": [
            {
                "key": requirement.key,
                "any_of": list(requirement.any_of),
                "question": requirement.question,
            }
            for requirement in requirements
        ],
        "limitations": [
            {
                "code": limitation.code,
                "summary": limitation.summary_for("web"),
                "general": limitation.general,
            }
            for limitation in limitations
        ],
        "cli": None if requirements else cli_preview(normalized).as_dict(),
    }
