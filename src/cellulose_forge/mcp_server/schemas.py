"""Compact, hand-written JSON schemas for the five CelluloseForge MCP tools.

The schemas are deliberately terse: every byte here is loaded into each agent
conversation. Closed choices are enums so clients can validate before calling.
"""

from __future__ import annotations

from typing import Any

POLYMERS = ("cellulose", "chitin", "mannan")
ALLOMORPHS = ("I-alpha", "I-beta", "II", "III-I", "alpha", "beta", "I")
SHAPES = ("unit-cell", "bulk", "slab", "fibril")
# Names accepted through 1.7.0 and since removed, with their replacement. They
# are not valid values; a refusal names the replacement so a caller can migrate.
REMOVED_SHAPES = {"crystal": "bulk"}
FORCE_FIELDS = (
    "none",
    "glycam",
    "charmm36",
    "openff",
    "opls-aa",
    "opls-aa-sei",
    "charmm-drude",
    "amoeba",
)
ENGINES = ("gromacs", "openmm", "lammps", "namd", "amber")
PROVENANCE_TOPICS = ("crystal_source", "force_field", "engine", "restraints", "software")
DETAIL = {"enum": ["summary", "full"]}

_INT = {"type": "integer", "minimum": 1}
_NUMBER = {"type": "number", "minimum": 0}
_TRIPLE_INT = {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}
_BUILD_ID = {"type": "string", "pattern": "^build_[0-9a-f]{6,16}$"}
# Atom names reach the CLI as arguments, so they must never look like a flag or path.
_ATOM_NAME = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9]{0,3}$"}

BUILD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "polymer": {"enum": list(POLYMERS)},
        "allomorph": {"enum": list(ALLOMORPHS)},
        "shape": {"enum": list(SHAPES)},
        "cells": {**_TRIPLE_INT, "description": "bulk repeats a b c"},
        "face": {**_TRIPLE_INT, "description": "slab Miller index"},
        "layers": _INT,
        "chains_per_layer": _INT,
        "degree_polymerization": _INT,
        "fibril_model": {"enum": ["18-chain", "24-chain", "36-chain"]},
        "fibril_profile": {"type": "array", "items": _INT, "minItems": 1},
        "chain_boundary": {"enum": ["finite", "periodic"]},
        "slab_width": _NUMBER,
        "slab_thickness": _NUMBER,
        "slab_length": _NUMBER,
        "vacuum": _NUMBER,
        "padding_x": _NUMBER,
        "padding_y": _NUMBER,
        "padding_longitudinal": _NUMBER,
        "o6_conformation": {"enum": ["major", "minor"]},
        "force_field": {"enum": list(FORCE_FIELDS)},
        "engines": {"type": "array", "items": {"enum": list(ENGINES)}, "uniqueItems": True},
        "restrain_chains": {"type": "array", "items": _INT, "minItems": 1},
        "restrain_layers": {"type": "array", "items": _INT, "minItems": 1},
        "restrain_atom_names": {
            "type": "array",
            "items": _ATOM_NAME,
            "minItems": 1,
            "uniqueItems": True,
        },
        "restraint_force": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
            "description": "kJ/mol/nm2",
        },
        "output": {"type": "string", "description": "workspace-relative dir"},
        "overwrite": {"type": "boolean"},
        "detail": DETAIL,
    },
    "required": ["allomorph", "shape"],
    "additionalProperties": False,
}

LIST_CAPABILITIES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "polymer": {"enum": list(POLYMERS)},
        "shape": {"enum": list(SHAPES)},
        "force_field": {"enum": list(FORCE_FIELDS)},
        "engine": {"enum": list(ENGINES)},
        "all": {"type": "boolean"},
        "limits": {"type": "boolean", "description": "list limitations instead of rows"},
    },
    "additionalProperties": False,
}

CHECK_BUILD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"build_id": _BUILD_ID, "detail": DETAIL},
    "required": ["build_id"],
    "additionalProperties": False,
}

DOCTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "engine": {"enum": list(ENGINES)},
        "force_field": {"enum": list(FORCE_FIELDS)},
        "detail": DETAIL,
    },
    "additionalProperties": False,
}

EXPLAIN_PROVENANCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "build_id": _BUILD_ID,
        "topic": {"enum": list(PROVENANCE_TOPICS)},
        "detail": DETAIL,
    },
    "required": ["build_id", "topic"],
    "additionalProperties": False,
}

TOOLS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "build",
        "Build a cellulose/chitin/mannan system with the validated CelluloseForge "
        "builders. Returns a compact summary and build_id; files stay on disk.",
        BUILD_SCHEMA,
    ),
    (
        "list_capabilities",
        "Supported polymer/force-field/shape/engine rows. Filter, or all=true. "
        "limits=true lists what is not supported or validated.",
        LIST_CAPABILITIES_SCHEMA,
    ),
    (
        "check_build",
        "Check a build's artifacts and report consistency. Returns problems only.",
        CHECK_BUILD_SCHEMA,
    ),
    (
        "doctor",
        "Environment readiness. Returns only missing components, or ok.",
        DOCTOR_SCHEMA,
    ),
    (
        "explain_provenance",
        "One provenance topic of a build.",
        EXPLAIN_PROVENANCE_SCHEMA,
    ),
)
