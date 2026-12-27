"""Shared build-request rules for the CLI adapters: MCP, chat and the web GUI.

Two things live here so that no adapter keeps its own copy:

* the per-shape form model: which values each shape takes and which it still
  needs before the builder will accept the request; and
* the resource ceilings that keep one request from exhausting the machine.

Nothing in this module builds a system, places an atom or writes a file: size
estimates are closed-form arithmetic on the bundled unit-cell parameters. The
ceilings are resource-safety limits, not scientific recommendations.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

REQUEST_LIMIT_CODE = "CF_REQUEST_LIMIT"
REQUEST_SCOPE_CODE = "CF_REQUEST_SCOPE"

# Shortest longitudinal padding the builder accepts for finite force-field chains.
MINIMUM_FINITE_PADDING_ANGSTROM = 3.0

# -- resource ceilings --------------------------------------------------------

MAXIMUM_COUNT = 10_000
MAXIMUM_CELL_REPEAT = 1_000
MAXIMUM_CELL_PRODUCT = 1_000_000
MAXIMUM_MILLER_INDEX = 100
MAXIMUM_DISTANCE_ANGSTROM = 10_000.0
MAXIMUM_RESTRAINT_FORCE = 1_000_000_000.0
MAXIMUM_SELECTOR_ENTRIES = 10_000
MAXIMUM_FIBRIL_ROWS = 256
MAXIMUM_FIBRIL_ROW_CHAINS = 1_000
MAXIMUM_REPEAT_UNITS = 100_000

# Conservative crystallographic bounds, checked against every bundled crystal
# definition by the unit tests: no unit cell holds more repeat units, and no
# two-residue chain repeat is shorter.
MAXIMUM_REPEAT_UNITS_PER_CELL = 4
MINIMUM_CHAIN_REPEAT_ANGSTROM = 10.0
# Parallel polysaccharide chains are never closer than a van der Waals contact.
MINIMUM_CHAIN_SPACING_ANGSTROM = 3.5
_AXES = (0, 1, 2)
_DEGENERATE = 1e-9

_COUNT_FIELDS = ("layers", "chains_per_layer", "degree_polymerization")
_DISTANCE_FIELDS = (
    "slab_width",
    "slab_thickness",
    "slab_length",
    "vacuum",
    "padding_x",
    "padding_y",
    "padding_longitudinal",
)
_SELECTOR_FIELDS = ("restrain_chains", "restrain_layers", "restrain_atom_names")
_FIBRIL_MODEL_CHAINS = {"18-chain": 18, "24-chain": 24, "36-chain": 36}

RESOURCE_LIMITS: dict[str, int | float] = {
    "count": MAXIMUM_COUNT,
    "cell_repeat": MAXIMUM_CELL_REPEAT,
    "cell_product": MAXIMUM_CELL_PRODUCT,
    "miller_index": MAXIMUM_MILLER_INDEX,
    "distance_angstrom": MAXIMUM_DISTANCE_ANGSTROM,
    "restraint_force_kj_mol_nm2": MAXIMUM_RESTRAINT_FORCE,
    "selector_entries": MAXIMUM_SELECTOR_ENTRIES,
    "fibril_rows": MAXIMUM_FIBRIL_ROWS,
    "fibril_row_chains": MAXIMUM_FIBRIL_ROW_CHAINS,
    "repeat_units": MAXIMUM_REPEAT_UNITS,
}

# Public names of the bundled crystal definitions, shared with the CLI.
ALLOMORPH_DEFINITIONS: dict[str, dict[str, str]] = {
    "cellulose": {"I-alpha": "i_alpha", "I-beta": "i_beta", "II": "ii", "III-I": "iii_i"},
    "chitin": {"alpha": "alpha", "beta": "beta"},
    "mannan": {"I": "i"},
}


class RequestLimitError(ValueError):
    """A request exceeds a resource ceiling or carries an unusable number."""

    code = REQUEST_LIMIT_CODE

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fix = fix


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def require_finite(name: str, value: Any) -> None:
    """Refuse NaN and infinities anywhere inside a request value."""
    if isinstance(value, float) and not math.isfinite(value):
        raise RequestLimitError(f"{name} must be a finite number")
    if isinstance(value, list | tuple):
        for item in value:
            require_finite(name, item)


def _check_scalars(request: Mapping[str, Any]) -> None:
    value: Any
    for name in _COUNT_FIELDS:
        value = request.get(name)
        if _is_number(value) and value > MAXIMUM_COUNT:
            raise RequestLimitError(f"{name} must be at most {MAXIMUM_COUNT}")
    for name in _DISTANCE_FIELDS:
        value = request.get(name)
        if _is_number(value) and value > MAXIMUM_DISTANCE_ANGSTROM:
            raise RequestLimitError(
                f"{name} must be at most {MAXIMUM_DISTANCE_ANGSTROM:g} angstrom"
            )


def _check_lists(request: Mapping[str, Any]) -> None:  # noqa: PLR0912 - one rule per field
    cells = request.get("cells")
    if isinstance(cells, list):
        if any(_is_number(item) and item < 1 for item in cells):
            raise RequestLimitError("cells values must be at least 1")
        if any(_is_number(item) and item > MAXIMUM_CELL_REPEAT for item in cells):
            raise RequestLimitError(f"each cells value must be at most {MAXIMUM_CELL_REPEAT}")
        if math.prod(int(item) for item in cells if _is_number(item)) > MAXIMUM_CELL_PRODUCT:
            raise RequestLimitError(
                f"cells may multiply to at most {MAXIMUM_CELL_PRODUCT} unit cells"
            )
    face = request.get("face")
    if isinstance(face, list):
        if any(_is_number(item) and abs(item) > MAXIMUM_MILLER_INDEX for item in face):
            raise RequestLimitError(
                f"face Miller indices must lie between -{MAXIMUM_MILLER_INDEX} "
                f"and {MAXIMUM_MILLER_INDEX}"
            )
        if face and all(_is_number(item) and item == 0 for item in face):
            raise RequestLimitError("face (0 0 0) is not a crystal face")
    force = request.get("restraint_force")
    if isinstance(force, list):
        if any(_is_number(item) and item < 0 for item in force):
            raise RequestLimitError("restraint_force values must not be negative")
        if any(_is_number(item) and item > MAXIMUM_RESTRAINT_FORCE for item in force):
            raise RequestLimitError(
                f"restraint_force values must be at most {MAXIMUM_RESTRAINT_FORCE:g} kJ/mol/nm2"
            )
        if force and all(_is_number(item) and item == 0 for item in force):
            raise RequestLimitError(
                "restraint_force needs at least one positive value",
                "give a positive force constant, or remove the restraints",
            )
    for name in _SELECTOR_FIELDS:
        value = request.get(name)
        if isinstance(value, list):
            if len(value) > MAXIMUM_SELECTOR_ENTRIES:
                raise RequestLimitError(f"{name} takes at most {MAXIMUM_SELECTOR_ENTRIES} entries")
            if any(_is_number(item) and item > MAXIMUM_COUNT for item in value):
                raise RequestLimitError(f"{name} values must be at most {MAXIMUM_COUNT}")
    profile = request.get("fibril_profile")
    if isinstance(profile, list):
        if len(profile) > MAXIMUM_FIBRIL_ROWS:
            raise RequestLimitError(f"fibril_profile takes at most {MAXIMUM_FIBRIL_ROWS} rows")
        if any(_is_number(item) and item > MAXIMUM_FIBRIL_ROW_CHAINS for item in profile):
            raise RequestLimitError(
                f"each fibril_profile row holds at most {MAXIMUM_FIBRIL_ROW_CHAINS} chains"
            )


def definition_name(request: Mapping[str, Any]) -> tuple[str, str] | None:
    """Return the bundled ``(definition name, polymer)`` for a request, if known."""
    polymer = request.get("polymer", "cellulose")
    name = ALLOMORPH_DEFINITIONS.get(polymer, {}).get(str(request.get("allomorph")))
    if name is None:
        return None
    if polymer == "chitin" and name == "alpha" and request.get("o6_conformation") == "minor":
        name = "alpha_o6_minor"
    return name, polymer


@dataclass(frozen=True)
class SlabLattice:
    """Lattice quantities that bound a chain-parallel slab without building it."""

    surface_repeat: float  # shortest lattice translation along the face, angstrom
    plane_period: float  # lattice repeat along the face normal, angstrom
    chain_area: float  # cross-sectional area per chain, square angstrom
    chains_per_cell: int


def slab_lattice(request: Mapping[str, Any]) -> SlabLattice | None:
    """Closed-form lattice data for a slab request, from the unit cell alone.

    Only the bundled cell parameters are read; no atoms are placed. ``None``
    means the request names no known crystal or a face that is not parallel to
    the chains, which the builder refuses by itself.
    """
    resolved = definition_name(request)
    face = request.get("face")
    if (
        resolved is None
        or not isinstance(face, list)
        or len(face) != len(_AXES)
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in face)
    ):
        return None
    # Imported lazily: it loads numpy and the crystal data, which a request
    # that needs no slab estimate should not pay for.
    from cellulose_forge.crystallography import load_allomorph  # noqa: PLC0415

    try:
        definition = load_allomorph(resolved[0], polymer=resolved[1])
    except (ValueError, OSError):
        return None
    vectors = [[float(value) for value in row] for row in definition.unit_cell.vectors()]
    chain = definition.chain_axis
    first, second = (axis for axis in _AXES if axis != chain)
    divisor = math.gcd(abs(face[first]), abs(face[second]))
    if face[chain] != 0 or divisor == 0:
        return None
    chain_length = math.hypot(*vectors[chain])
    direction = [value / chain_length for value in vectors[chain]]
    # The shortest lattice vector lying in the face, with its component along
    # the chains removed: the repeat of the surface across the chains.
    surface = [
        (face[second] // divisor) * vectors[first][axis]
        - (face[first] // divisor) * vectors[second][axis]
        for axis in _AXES
    ]
    along = sum(surface[axis] * direction[axis] for axis in _AXES)
    surface_repeat = math.hypot(*(surface[axis] - along * direction[axis] for axis in _AXES))
    u, v = vectors[first], vectors[second]
    cross = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )
    cell_area = abs(sum(cross[axis] * direction[axis] for axis in _AXES))
    chains_per_cell = len(set(definition.asymmetric_unit.chain_labels))
    if min(surface_repeat, cell_area) <= _DEGENERATE or chains_per_cell < 1:
        raise RequestLimitError(
            "the slab size cannot be bounded before building",
            "give chains_per_layer and layers as counts instead of sizes",
        )
    return SlabLattice(
        surface_repeat=surface_repeat,
        plane_period=cell_area / surface_repeat,
        chain_area=cell_area / chains_per_cell,
        chains_per_cell=chains_per_cell,
    )


def estimate_slab_chains(request: Mapping[str, Any]) -> tuple[int, int] | None:
    """Upper bounds on ``(total chains, degree of polymerization)`` of a slab.

    Counts given explicitly are used as they are. A physical size is converted
    with closed-form lattice spacings and a safety margin; nothing is built.
    ``None`` means the request is not yet complete, or names a face the builder
    refuses by itself; neither case is a resource concern.
    """
    chains: Any = request.get("chains_per_layer")
    layers: Any = request.get("layers")
    degree: Any = request.get("degree_polymerization")
    width: Any = request.get("slab_width")
    thickness: Any = request.get("slab_thickness")
    length: Any = request.get("slab_length")
    if degree is None:
        if not _is_number(length):
            return None
        degree = 2 * max(1, math.ceil(length / MINIMUM_CHAIN_REPEAT_ANGSTROM))
    if chains is not None and layers is not None:
        return int(chains) * int(layers), int(degree)
    if (chains is None and not _is_number(width)) or (layers is None and not _is_number(thickness)):
        return None
    lattice = slab_lattice(request)
    if lattice is None:
        return None
    # Chains in one molecular layer are at least a van der Waals contact apart
    # and no closer than the surface repeat shared among the cell's chains.
    spacing = max(lattice.surface_repeat / lattice.chains_per_cell, MINIMUM_CHAIN_SPACING_ANGSTROM)
    chain_bound = int(chains) if chains is not None else math.ceil(width / spacing) + 2
    # Each lattice period along the normal holds at most one layer per chain.
    layer_bound = (
        int(layers)
        if layers is not None
        else math.floor(lattice.chains_per_cell * (thickness / lattice.plane_period + 1)) + 2
    )
    total = chain_bound * layer_bound
    if chains is None and layers is None:
        # With both sizes known the cross-sectional area gives a tighter bound:
        # the realized slab overshoots each size by less than one lattice step.
        area = (width + lattice.surface_repeat) * (thickness + 2 * lattice.plane_period)
        total = min(total, math.ceil(area / lattice.chain_area) + 2)
    return total, int(degree)


def estimate_repeat_units(request: Mapping[str, Any]) -> int | None:
    """Upper bound on the polymer repeat units a request would construct.

    ``None`` means the request is not yet complete enough to estimate.
    """
    shape = request.get("shape")
    degree: Any = request.get("degree_polymerization")
    units: int | None = None
    if shape == "unit-cell":
        units = MAXIMUM_REPEAT_UNITS_PER_CELL
    elif shape in {"bulk", "crystal"}:
        cells = request.get("cells")
        if isinstance(cells, list) and all(_is_number(item) for item in cells):
            units = math.prod(int(item) for item in cells) * MAXIMUM_REPEAT_UNITS_PER_CELL
    elif shape == "slab":
        slab = estimate_slab_chains(request)
        units = None if slab is None else slab[0] * slab[1]
    elif shape == "fibril":
        profile = request.get("fibril_profile")
        chains = (
            sum(int(item) for item in profile if _is_number(item))
            if isinstance(profile, list)
            else _FIBRIL_MODEL_CHAINS.get(str(request.get("fibril_model")))
        )
        if chains is not None and _is_number(degree):
            units = chains * int(degree)
    return units


def check_request_limits(request: Mapping[str, Any]) -> None:
    """Refuse a request that is non-finite or exceeds a resource ceiling.

    Raises :class:`RequestLimitError`. Requests of ordinary size pass unchanged.
    The check is closed-form arithmetic: it places no atoms and its cost does
    not depend on the size or the Miller indices requested.
    """
    for name, value in request.items():
        require_finite(name, value)
    _check_scalars(request)
    _check_lists(request)
    units = estimate_repeat_units(request)
    if units is not None and units > MAXIMUM_REPEAT_UNITS:
        raise RequestLimitError(
            f"the request would construct up to {units} polymer repeat units; "
            f"the limit is {MAXIMUM_REPEAT_UNITS}",
            "reduce the dimensions, repeats or degree of polymerization",
        )


# -- per-shape form model -------------------------------------------------------

_NO_BOUNDARY_DEFAULT_FORCE_FIELDS = frozenset({"glycam", "openff", "opls-aa", "opls-aa-sei"})
_RESTRAINT_FIELDS = ("restrain_chains", "restrain_layers", "restrain_atom_names", "restraint_force")

# Geometry values the builder accepts for each shape. A value outside its
# shape's list is refused or ignored by the CLI, so forms should not offer it.
SHAPE_FIELDS: dict[str, tuple[str, ...]] = {
    "unit-cell": ("chain_boundary",),
    "bulk": ("cells", "chain_boundary"),
    "crystal": ("cells", "chain_boundary"),
    "slab": (
        "face",
        "chains_per_layer",
        "slab_width",
        "layers",
        "slab_thickness",
        "degree_polymerization",
        "slab_length",
        "chain_boundary",
        "vacuum",
        "padding_longitudinal",
    ),
    "fibril": (
        "fibril_model",
        "fibril_profile",
        "degree_polymerization",
        "chain_boundary",
        "vacuum",
        "padding_x",
        "padding_y",
        "padding_longitudinal",
    ),
}

# Pairs of which the builder takes exactly one.
EXCLUSIVE_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    "slab": (
        ("chains_per_layer", "slab_width"),
        ("layers", "slab_thickness"),
        ("degree_polymerization", "slab_length"),
    ),
    "fibril": (("fibril_model", "fibril_profile"),),
}

# Chain boundaries each shape can take; unit cells and bulk crystals are periodic.
SHAPE_CHAIN_BOUNDARIES: dict[str, tuple[str, ...]] = {
    "unit-cell": ("periodic",),
    "bulk": ("periodic",),
    "crystal": ("periodic",),
    "slab": ("finite", "periodic"),
    "fibril": ("finite", "periodic"),
}


def _has_force_field(request: Mapping[str, Any]) -> bool:
    return request.get("force_field") not in {None, "none"}


def _always(_request: Mapping[str, Any]) -> bool:
    return True


def _finite_force_field(request: Mapping[str, Any]) -> bool:
    return request.get("chain_boundary") == "finite" and _has_force_field(request)


def _boundary_must_be_stated(request: Mapping[str, Any]) -> bool:
    return request.get("force_field") in _NO_BOUNDARY_DEFAULT_FORCE_FIELDS


def _amoeba(request: Mapping[str, Any]) -> bool:
    return request.get("force_field") == "amoeba"


def _restraints_without_force_field(request: Mapping[str, Any]) -> bool:
    return not _has_force_field(request) and bool(set(request).intersection(_RESTRAINT_FIELDS))


_CONDITIONS: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "always": _always,
    "finite_chains_with_force_field": _finite_force_field,
    "force_field_without_boundary_default": _boundary_must_be_stated,
    "amoeba": _amoeba,
    "restraints_without_force_field": _restraints_without_force_field,
}


@dataclass(frozen=True)
class Requirement:
    """One value, or one of several alternatives, that the builder requires."""

    key: str
    shapes: tuple[str, ...]
    any_of: tuple[str, ...]
    question: str
    condition: str = "always"

    def applies(self, request: Mapping[str, Any]) -> bool:
        """Whether this requirement is in force for the request."""
        return request.get("shape") in self.shapes and _CONDITIONS[self.condition](request)

    def satisfied(self, request: Mapping[str, Any]) -> bool:
        """Whether the request already carries one of the accepted values."""
        return any(request.get(name) is not None for name in self.any_of)


_ALL_SHAPES = tuple(SHAPE_FIELDS)
_BULK = ("bulk", "crystal")
_PERIODIC_ONLY = ("unit-cell", "bulk", "crystal")
_CHAIN_SHAPES = ("slab", "fibril")

# Order is the order in which questions are asked.
REQUIREMENTS: tuple[Requirement, ...] = (
    Requirement(
        "bulk.cells",
        _BULK,
        ("cells",),
        "How many unit-cell repeats along a, b and c should be used, for example 2x2x2?",
    ),
    Requirement(
        "slab.face",
        ("slab",),
        ("face",),
        "Which crystal face should the slab expose, for example face 110?",
    ),
    Requirement(
        "slab.width",
        ("slab",),
        ("chains_per_layer", "slab_width"),
        "How many chains per layer, or what slab width, should be used?",
    ),
    Requirement(
        "slab.thickness",
        ("slab",),
        ("layers", "slab_thickness"),
        "How many layers, or what slab thickness, should be used?",
    ),
    Requirement(
        "slab.length",
        ("slab",),
        ("degree_polymerization", "slab_length"),
        "What degree of polymerization, or what slab length, should be used (for example DP 12)?",
    ),
    Requirement(
        "fibril.model",
        ("fibril",),
        ("fibril_model", "fibril_profile"),
        "Which fibril model should be used: 18-chain, 24-chain or 36-chain?",
    ),
    Requirement(
        "fibril.length",
        ("fibril",),
        ("degree_polymerization",),
        "What degree of polymerization should be used (for example DP 12)?",
    ),
    Requirement(
        "chains.boundary",
        _CHAIN_SHAPES,
        ("chain_boundary",),
        "Should the chains be finite or periodic along the chain axis?",
    ),
    Requirement(
        "chains.padding",
        _CHAIN_SHAPES,
        ("padding_longitudinal",),
        "What longitudinal padding in angstrom should separate the chain ends?",
        "finite_chains_with_force_field",
    ),
    Requirement(
        "crystal.boundary",
        _PERIODIC_ONLY,
        ("chain_boundary",),
        "This force field needs the chain boundary stated, and unit cells and bulk "
        "crystals are periodic. Should periodic chains be used?",
        "force_field_without_boundary_default",
    ),
    Requirement(
        "amoeba.length",
        _ALL_SHAPES,
        ("degree_polymerization",),
        "AMOEBA output needs the degree of polymerization. What DP should be used?",
        "amoeba",
    ),
    Requirement(
        "restraints.force_field",
        _ALL_SHAPES,
        ("force_field",),
        "Position restraints need a force field. Which force field should be used, "
        "or should the restraints be removed?",
        "restraints_without_force_field",
    ),
)


def missing_requirements(request: Mapping[str, Any]) -> tuple[Requirement, ...]:
    """The requirements a request has not met yet, in question order.

    A requirement already asked for through another entry is not repeated: a
    fibril that lacks a degree of polymerization is asked once, even when the
    AMOEBA rule would ask again.
    """
    missing: list[Requirement] = []
    asked: set[tuple[str, ...]] = set()
    for requirement in REQUIREMENTS:
        if not requirement.applies(request):
            continue
        if requirement.key == "restraints.force_field":
            met = False
        else:
            met = requirement.satisfied(request)
        if met or any(set(requirement.any_of) <= set(fields) for fields in asked):
            continue
        missing.append(requirement)
        asked.add(requirement.any_of)
    return tuple(missing)


def missing_questions(request: Mapping[str, Any]) -> tuple[str, ...]:
    """The follow-up questions for everything a request still lacks."""
    return tuple(requirement.question for requirement in missing_requirements(request))


def inapplicable_fields(request: Mapping[str, Any]) -> tuple[str, ...]:
    """Geometry values present in a request that its shape does not take."""
    shape = request.get("shape")
    if shape not in SHAPE_FIELDS:
        return ()
    geometry = {name for fields in SHAPE_FIELDS.values() for name in fields}
    allowed = set(SHAPE_FIELDS[shape])
    return tuple(sorted(name for name in request if name in geometry and name not in allowed))


# Stale fields the command-line builder itself refuses. It silently ignores the
# other inapplicable fields; interactive forms refuse those too, so that a value
# the builder would drop is never shown as part of an accepted request.
BUILDER_REFUSED_FIELDS: dict[str, tuple[str, ...]] = {
    "unit-cell": ("cells", "padding_x", "padding_y", "padding_longitudinal"),
    "bulk": ("padding_x", "padding_y", "padding_longitudinal"),
    "crystal": ("padding_x", "padding_y", "padding_longitudinal"),
    "slab": ("cells", "padding_x", "padding_y"),
    "fibril": (
        "cells",
        "face",
        "layers",
        "chains_per_layer",
        "slab_width",
        "slab_thickness",
        "slab_length",
    ),
}


def builder_refused_fields(request: Mapping[str, Any]) -> tuple[str, ...]:
    """Stale geometry values that the command-line builder refuses outright."""
    refused = BUILDER_REFUSED_FIELDS.get(str(request.get("shape")), ())
    return tuple(sorted(name for name in refused if request.get(name) is not None))


class RequestScopeError(ValueError):
    """A request combines values that the builder refuses before construction."""

    code = REQUEST_SCOPE_CODE

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fix = fix


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_slab_scope(request: Mapping[str, Any]) -> None:
    face = request.get("face")
    allomorph = request.get("allomorph")
    if isinstance(face, list) and len(face) == len(_AXES) and all(map(_is_integer, face)):
        if not any(face):
            raise RequestScopeError("face 0 0 0 does not name a crystal plane")
        resolved = definition_name(request)
        if resolved is not None:
            from cellulose_forge.crystallography import load_allomorph  # noqa: PLC0415

            chain = load_allomorph(resolved[0], polymer=resolved[1]).chain_axis
            if face[chain] != 0:
                index = ("h", "k", "l")[chain]
                raise RequestScopeError(
                    f"slab faces must be parallel to the chain axis ({index} = 0 for "
                    f"{request.get('polymer', 'cellulose')} {allomorph})",
                    f"choose a face with {index} = 0, for example 1 1 0",
                )
        chains: Any = request.get("chains_per_layer")
        if (
            request.get("polymer", "cellulose") == "cellulose"
            and allomorph == "I-beta"
            and tuple(face) in {(1, 1, 0), (-1, -1, 0)}
            and _is_integer(chains)
            and chains % 2
        ):
            raise RequestScopeError(
                "cellulose I-beta (110) slabs require an even number of chains per layer "
                "so the transverse box is a complete lattice repeat",
                "use an even chains_per_layer",
            )
    degree: Any = request.get("degree_polymerization")
    if _is_integer(degree) and degree % 2:
        raise RequestScopeError(
            "slabs require an even degree of polymerization",
            "use an even degree_polymerization",
        )


def _check_fibril_scope(request: Mapping[str, Any]) -> None:
    # Imported lazily: the fibril tables live beside the builder, which loads numpy.
    from cellulose_forge.geometry import (  # noqa: PLC0415
        _FIBRIL_FRAGMENT_IDS,
        _FIBRIL_LAYER_SIZES,
        _PDB_CHAIN_IDENTIFIERS,
    )

    allomorph = request.get("allomorph")
    model = request.get("fibril_model")
    profile = request.get("fibril_profile")
    degree: Any = request.get("degree_polymerization")
    if _is_integer(degree) and degree % 2:
        raise RequestScopeError(
            "fibrils require an even degree of polymerization",
            "use an even degree_polymerization",
        )
    if allomorph is None or request.get("polymer", "cellulose") != "cellulose":
        return
    if model == "36-chain" and allomorph not in _FIBRIL_FRAGMENT_IDS:
        supported = ", ".join(_FIBRIL_FRAGMENT_IDS)
        raise RequestScopeError(
            f"the 36-chain fibril is not defined for cellulose {allomorph}",
            f"choose one of: {supported}",
        )
    if (model is not None and model != "36-chain") or profile is not None:
        if allomorph != "I-beta":
            raise RequestScopeError(
                "custom and 18-/24-chain fibril profiles support cellulose I-beta only",
                "use allomorph I-beta or the 36-chain model",
            )
    if isinstance(profile, list) and profile and all(map(_is_integer, profile)):
        envelope = _FIBRIL_LAYER_SIZES["I-beta"]
        if len(profile) > len(envelope):
            raise RequestScopeError(
                f"I-beta fibril profiles may contain at most {len(envelope)} rows"
            )
        if sum(profile) > len(_PDB_CHAIN_IDENTIFIERS):
            raise RequestScopeError(
                f"fibril profiles may contain at most {len(_PDB_CHAIN_IDENTIFIERS)} chains"
            )
        start = (len(envelope) - len(profile)) // 2
        oversized = [
            f"row {row + 1}: requested {requested}, maximum {envelope[start + row]}"
            for row, requested in enumerate(profile)
            if requested > envelope[start + row]
        ]
        if oversized:
            raise RequestScopeError(
                "profile does not fit the validated I-beta lattice envelope "
                f"({', '.join(oversized)})"
            )


def check_request_scope(request: Mapping[str, Any]) -> None:
    """Refuse value combinations that the builder refuses before construction.

    These are the builder's own preconditions restated as arithmetic on the
    request, so an adapter can report them without building anything. Missing
    values are not an error here: :func:`missing_requirements` reports those.
    Raises :class:`RequestScopeError`.
    """
    polymer = request.get("polymer", "cellulose")
    shape = request.get("shape")
    if request.get("o6_conformation") is not None and not (
        polymer == "chitin" and request.get("allomorph") == "alpha"
    ):
        raise RequestScopeError(
            "o6_conformation applies only to alpha-chitin", "remove o6_conformation"
        )
    if shape not in _CHAIN_SHAPES:
        return
    for first, second in EXCLUSIVE_FIELDS.get(str(shape), ()):
        if request.get(first) is not None and request.get(second) is not None:
            raise RequestScopeError(
                f"{first} and {second} are mutually exclusive", f"give {first} or {second}"
            )
    padding: Any = request.get("padding_longitudinal")
    boundary = request.get("chain_boundary")
    if _is_number(padding):
        if boundary == "periodic" and padding != 0:
            raise RequestScopeError(
                "padding_longitudinal must be zero with periodic chains",
                "remove padding_longitudinal or use chain_boundary finite",
            )
        if (
            boundary == "finite"
            and _has_force_field(request)
            and padding < MINIMUM_FINITE_PADDING_ANGSTROM
        ):
            raise RequestScopeError(
                "finite force-field chains require at least "
                f"{MINIMUM_FINITE_PADDING_ANGSTROM:g} angstrom longitudinal padding",
                "use padding_longitudinal 12 or greater",
            )
    if shape == "slab":
        _check_slab_scope(request)
    else:
        _check_fibril_scope(request)


def form_model() -> dict[str, Any]:
    """A JSON-serializable description of the form for every shape.

    Adapters render conditional controls from this instead of keeping their own
    tables of what each shape needs.
    """
    shapes: dict[str, Any] = {}
    for shape, fields in SHAPE_FIELDS.items():
        shapes[shape] = {
            "fields": list(fields),
            "chain_boundaries": list(SHAPE_CHAIN_BOUNDARIES[shape]),
            "exclusive": [list(pair) for pair in EXCLUSIVE_FIELDS.get(shape, ())],
            "requirements": [
                {
                    "key": requirement.key,
                    "any_of": list(requirement.any_of),
                    "condition": requirement.condition,
                    "question": requirement.question,
                }
                for requirement in REQUIREMENTS
                if shape in requirement.shapes
            ],
        }
    return {"version": 1, "shapes": shapes, "limits": dict(RESOURCE_LIMITS)}
