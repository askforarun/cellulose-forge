"""Declared limitations of CelluloseForge, for people and AI agents.

This is the single place where the things CelluloseForge does *not* do, has not
validated, or needs from the user are stated as data. The CLI
(``cellulose-forge limitations``), the MCP server (server instructions and
``list_capabilities`` with ``limits=true``) and ``docs/limitations.md`` all read
from it, so an agent can learn a limit before it hits a refusal.

Every entry restates a boundary that the README documents and the builders
enforce; this module adds no scientific rule of its own.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from cellulose_forge.polymer_profiles import POLYMER_PROFILES
from cellulose_forge.refusals import REFUSALS

_ALL_AUDIENCES = frozenset({"cli", "mcp", "assistant", "web"})


@dataclass(frozen=True)
class Limitation:
    """One declared limit.

    ``force_fields`` and ``polymers`` restrict where the limit applies; an empty
    set means it applies everywhere. ``general`` limits are the short list an
    agent should know before it calls anything.
    """

    code: str
    summary: str
    force_fields: frozenset[str] = frozenset()
    polymers: frozenset[str] = frozenset()
    shapes: frozenset[str] = frozenset()
    engines: frozenset[str] = frozenset()
    audiences: frozenset[str] = _ALL_AUDIENCES
    general: bool = False
    # Wording for a person using the web interface, where the default summary
    # addresses an AI agent.
    web_summary: str | None = None

    def summary_for(self, audience: str | None = None) -> str:
        """The summary worded for one audience."""
        if audience == "web" and self.web_summary is not None:
            return self.web_summary
        return self.summary

    def applies(
        self,
        *,
        force_field: str | None = None,
        polymer: str | None = None,
        shape: str | None = None,
        engine: str | None = None,
        audience: str | None = None,
    ) -> bool:
        """Whether this limit is relevant to the given force field and polymer."""
        mismatched = (
            force_field is not None
            and bool(self.force_fields)
            and force_field not in self.force_fields,
            polymer is not None and bool(self.polymers) and polymer not in self.polymers,
            shape is not None and bool(self.shapes) and shape not in self.shapes,
            engine is not None and bool(self.engines) and engine not in self.engines,
            audience is not None and audience not in self.audiences,
        )
        if any(mismatched):
            return False
        if force_field is not None and polymer is None and self.polymers:
            # A polymer-specific limit is noise for a force field none of those polymers has.
            return any(force_field in POLYMER_PROFILES[name].force_fields for name in self.polymers)
        return True


_BENCHMARKED = frozenset({"glycam", "charmm36", "openff", "opls-aa", "opls-aa-sei"})


@dataclass(frozen=True)
class PolarizableScope:
    """Runnable assistant scope for one polarizable force field."""

    polymers: frozenset[str]
    shapes: frozenset[str]
    engines: frozenset[str]
    chain_boundaries: frozenset[str]


POLARIZABLE_SCOPES: dict[str, PolarizableScope] = {
    "charmm-drude": PolarizableScope(
        frozenset({"cellulose"}),
        frozenset({"slab", "fibril"}),
        frozenset({"namd", "openmm"}),
        frozenset({"finite"}),
    ),
    "amoeba": PolarizableScope(
        frozenset({"cellulose"}),
        frozenset({"slab", "fibril"}),
        frozenset({"openmm"}),
        frozenset({"finite"}),
    ),
}


def engine_display_name(engine: str) -> str:
    """Human-readable spelling for an engine identifier."""
    return {"namd": "NAMD", "openmm": "OpenMM"}.get(engine, engine.title())


def polarizable_scope_text(force_field: str) -> str:
    """Concise scope sentence generated from the declared capability data."""
    scope = POLARIZABLE_SCOPES[force_field]
    engines = " or ".join(engine_display_name(name) for name in sorted(scope.engines))
    shapes = " and ".join(sorted(scope.shapes))
    return f"{force_field}: cellulose only, finite-chain {shapes}, using {engines}"


LIMITATIONS: tuple[Limitation, ...] = (
    Limitation(
        "polymer_only",
        "CelluloseForge builds the requested carbohydrate structure and its force-field "
        "topology. It does not currently add solvent, ions or other components; add them "
        "using tools appropriate to the chosen MD engine.",
        general=True,
    ),
    Limitation(
        "inputs_not_production",
        "CelluloseForge writes structures, topologies and starting run inputs. It does not run "
        "production MD, and the generated run inputs are starting points, not protocols.",
        general=True,
    ),
    Limitation(
        "launch_configuration",
        "Executables and external parameter locations are launch configuration. An agent "
        "cannot set them through tool arguments and must not guess paths.",
        general=True,
        web_summary=(
            "Executables and external parameter locations are launch configuration. Set "
            "them when starting CelluloseForge; they are not fields of the build form."
        ),
    ),
    Limitation(
        "lattice_benchmark_scope",
        "The only accuracy-related benchmark is the anhydrous I-beta bulk lattice. It does not "
        "validate hydration, mechanics, other allomorphs, slabs or fibrils, and its "
        "per-replica data are not distributed.",
        force_fields=_BENCHMARKED,
        polymers=frozenset({"cellulose"}),
    ),
    Limitation(
        "benchmark_stability_scope",
        "Stability was evaluated in the anhydrous I-beta bulk benchmark. Results apply "
        "to the tested systems and protocols; other geometries and allomorphs have "
        "shorter engine and regression coverage.",
        force_fields=_BENCHMARKED,
    ),
    Limitation(
        "polarizable_stability_scope",
        "CHARMM Drude stability was evaluated for the documented hydrated cellulose slab and "
        "protocols. AMOEBA validation used static cellulose-water cluster energies and does "
        "not establish molecular-dynamics stability.",
        force_fields=frozenset({"charmm-drude", "amoeba"}),
    ),
    Limitation(
        "unit_cell_coordinate_only",
        "A single unit cell is coordinate-only. Use a periodic bulk crystal for force-field "
        "output.",
        shapes=frozenset({"unit-cell"}),
    ),
    Limitation(
        "mannan_coordinate_only",
        "Mannan I is coordinate-only: unit cell, bulk and crystal, with no force field.",
        polymers=frozenset({"mannan"}),
    ),
    Limitation(
        "chitin_scope",
        "Chitin has no fibril builder and no OPLS, CHARMM Drude or AMOEBA output.",
        polymers=frozenset({"chitin"}),
    ),
    Limitation(
        "amber_finite_glycam_only",
        "Amber output exists only for finite GLYCAM chains.",
        engines=frozenset({"amber"}),
    ),
    Limitation(
        "namd_charmm_only",
        "NAMD output exists only for CHARMM36 and CHARMM Drude; CHARMM36 NAMD output needs "
        "the canonical CHARMM carbohydrate parameter file.",
        engines=frozenset({"namd"}),
    ),
    Limitation(
        "drude_scope",
        "CHARMM Drude: cellulose only, NAMD or OpenMM. Runnable output is finite-chain slabs "
        "and fibrils; periodic chains are construction-only. Needs user-supplied pinned Drude "
        "2023 toppar streams. Evidence is finite-system engine regressions and matched "
        "NAMD-OpenMM polarization-response energies, not accuracy.",
        force_fields=frozenset({"charmm-drude"}),
    ),
    Limitation(
        "amoeba_scope",
        "AMOEBA: cellulose only, OpenMM only, finite-chain slabs and fibrils. Needs a "
        "user-supplied audited parameter source. Evidence is construction and OpenMM "
        "finite-energy smoke checks only; there is no independent Tinker energy comparison.",
        force_fields=frozenset({"amoeba"}),
    ),
    Limitation(
        "assistant_explicit_approval",
        "The local chat assistant requires explicit approval before building. Approved builds "
        "run through CelluloseForge's validated builder in the configured workspace.",
        audiences=frozenset({"assistant"}),
    ),
)


def limitations_for(
    *,
    force_field: str | None = None,
    polymer: str | None = None,
    shape: str | None = None,
    engine: str | None = None,
    audience: Literal["cli", "mcp", "assistant", "web"] | None = None,
) -> tuple[Limitation, ...]:
    """Limits relevant to an optional force field and polymer, in declared order."""
    return tuple(
        limit
        for limit in LIMITATIONS
        if limit.applies(
            force_field=force_field,
            polymer=polymer,
            shape=shape,
            engine=engine,
            audience=audience,
        )
    )


def limitations_for_request(  # noqa: PLR0913 - one keyword per request facet
    *,
    force_field: str | None,
    polymer: str | None,
    shape: str | None = None,
    engines: Iterable[str] = (),
    audience: Literal["cli", "mcp", "assistant", "web"] | None = None,
    general: bool = True,
) -> tuple[Limitation, ...]:
    """Limits that apply to one build request, in declared order.

    A request names several engines, so an engine-specific limit applies when
    any requested engine matches. A shape-specific limit is left out while the
    shape is unknown. With ``general`` false only the limits specific to this
    force field, polymer, shape or engine are returned.
    """
    selected_engines = frozenset(engines)
    return tuple(
        limit
        for limit in limitations_for(
            force_field=force_field,
            polymer=polymer,
            shape=shape,
            audience=audience,
        )
        if (general or limit.force_fields or limit.polymers or limit.shapes or limit.engines)
        and (shape is not None or not limit.shapes)
        and (not limit.engines or bool(limit.engines & selected_engines))
    )


def limitation_codes(
    *,
    force_field: str | None,
    polymer: str | None,
    shape: str | None = None,
    engines: Iterable[str] = (),
) -> list[str]:
    """Codes of the limits that are specific to this force field or polymer.

    General limits are left out: they apply to every build and are stated once
    in the MCP server instructions.
    """
    return [
        limit.code
        for limit in limitations_for_request(
            force_field=force_field,
            polymer=polymer,
            shape=shape,
            engines=engines,
            audience="mcp",
            general=False,
        )
    ]


def agent_instructions() -> str:
    """The short text an agent reads before calling any CelluloseForge tool."""
    lines = ["CelluloseForge limits to respect and never overstate:"]
    lines.extend(f"- {limit.summary}" for limit in LIMITATIONS if limit.general)
    lines.append(
        "Pre-flight, before every build: call list_capabilities with limits=true and the "
        "chosen polymer or force_field, and tell the user which limits apply to their request."
    )
    lines.append(
        "After every build: repeat the limits named in the build summary's limits field "
        "when you report the result."
    )
    return "\n".join(lines)


def render_text(limits: tuple[Limitation, ...]) -> str:
    """Plain-text listing for the command line."""
    return "\n".join(f"{limit.code}: {limit.summary}" for limit in limits)


def _scope(limit: Limitation) -> str:
    parts = [
        *sorted(limit.polymers),
        *sorted(limit.force_fields),
        *sorted(limit.shapes),
        *sorted(limit.engines),
    ]
    if limit.audiences != _ALL_AUDIENCES:
        parts.extend(sorted(limit.audiences))
    return ", ".join(parts) if parts else "all builds"


def render_markdown() -> str:
    """The generated body of ``docs/limitations.md``."""
    polymers = ", ".join(POLYMER_PROFILES)
    lines = [
        "# Limitations",
        "",
        "<!-- Generated from src/cellulose_forge/limitations.py by",
        "     `cellulose-forge limitations --markdown`; do not edit by hand. -->",
        "",
        "What CelluloseForge does not do, has not validated, or needs from the user. "
        "People and AI agents should read this before describing a build. "
        f"Polymers: {polymers}.",
        "",
        "The same list is available from the command line "
        "(`cellulose-forge limitations`, optionally `--force-field` or `--polymer`, "
        "`--json` for machine-readable output) and from the MCP server "
        "(`list_capabilities` with `limits=true`).",
        "",
        "## Stable refusal codes",
        "",
        "Selected CLI refusals begin with a stable code in square brackets. MCP returns "
        "the same value in its structured `code` field. The initial compatibility layer "
        "covers these categories; other refusals remain human-readable but uncoded.",
        "",
        "| Code | Meaning |",
        "|---|---|",
    ]
    lines.extend(f"| `{refusal.code}` | {refusal.summary} |" for refusal in REFUSALS)
    lines.extend(
        [
            "",
            "| Code | Applies to | Limitation |",
            "|---|---|---|",
        ]
    )
    lines.extend(f"| `{limit.code}` | {_scope(limit)} | {limit.summary} |" for limit in LIMITATIONS)
    return "\n".join(lines) + "\n"
