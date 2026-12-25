"""Local AI assistant that reviews requests and builds only after approval."""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any, TextIO

from cellulose_forge.limitations import (
    LIMITATIONS,
    POLARIZABLE_SCOPES,
    engine_display_name,
    limitations_for,
    polarizable_scope_text,
)
from cellulose_forge.mcp_server import schemas
from cellulose_forge.mcp_server.core import (
    CelluloseForgeMCP,
    ServerConfig,
    ToolError,
    ToolResponse,
    validate_arguments,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_TIMEOUT_SECONDS = 300.0
SCHEMA_VERSION = "1"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ASSISTANT_FORCE_FIELDS = schemas.FORCE_FIELDS

PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "request": schemas.BUILD_SCHEMA,
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["schema_version", "request", "assumptions", "questions"],
    "additionalProperties": False,
}

_POLARIZABLE_PROMPT_SCOPE = "; ".join(
    polarizable_scope_text(force_field) for force_field in POLARIZABLE_SCOPES
)

SYSTEM_PROMPT = f"""You explain a deterministically extracted CelluloseForge request as JSON.
Return only the supplied schema. Never emit commands or paths. Every request value is already
fixed by the schema; copy it exactly and do not add, remove, reinterpret or contradict any value.
Return empty assumptions and questions when the fixed request is complete. The proposal is
advisory and CelluloseForge validates it before execution. Polarizable runnable scope:
{_POLARIZABLE_PROMPT_SCOPE}. Never weaken these restrictions.
"""


@dataclass(frozen=True)
class AssistantProposal:
    """A model proposal that has passed the transport-neutral request schema."""

    request: dict[str, Any]
    assumptions: tuple[str, ...]
    questions: tuple[str, ...]
    model: str


class AssistantError(RuntimeError):
    """A safe, user-facing assistant failure."""


class AssistantClarificationError(AssistantError):
    """A turn whose meaning must be clarified before session state changes."""


class AssistantScopeError(AssistantError):
    """A safely interpreted request that is outside supported build scope."""


@dataclass
class ChatSession:
    """Explicit user statements accumulated during one local chat."""

    turns: list[str]
    fields: dict[str, Any] = dataclass_field(default_factory=dict)
    hydration_requested: bool = False
    dry_only_confirmed: bool = False
    awaiting_dry_confirmation: bool = False
    awaiting_polarizable_boundary: bool = False
    awaiting_restraint_selector: bool = False
    awaiting_restraint_force: bool = False
    history: list[str] = dataclass_field(default_factory=list)

    @property
    def prompt(self) -> str:
        """Return the complete request seen by the guarded proposal path."""
        return "\n".join(self.turns)

    def add(self, text: str) -> tuple[str, ...]:  # noqa: PLR0912, PLR0915
        """Merge one turn field-by-field, with the latest explicit value winning."""
        stripped = text.strip()
        if not stripped:
            return ()
        lowered = stripped.lower()
        named_force_fields = _named_force_fields(lowered)
        if len(named_force_fields) > 1:
            raise AssistantError("name only one force field per turn")
        ambiguous_engines = _ambiguous_engines(lowered)
        if ambiguous_engines:
            names = ", ".join(sorted(engine.upper() for engine in ambiguous_engines))
            raise AssistantClarificationError(f"Should output be written for {names}?")
        updates = _explicit_prompt_fields(stripped)
        notices: list[str] = []
        affirmative = re.fullmatch(r"(?:yes|yes please|please do|correct)", lowered) is not None
        if self.awaiting_dry_confirmation and re.fullmatch(
            r"(?:yes(?:,?\s+dry only)?|dry(?:\s+only)?|yes please)", lowered
        ):
            self.dry_only_confirmed = True
            self.awaiting_dry_confirmation = False
        if self.awaiting_polarizable_boundary and affirmative:
            updates["chain_boundary"] = "finite"
            self.awaiting_polarizable_boundary = False
        if self.awaiting_restraint_selector:
            contextual_layers = re.fullmatch(r"(?:the\s+)?layers?\s+(.+)", lowered)
            contextual_chains = re.fullmatch(r"(?:the\s+)?chains?\s+(.+)", lowered)
            contextual = contextual_layers or contextual_chains
            if contextual is not None:
                values = _integer_list(contextual.group(1))
                if values is None:
                    raise AssistantClarificationError("Which numeric chain or layer IDs?")
                field = "restrain_layers" if contextual_layers else "restrain_chains"
                updates.pop("layers", None)
                updates[field] = values
                self.awaiting_restraint_selector = False
        if self.awaiting_restraint_force and _NO_RESTRAINTS.search(lowered) is None:
            if "restraint_force" not in updates:
                force_answer = re.fullmatch(rf"{_FORCE_VALUES}(?:\s*kj.*)?", lowered)
                stated_force = (
                    _force_components(force_answer.groups())
                    if force_answer
                    else _stated_restraint_force(lowered)
                )
                if stated_force is None:
                    raise AssistantClarificationError(
                        "What numeric restraint force in kJ mol^-1 nm^-2 should be used? "
                        "Give one value, or three values for x, y and z."
                    )
                updates["restraint_force"] = stated_force
            self.awaiting_restraint_force = False
        else:
            updates.update(_short_answer_fields(lowered, {**self.fields, **updates}))
        if "restraint_force" in updates and not any(updates["restraint_force"]):
            raise AssistantClarificationError(
                "A restraint force of zero restrains nothing. Give a positive value in "
                "kJ mol^-1 nm^-2, or say 'no restraints'."
            )
        if _NO_RESTRAINTS.search(lowered) is not None:
            removed = [field for field in _RESTRAINT_FIELDS if field in self.fields]
            for field in _RESTRAINT_FIELDS:
                self.fields.pop(field, None)
                updates.pop(field, None)
            if removed:
                notices.append("position restraints removed")
            self.awaiting_restraint_selector = False
            self.awaiting_restraint_force = False
            self.turns = [
                turn
                for turn in self.turns
                if not set(_explicit_prompt_fields(turn)).intersection(_RESTRAINT_FIELDS)
            ]
        elif set(updates).intersection(_RESTRAINT_FIELDS):
            # A later explicit restraint request supersedes an earlier "no restraints"
            # turn. Keeping both in the model prompt would make the safety guard treat
            # the current request as contradictory even though session state is clear.
            self.turns = [
                turn for turn in self.turns if _NO_RESTRAINTS.search(turn.lower()) is None
            ]
        if re.search(r"\bwater\b|\bhydrat\w*\b|\bsolvat\w*\b", lowered):
            self.hydration_requested = True
        if "engines" in updates and "engines" in self.fields and not _requests_only_engine(lowered):
            updates["engines"] = list(dict.fromkeys([*self.fields["engines"], *updates["engines"]]))
        removed_engines = _removed_engines(lowered)
        if removed_engines:
            updates.pop("engines", None)
            if "engines" in self.fields:
                previous_engines = list(self.fields["engines"])
                remaining = [
                    engine for engine in self.fields["engines"] if engine not in removed_engines
                ]
                if remaining:
                    updates["engines"] = remaining
                else:
                    self.fields.pop("engines", None)
                    notices.append(f"engines changed from {previous_engines!r} to []")
        if "face" in updates and updates.get("shape", self.fields.get("shape")) != "slab":
            updates.pop("face")
        for name, value in updates.items():
            previous = self.fields.get(name)
            if previous is not None and previous != value:
                notices.append(f"{name} changed from {previous!r} to {value!r}")
            self.fields[name] = value
        if "shape" in updates:
            if updates["shape"] != "slab":
                self.fields.pop("face", None)
            if updates["shape"] != "fibril":
                self.fields.pop("fibril_model", None)
        self.turns.append(stripped)
        self.history.append(stripped)
        return tuple(notices)

    def summary(self) -> str:
        """Return every accepted turn and the settings currently in force."""
        if not self.history:
            return "No request has been entered yet."
        said = "\n".join(f"- {turn}" for turn in self.history)
        return f"You said:\n{said}\nCurrent settings:\n{json.dumps(self.fields, indent=2)}"

    def reset(self) -> None:
        """Forget the current request without ending the chat process."""
        self.turns.clear()
        self.history.clear()
        self.fields.clear()
        self.hydration_requested = False
        self.dry_only_confirmed = False
        self.awaiting_dry_confirmation = False
        self.awaiting_polarizable_boundary = False
        self.awaiting_restraint_selector = False
        self.awaiting_restraint_force = False


_RING_ATOM_NAMES = ["C1", "C2", "C3", "C4", "C5", "O5"]
_RESTRAINT_FIELDS = ("restrain_chains", "restrain_layers", "restrain_atom_names", "restraint_force")
_NO_RESTRAINTS = re.compile(
    r"\bunrestrained\b"
    r"|\b(?:no|not|never|without|don't|dont)\s+(?:\w+\s+){0,3}restrain"
    r"|\b(?:remove|drop|clear|cancel|delete)\s+(?:all\s+)?"
    r"(?:(?:the|those|these|any|my)\s+)?(?:position\s+)?restraints?\b"
    r"|\brestrain\w*\s+(?:nothing|none|no\s+\w+)\b"
)
_NUMBER = r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)"
# One isotropic force constant, or three components that are not the start of a
# longer run of numbers (for example "1000, 2 2 2 cells").
_FORCE_VALUES = rf"{_NUMBER}(?:[\s,]+{_NUMBER}[\s,]+{_NUMBER}(?![\s,]*\d))?"
_INDEX = r"(-?\s?[012])"
_FACE_SEPARATED = rf"{_INDEX}[\s,]+{_INDEX}[\s,]+{_INDEX}"
_FACE_PATTERNS = (
    # Most explicit first: parenthesised, then adjacent to a geometry noun.
    rf"\(\s*{_FACE_SEPARATED}\s*\)",
    rf"\(\s*{_INDEX}{_INDEX}{_INDEX}\s*\)",
    rf"\b(?:face|surface|plane|slab)\s*(?:of|=|:)?\s*{_FACE_SEPARATED}"
    rf"(?![\d.]|\s+(?:chains?|residues?|units?|layers?|cells?)\b)",
    rf"\b(?:face|surface|plane|slab)\s*(?:of|=|:)?\s*{_INDEX}{_INDEX}{_INDEX}"
    rf"(?![\d.]|\s+(?:chains?|residues?|units?|layers?|cells?)\b)",
    rf"(?<![\d.-]){_INDEX}{_INDEX}{_INDEX}\s+(?:face|surface|plane|slab)\b",
)
_INTEGER_LIST = r"(\d+(?:\s*(?:,\s*and|,|and|&|-|\u2011|\u2013|\u2014|\u2212|to|through)\s*\d+)*)"
_MISMATCH_MESSAGES = {
    "polymer": "assistant did not preserve the requested polymer",
    "allomorph": "assistant did not preserve the requested allomorph",
    "shape": "assistant did not preserve the requested shape",
    "cells": "assistant did not preserve the requested crystal repeats",
    "chain_boundary": "assistant did not preserve the requested chain boundary",
    "force_field": "assistant did not preserve the requested force field",
    "engines": "assistant did not preserve the requested MD engine",
    "degree_polymerization": "assistant did not preserve the requested degree of polymerization",
    "face": "assistant did not preserve the requested Miller face",
    "restrain_layers": "assistant did not preserve the requested restraint layers",
    "restrain_chains": "assistant did not preserve the requested restraint chains",
    "restrain_atom_names": "assistant did not preserve the requested atom selection",
    "restraint_force": "assistant did not preserve the requested restraint force",
    "fibril_model": "assistant did not preserve the requested fibril model",
}


def _is_negated(text: str, start: int) -> bool:
    """Whether a nearby prefix negates the matched option."""
    prefix = text[max(0, start - 48) : start]
    filler = r"(?:use|using|write|writing|the|a|an|any|only|files?|output|engine)"
    return (
        re.search(
            rf"\b(?:don't|dont|do not|not|no|without)\b(?:\s+{filler}){{0,4}}\s*$",
            prefix,
        )
        is not None
    )


def _requests_only_engine(lowered: str) -> bool:
    """Whether the turn explicitly replaces the engine set with one engine."""
    return (
        re.search(rf"\bonly\s+({'|'.join(map(re.escape, schemas.ENGINES))})\b", lowered) is not None
    )


def _engine_mention_classes(lowered: str) -> tuple[set[str], set[str], set[str]]:
    """Classify engine mentions as positive, negative, or ambiguous."""
    positive: set[str] = set()
    negative: set[str] = set()
    ambiguous: set[str] = set()
    filler = frozenset(
        {
            "use",
            "using",
            "write",
            "writing",
            "the",
            "a",
            "an",
            "any",
            "only",
            "file",
            "files",
            "output",
            "engine",
        }
    )
    directives = re.compile(r"\b(?:don't|dont|do not|not|no|without|drop|remove|exclude)\b")
    for engine in schemas.ENGINES:
        for match in re.finditer(rf"\b{re.escape(engine)}\b", lowered):
            if engine == "amber" and re.match(r"\s+force field\b", lowered[match.end() :]):
                continue
            clause = re.split(r"[.;,]|\b(?:and|but)\b", lowered[: match.start()])[-1]
            directive_matches = list(directives.finditer(clause))
            if not directive_matches:
                positive.add(engine)
                continue
            directive = directive_matches[-1]
            between = clause[directive.end() :]
            words = re.findall(r"[a-z]+", between)
            directive_tail = clause[directive.start() :]
            if re.match(
                r"(?:don't|dont|do not|not|no|without)\s+(?:\w+\s+){0,2}restraints?\b",
                directive_tail,
            ):
                positive.add(engine)
            elif all(word in filler for word in words):
                negative.add(engine)
            else:
                ambiguous.add(engine)
    return positive, negative, ambiguous


def _positive_matches(text: str, pattern: str) -> list[re.Match[str]]:
    """Return option matches that are not locally negated."""
    return [match for match in re.finditer(pattern, text) if not _is_negated(text, match.start())]


def _removed_engines(lowered: str) -> set[str]:
    """Engines directly negated or explicitly removed in one chat turn."""
    return _engine_mention_classes(lowered)[1]


def _ambiguous_engines(lowered: str) -> set[str]:
    """Engine mentions whose local negation scope is unclear."""
    return _engine_mention_classes(lowered)[2]


def _named_force_fields(lowered: str) -> list[str]:
    """Return distinct, positively requested force fields in textual order."""
    patterns = (
        (r"\bcharmm\s*36\b|\bcharmm36\b", "charmm36"),
        (r"\bglycam\b", "glycam"),
        (r"\bopenff\b|\bsage\b", "openff"),
        (r"\bopls[- ]aa[- ]sei\b", "opls-aa-sei"),
        (r"\bopls[- ]aa\b(?![- ]sei)|\bopls\b(?![- ]aa)", "opls-aa"),
        (r"\bdrude\b", "charmm-drude"),
        (r"\bamoeba\b", "amoeba"),
        (r"\bcoordinate[- ]only\b|\b(?:no|without\s+a)\s+force field\b", "none"),
    )
    found = [
        (match.start(), value)
        for pattern, value in patterns
        for match in _positive_matches(lowered, pattern)
    ]
    return list(dict.fromkeys(value for _, value in sorted(found)))


def _named_engines(lowered: str) -> list[str]:
    """Return positively requested engines, respecting 'only' and context."""
    only = re.search(rf"\bonly\s+({'|'.join(map(re.escape, schemas.ENGINES))})\b", lowered)
    if only:
        return [only.group(1)]
    positive = _engine_mention_classes(lowered)[0]
    return [engine for engine in schemas.ENGINES if engine in positive]


def _forbids_restraints(lowered: str) -> bool:
    """Whether the prompt asks for no restraints, or never mentions them."""
    mentioned = "restrain" in lowered or "ring atom" in lowered
    return not mentioned or _NO_RESTRAINTS.search(lowered) is not None


def _requested_face(lowered: str) -> list[int] | None:
    """The Miller face, or None when absent or ambiguous."""
    for pattern in _FACE_PATTERNS:
        match = re.search(pattern, lowered)
        if match:
            return [int(group.replace(" ", "")) for group in match.groups()]
    return None


def _integer_list(text: str) -> list[int] | None:
    """Expand "1, 2 and 3" or "2-4"; None when a range runs backwards."""
    values: list[int] = []
    separators = {"-", "\u2011", "\u2013", "\u2014", "\u2212", "to", "through"}
    tokens = re.findall(r"\d+|[-\u2011\u2013\u2014\u2212]|\b(?:to|through)\b", text)
    index = 0
    while index < len(tokens):
        if tokens[index] in separators:
            if not values or index + 1 >= len(tokens) or tokens[index + 1] in separators:
                return None
            end = int(tokens[index + 1])
            if end < values[-1]:
                return None
            values.extend(range(values[-1] + 1, end + 1))
            index += 2
        else:
            values.append(int(tokens[index]))
            index += 1
    return values if len(set(values)) == len(values) else None


def _explicit_prompt_fields(prompt: str) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    """Extract only unambiguous scientific fields for schema pinning."""
    lowered = prompt.lower()
    fields: dict[str, Any] = {}
    if re.search(r"\bchitin\b", lowered):
        fields["polymer"] = "chitin"
    elif re.search(r"\bmannan\b", lowered):
        fields["polymer"] = "mannan"
    elif re.search(r"\bcellulose(?:\b|(?=(?:ii|2)\b))", lowered):
        fields["polymer"] = "cellulose"

    allomorph_patterns = (
        (r"\bi\s*[- ]?alpha\b|\bi\u03b1\b", "I-alpha"),
        (r"\bi\s*[- ]?beta\b|\bi\u03b2\b", "I-beta"),
        (r"\biii\s*[- ]?i\b", "III-I"),
        (r"\bcellulose\s*(?:ii|2)\b", "II"),
        (r"\bchitin[- ]alpha\b|\balpha[- ]chitin\b", "alpha"),
        (r"\bchitin[- ]beta\b|\bbeta[- ]chitin\b", "beta"),
        (r"\bmannan\s+i\b", "I"),
    )
    for pattern, allomorph in allomorph_patterns:
        if re.search(pattern, lowered):
            fields["allomorph"] = allomorph
            break

    if re.search(r"\bunit[ -]cell\b", lowered):
        fields["shape"] = "unit-cell"
    elif re.search(r"\bfibril\b", lowered):
        fields["shape"] = "fibril"
    elif re.search(r"\bslab\b|\bsurface\b", lowered):
        fields["shape"] = "slab"
    elif re.search(r"\bbulk(?:\s+crystal)?\b", lowered):
        fields["shape"] = "bulk"
    elif re.search(r"\bcrystal\b", lowered):
        fields["shape"] = "crystal"

    cells_match = re.search(
        r"\b(\d+)\s*[x\u00d7]\s*(\d+)\s*[x\u00d7]\s*(\d+)\b"
        r"|\b(\d+)\s+(\d+)\s+(\d+)\s+cells?\b",
        lowered,
    )
    if cells_match:
        cell_values = cells_match.groups()[:3] if cells_match.group(1) else cells_match.groups()[3:]
        fields["cells"] = [int(value) for value in cell_values]
    if re.search(r"\bfinite(?:[ -]chain)?\b", lowered):
        fields["chain_boundary"] = "finite"
    elif re.search(r"\bperiodic[ -]chains?\b|\binfinite[ -]chains?\b", lowered):
        fields["chain_boundary"] = "periodic"

    force_fields = _named_force_fields(lowered)
    if len(force_fields) == 1:
        fields["force_field"] = force_fields[0]
    named_engines = _named_engines(lowered)
    if named_engines:
        fields["engines"] = named_engines
    dp_match = re.search(
        r"\b(?:dp|degree\s+of\s+polymeri[sz]ation)\s*(?:of|is|to|[-=:])?\s*(\d+)\b", lowered
    ) or re.search(r"\b(\d+)\s+(?:\w+\s+)?(?:residues|units)\s+(?:per|in\s+each)\s+chain", lowered)
    if dp_match:
        fields["degree_polymerization"] = int(dp_match.group(1))
    face = _requested_face(lowered)
    if face is not None and fields.get("shape") in {None, "slab"}:
        fields["face"] = face
    fibril_match = re.search(r"\b(18|24|36)[ -]chains?\s+(?:\w+\s+)?fibril\b", lowered)
    if fibril_match:
        fields["fibril_model"] = f"{fibril_match.group(1)}-chain"
    scalar_patterns = (
        ("layers", r"\b(\d+)\s+layers?\b"),
        ("chains_per_layer", r"\b(\d+)\s+chains?\s+per\s+layer\b"),
        ("slab_width", r"\bslab width\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)"),
        ("slab_thickness", r"\bslab thickness\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)"),
        ("slab_length", r"\bslab length\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)"),
        ("vacuum", r"\b(?:vacuum|vacuum gap)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)"),
        ("padding_x", r"\bpadding[- _]x\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)"),
        ("padding_y", r"\bpadding[- _]y\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)"),
        (
            "padding_longitudinal",
            r"\b(?:longitudinal padding|padding[- _]longitudinal)"
            r"\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)",
        ),
    )
    for field, pattern in scalar_patterns:
        match = re.search(pattern, lowered)
        if match:
            if field == "layers" and re.search(
                r"\b(?:restrain\w*|bottom|top|first|last)(?:\s+\w+){0,3}\s*$",
                lowered[max(0, match.start() - 40) : match.start()],
            ):
                continue
            number = float(match.group(1))
            fields[field] = int(number) if number.is_integer() else number
    unit_before_padding = (
        ("padding_x", r"\b(\d+(?:\.\d+)?)\s*(?:angstroms?|å|a)\s+(?:x|x-axis)\s+padding\b"),
        ("padding_y", r"\b(\d+(?:\.\d+)?)\s*(?:angstroms?|å|a)\s+(?:y|y-axis)\s+padding\b"),
        (
            "padding_longitudinal",
            r"\b(\d+(?:\.\d+)?)\s*(?:angstroms?|å|a)\s+longitudinal\s+padding\b",
        ),
    )
    for field, pattern in unit_before_padding:
        match = re.search(pattern, lowered)
        if match:
            number = float(match.group(1))
            fields[field] = int(number) if number.is_integer() else number
    o6_match = re.search(r"\bo6(?:\s+conformation)?\s*(?:is|=|:)?\s*(major|minor)\b", lowered)
    if o6_match:
        fields["o6_conformation"] = o6_match.group(1)
    if _forbids_restraints(lowered):
        return fields
    for field, noun in (("restrain_layers", "layers?"), ("restrain_chains", "chains?")):
        match = re.search(rf"\b{noun}\s+{_INTEGER_LIST}(?!\d|\s*(?:chains?|layers?)\b)", lowered)
        if match:
            restraint_values = _integer_list(match.group(1))
            if restraint_values:
                fields[field] = restraint_values
    if "ring atom" in lowered:
        fields["restrain_atom_names"] = list(_RING_ATOM_NAMES)
    elif "restrain" in lowered:
        names = []
        for match in re.finditer(r"\b(?:C[1-8]|O[1-7]|N2)\b", prompt.upper()):
            nearby = prompt.upper()[match.start() : match.end() + 16]
            if match.group() == "O6" and re.search(r"\b(?:CONFORMATION|MAJOR|MINOR)\b", nearby):
                continue
            names.append(match.group())
        if names:
            fields["restrain_atom_names"] = list(dict.fromkeys(names))
    stated_force = _stated_restraint_force(lowered)
    if stated_force is not None:
        fields["restraint_force"] = stated_force
    return fields


def _stated_restraint_force(lowered: str) -> list[float] | None:
    """Return a force constant introduced by the words "force" or "force constant"."""
    match = re.search(
        rf"\b(?:restraint\s+force(?:\s+constants?)?|force\s+constants?)"
        rf"\s*(?:of|is|=|:)?\s*{_FORCE_VALUES}",
        lowered,
    ) or re.search(rf"\bforce\s*(?:of|is|=|:)?\s*{_FORCE_VALUES}\s*kj", lowered)
    return _force_components(match.groups()) if match else None


def _force_components(groups: tuple[str | None, ...]) -> list[float]:
    """Return x, y and z force constants from one value or three."""
    first, second, third = groups[:3]
    if first is None:
        raise AssistantError("a restraint force value is required")
    if second is None or third is None:
        return [float(first)] * 3
    return [float(first), float(second), float(third)]


def _short_answer_fields(lowered: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Read a bare reply to a follow-up question for a value that is still missing.

    Only a reply that is nothing but the value is accepted, and only for a field
    the current shape needs and does not yet have.
    """
    shape = fields.get("shape")
    answer = lowered.strip(" .")
    if shape in {"slab", "fibril"} and "chain_boundary" not in fields:
        boundary = re.fullmatch(r"(finite|periodic|infinite)(?:[ -]chains?)?", answer)
        if boundary:
            return {"chain_boundary": "finite" if boundary.group(1) == "finite" else "periodic"}
    if shape == "slab" and "face" not in fields:
        face = re.fullmatch(rf"\(?\s*{_INDEX}[\s,]*{_INDEX}[\s,]*{_INDEX}\s*\)?", answer)
        if face:
            return {"face": [int(group.replace(" ", "")) for group in face.groups()]}
    if shape in {"bulk", "crystal"} and "cells" not in fields:
        cells = re.fullmatch(r"(\d+)[\s,x\u00d7]+(\d+)[\s,x\u00d7]+(\d+)", answer)
        if cells:
            return {"cells": [int(group) for group in cells.groups()]}
    if shape == "fibril" and not {"fibril_model", "fibril_profile"}.intersection(fields):
        model = re.fullmatch(r"(18|24|36)(?:[ -]?chains?)?", answer)
        if model:
            return {"fibril_model": f"{model.group(1)}-chain"}
    return {}


def _require_prompt_alignment(  # noqa: PLR0912
    prompt: str,
    request: Mapping[str, Any],
    *,
    explicit_fields: Mapping[str, Any] | None = None,
) -> None:
    """Refuse silent omissions, field swaps and anything the user did not ask for."""
    lowered = prompt.lower()
    explicit = (
        dict(explicit_fields) if explicit_fields is not None else _explicit_prompt_fields(prompt)
    )
    for field, expected in explicit.items():
        if request.get(field) != expected:
            raise AssistantError(_MISMATCH_MESSAGES[field])
    invented = set(request).difference(explicit)
    if invented:
        restraints = sorted(invented.intersection(_RESTRAINT_FIELDS))
        if restraints:
            raise AssistantError(
                "assistant invented restraints that the user did not request: "
                + ", ".join(restraints)
            )
        raise AssistantError(
            "assistant invented fields that the user did not request: "
            + ", ".join(sorted(invented))
        )
    present = [field for field in _RESTRAINT_FIELDS if field in request]
    if not present:
        return
    if _forbids_restraints(lowered):
        raise AssistantError("assistant invented restraints that the user did not request")
    # A restraint field is acceptable only when the prompt states it. Selectors
    # must be pinned; atom names must appear in the prompt; a force constant
    # must be accompanied by the word "force" or its unit.
    for field in present:
        if field in explicit:
            continue
        if field == "restrain_atom_names":
            stated = set(re.findall(r"[a-z][a-z0-9]{0,3}", lowered))
            if all(name.lower() in stated for name in request[field]):
                continue
        if field == "restraint_force" and re.search(r"\bforce\b|kj", lowered):
            continue
        raise AssistantError(
            f"assistant invented restraints that the user did not request: {field}"
        )
    if "restrain_chains" in request and "restrain_layers" in request:
        raise AssistantError("assistant selected both restraint chains and restraint layers")
    if "restrain_chains" not in request and "restrain_layers" not in request:
        raise AssistantError("assistant proposed restraints without selecting chains or layers")


def _proposal_schema_for_prompt(
    prompt: str, *, explicit_fields: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Pin stated fields and withhold restraint fields the user did not ask for.

    The model can then neither omit or reassign a stated value nor emit a
    restraint the prompt does not call for. ``_require_prompt_alignment``
    checks the same rules again on the returned proposal.
    """
    schema = copy.deepcopy(PROPOSAL_SCHEMA)
    request_schema = schema["properties"]["request"]
    explicit = (
        dict(explicit_fields) if explicit_fields is not None else _explicit_prompt_fields(prompt)
    )
    for field in set(request_schema["properties"]).difference(explicit):
        request_schema["properties"].pop(field)
    for field, value in explicit.items():
        request_schema["properties"][field] = {"const": value}
        if field not in request_schema["required"]:
            request_schema["required"].append(field)
    return schema


def _code_owned_fields(explicit: Mapping[str, Any]) -> dict[str, Any]:
    """Return pinned numeric-list values that code, not the model, writes.

    Some small local models stall under constrained decoding when a nested
    numeric array such as a Miller face or restraint force is required. These
    values are already extracted deterministically, so the model is never asked
    to echo them.
    """
    return {
        field: copy.deepcopy(value)
        for field, value in explicit.items()
        if isinstance(value, list)
        and value
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    }


def _transport_schema(schema: Mapping[str, Any], withheld: Mapping[str, Any]) -> dict[str, Any]:
    """Return the pinned schema without the fields that code merges afterwards."""
    transport = copy.deepcopy(dict(schema))
    request_schema = transport["properties"]["request"]
    for field in withheld:
        request_schema["properties"].pop(field, None)
    request_schema["required"] = [
        field for field in request_schema["required"] if field not in withheld
    ]
    return transport


def _preflight_questions(
    prompt: str,
    *,
    explicit_fields: Mapping[str, Any] | None = None,
    dry_only_confirmed: bool = False,
) -> tuple[str, ...]:
    """Questions that must be answered before asking a model for a proposal."""
    lowered = prompt.lower()
    explicit = (
        dict(explicit_fields) if explicit_fields is not None else _explicit_prompt_fields(prompt)
    )
    questions = [
        f"Should {engine.upper()} output be written?"
        for engine in sorted(_ambiguous_engines(lowered))
    ]
    if "allomorph" not in explicit:
        questions.append("Which cellulose, chitin or mannan allomorph should be built?")
    if "shape" not in explicit:
        questions.append("Which shape should be built: unit cell, bulk, crystal, slab or fibril?")
    if explicit_fields is None and len(_named_force_fields(lowered)) > 1:
        questions.append("Which one of the named force fields should be used?")
    force_field = explicit.get("force_field")
    engines = explicit.get("engines", [])
    polarizable_scope = POLARIZABLE_SCOPES.get(str(force_field))
    if polarizable_scope is not None and not engines:
        choices = ", ".join(
            engine_display_name(engine) for engine in sorted(polarizable_scope.engines)
        )
        questions.append(f"Which engine should the {force_field} build target: {choices}?")
    if polarizable_scope is not None and "chain_boundary" not in explicit:
        boundaries = sorted(polarizable_scope.chain_boundaries)
        if boundaries == ["finite"]:
            questions.append(
                "Polarizable runnable builds currently require finite chains; "
                "should chain_boundary be finite?"
            )
        else:
            choices = ", ".join(boundaries)
            questions.append(
                "Polarizable runnable builds currently require these chain boundaries: "
                f"{choices}. Which should be used?"
            )
    restraint_selectors = {"restrain_chains", "restrain_layers"}.intersection(explicit)
    if not _forbids_restraints(lowered):
        if not restraint_selectors:
            questions.append("Which chain IDs or layer IDs should be restrained?")
        elif "restraint_force" not in explicit:
            questions.append("What restraint force in kJ mol^-1 nm^-2 should be used?")
    if not dry_only_confirmed and re.search(r"\bwater\b|\bhydrat\w*\b|\bsolvat\w*\b", lowered):
        questions.append(
            "Hydration is not part of the current CelluloseForge build schema; "
            "should this request generate only the dry cellulose structure?"
        )
    return tuple(questions)


def _buildability_questions(request: Mapping[str, Any]) -> tuple[str, ...]:  # noqa: PLR0912
    """Return what the builder still needs before a proposal can be approved.

    Each question mirrors a requirement the CelluloseForge CLI enforces, so a
    proposal shown for approval is not refused for a missing value.
    """
    shape = request.get("shape")
    boundary = request.get("chain_boundary")
    force_field = request.get("force_field")
    has_force_field = force_field not in {None, "none"}
    questions: list[str] = []
    if shape in {"bulk", "crystal"} and "cells" not in request:
        questions.append(
            "How many unit-cell repeats along a, b and c should be used, for example 2x2x2?"
        )
    if shape == "slab":
        if "face" not in request:
            questions.append("Which crystal face should the slab expose, for example face 110?")
        if not {"chains_per_layer", "slab_width"}.intersection(request):
            questions.append("How many chains per layer, or what slab width, should be used?")
        if not {"layers", "slab_thickness"}.intersection(request):
            questions.append("How many layers, or what slab thickness, should be used?")
        if not {"degree_polymerization", "slab_length"}.intersection(request):
            questions.append(
                "What degree of polymerization, or what slab length, should be used "
                "(for example DP 12)?"
            )
    if shape == "fibril":
        if not {"fibril_model", "fibril_profile"}.intersection(request):
            questions.append("Which fibril model should be used: 18-chain, 24-chain or 36-chain?")
        if "degree_polymerization" not in request:
            questions.append("What degree of polymerization should be used (for example DP 12)?")
    if shape in {"slab", "fibril"}:
        if boundary is None:
            questions.append("Should the chains be finite or periodic along the chain axis?")
        elif boundary == "finite" and has_force_field and "padding_longitudinal" not in request:
            questions.append(
                "What longitudinal padding in angstrom should separate the chain ends?"
            )
    if not has_force_field and set(request).intersection(_RESTRAINT_FIELDS):
        questions.append(
            "Position restraints need a force field. Which force field should be used, "
            "or should the restraints be removed?"
        )
    return tuple(questions)


def _string_list(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AssistantError(f"assistant returned an invalid {field} list")
    return tuple(value)


def _validate_polarizable_request(fields: Mapping[str, Any]) -> None:
    """Refuse polarizable combinations that cannot produce runnable output."""
    force_field = fields.get("force_field")
    if not isinstance(force_field, str) or force_field not in POLARIZABLE_SCOPES:
        return
    scope = POLARIZABLE_SCOPES[force_field]
    polymer = fields.get("polymer", "cellulose")
    if polymer not in scope.polymers:
        raise AssistantScopeError(
            f"{force_field} currently supports only: {', '.join(sorted(scope.polymers))}"
        )
    engines = set(fields.get("engines", []))
    if engines.difference(scope.engines):
        raise AssistantScopeError(
            f"{force_field} supports only these runnable engines: "
            f"{', '.join(sorted(scope.engines))}"
        )
    boundary = fields.get("chain_boundary")
    if boundary is not None and boundary not in scope.chain_boundaries:
        raise AssistantScopeError(
            f"{force_field} periodic-chain output is not runnable through the assistant; "
            "use finite chains"
        )
    shape = fields.get("shape")
    if shape is not None and shape not in scope.shapes:
        raise AssistantScopeError(
            f"{force_field} runnable assistant builds are: {', '.join(sorted(scope.shapes))}"
        )


def validate_proposal(value: Mapping[str, Any], *, model: str) -> AssistantProposal:
    """Validate model output without constructing or writing a molecular system."""
    if set(value) != {"schema_version", "request", "assumptions", "questions"}:
        raise AssistantError("assistant returned unexpected proposal fields")
    if value.get("schema_version") != SCHEMA_VERSION:
        raise AssistantError("assistant returned an unsupported schema version")
    request_value = value.get("request")
    if not isinstance(request_value, Mapping):
        raise AssistantError("assistant returned an invalid build request")
    try:
        request = validate_arguments(schemas.BUILD_SCHEMA, request_value)
    except ToolError as error:
        raise AssistantError(error.message) from error
    force_field = request.get("force_field", "none")
    if force_field not in ASSISTANT_FORCE_FIELDS:
        raise AssistantError(f"assistant force field is not enabled yet: {force_field}")
    # Output location, overwrite and response detail are never the model's to choose.
    for control in ("output", "overwrite", "detail"):
        request.pop(control, None)
    return AssistantProposal(
        request=request,
        assumptions=_string_list(value.get("assumptions"), "assumptions"),
        questions=_string_list(value.get("questions"), "questions"),
        model=model,
    )


def propose_with_ollama(  # noqa: PLR0913
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    allow_remote: bool = False,
    explicit_fields: Mapping[str, Any] | None = None,
    dry_only_confirmed: bool = False,
    require_buildable: bool = False,
) -> AssistantProposal:
    """Ask a local Ollama server for one schema-constrained proposal.

    With ``require_buildable``, values the builder would refuse without are
    asked for before the model is contacted.
    """
    if not prompt.strip():
        raise AssistantError("a non-empty request is required")
    host = urllib.parse.urlsplit(base_url).hostname
    if not allow_remote and host not in _LOOPBACK_HOSTS:
        raise AssistantError("the Ollama endpoint must be local (127.0.0.1, localhost or ::1)")
    explicit = (
        dict(explicit_fields) if explicit_fields is not None else _explicit_prompt_fields(prompt)
    )
    _validate_polarizable_request(explicit)
    unsupported_force_field = explicit.get("force_field")
    if unsupported_force_field not in (None, *ASSISTANT_FORCE_FIELDS):
        raise AssistantError(f"assistant force field is not enabled yet: {unsupported_force_field}")
    questions = _preflight_questions(
        prompt,
        explicit_fields=explicit_fields,
        dry_only_confirmed=dry_only_confirmed,
    )
    if not questions and require_buildable:
        questions = _buildability_questions(explicit)
    if questions:
        return AssistantProposal(
            request=explicit,
            assumptions=(),
            questions=questions,
            model=model,
        )
    code_owned = _code_owned_fields(explicit)
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": _transport_schema(
            _proposal_schema_for_prompt(prompt, explicit_fields=explicit_fields), code_owned
        ),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise AssistantError(f"cannot use local Ollama: {error}") from error
    try:
        content = payload["message"]["content"]
        value = json.loads(content)
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise AssistantError("Ollama returned an invalid response") from error
    if not isinstance(value, Mapping):
        raise AssistantError("Ollama returned a non-object proposal")
    if code_owned:
        model_request = value.get("request")
        if not isinstance(model_request, Mapping):
            raise AssistantError("Ollama returned a proposal without a request object")
        value = {**value, "request": {**model_request, **code_owned}}
    proposal = validate_proposal(value, model=model)
    _require_prompt_alignment(prompt, proposal.request, explicit_fields=explicit_fields)
    # Deterministic preflight owns required questions. Model-written questions
    # are advisory and must never hide a complete, schema-pinned proposal.
    return AssistantProposal(proposal.request, (), (), proposal.model)


def _proposal_payload(proposal: AssistantProposal) -> dict[str, Any]:
    """Return the stable representation shown in the conversation."""
    engines = frozenset(proposal.request.get("engines", []))
    return {
        "schema_version": SCHEMA_VERSION,
        "request": proposal.request,
        "assumptions": proposal.assumptions,
        "questions": proposal.questions,
        "model": proposal.model,
        "status": "awaiting_explicit_approval",
        # Deterministic, from the declared registry: never written by the model.
        "limitations": [
            limit.summary
            for limit in limitations_for(
                force_field=str(proposal.request.get("force_field", "none")),
                polymer=str(proposal.request.get("polymer", "cellulose")),
                shape=(str(proposal.request["shape"]) if "shape" in proposal.request else None),
                audience="assistant",
            )
            if not limit.general
            if not limit.engines or bool(limit.engines & engines)
        ],
    }


def run_chat(  # noqa: PLR0912, PLR0913, PLR0915
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    allow_remote: bool = False,
    workspace: Path | None = None,
    server_config: ServerConfig | None = None,
    build_service: CelluloseForgeMCP | None = None,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> int:
    """Run the stateful assistant and execute only an explicitly approved proposal."""
    source = input_stream or sys.stdin
    sink = output_stream or sys.stdout
    session = ChatSession(turns=[])
    pending_proposal: AssistantProposal | None = None
    config = server_config or ServerConfig(
        workspace=(workspace or (Path.cwd() / "cellulose-forge-builds"))
    )
    print("CelluloseForge Assistant", file=sink)
    print(f"Local model: {model}", file=sink)
    print("Describe the system you want. I will ask for anything missing.", file=sink)
    print("No files are written until you approve a validated proposal.", file=sink)
    print("General limits:", file=sink)
    for limit in LIMITATIONS:
        if limit.general:
            print(f"- {limit.summary}", file=sink)
    print("Use /limits after describing a build for request-specific limits.", file=sink)
    print("Commands: /show, /limits, /reset, /help, /quit", file=sink)
    while True:
        if source is sys.stdin:
            print("\nYou> ", end="", flush=True, file=sink)
        line = source.readline()
        if not line:
            print("\nChat ended.", file=sink)
            return 0
        text = line.strip()
        if not text:
            continue
        command = text.lower()
        approval_command = command.rstrip(".!").strip()
        if command in {"/quit", "/exit", "quit", "exit"}:
            print("Chat ended.", file=sink)
            return 0
        if re.fullmatch(r"(?:hi|hello|hey)[\s!.]*", command):
            print(
                "Hello! Tell me what cellulose, chitin or mannan system you would like to build.",
                file=sink,
            )
            continue
        if command == "/help":
            print(
                "Describe a build and answer follow-up questions naturally. "
                "Use /show to inspect remembered text, /limits to list what "
                "CelluloseForge does not do or has not validated, /reset to start "
                "over, or /quit to leave.",
                file=sink,
            )
            continue
        if command == "/reset":
            session.reset()
            pending_proposal = None
            print("Request cleared. What would you like to build?", file=sink)
            continue
        if command == "/limits":
            selected = {
                "force_field": session.fields.get("force_field"),
                "polymer": session.fields.get("polymer"),
                "shape": session.fields.get("shape"),
            }
            session_engines = frozenset(session.fields.get("engines", []))
            if not any(selected.values()) and not session_engines:
                limits = tuple(
                    limit
                    for limit in LIMITATIONS
                    if limit.general or limit.code == "assistant_explicit_approval"
                )
            else:
                if selected["force_field"] is None:
                    selected["force_field"] = "none"
                limits = tuple(
                    limit
                    for limit in limitations_for(**selected, audience="assistant")
                    if not limit.engines or bool(limit.engines & session_engines)
                )
            for limit in limits:
                print(f"- {limit.summary}", file=sink)
            continue
        if command == "/show":
            print(session.summary(), file=sink)
            continue
        if text.startswith("/"):
            print(f"Unknown command: {text}. Use /help for available commands.", file=sink)
            continue
        if pending_proposal is not None:
            if approval_command in {
                "yes",
                "yes please",
                "y",
                "ok",
                "okay",
                "build",
                "build it",
                "approve",
                "approved",
                "sure, go ahead",
            }:
                if build_service is None:
                    build_service = CelluloseForgeMCP(config)
                response: ToolResponse = build_service.call("build", pending_proposal.request)
                if response.is_error:
                    print(f"Build was not completed: {response.text}", file=sink)
                    print("The validated proposal is still awaiting approval.", file=sink)
                else:
                    print("Build completed successfully.", file=sink)
                    print(response.text, file=sink)
                    print(json.dumps(response.structured, indent=2), file=sink)
                    pending_proposal = None
                    session.reset()
                    print("Use /quit to leave, or describe another system.", file=sink)
                continue
            if approval_command in {"no", "cancel", "do not build", "don't build"}:
                pending_proposal = None
                print("Build cancelled. The request remains available for corrections.", file=sink)
                continue
            pending_proposal = None
            print("Proposal not built; applying your requested correction.", file=sink)
        snapshot = copy.deepcopy(session)
        try:
            notices = session.add(text)
            proposal = propose_with_ollama(
                session.prompt,
                model=model,
                base_url=base_url,
                allow_remote=allow_remote,
                explicit_fields=session.fields,
                dry_only_confirmed=session.dry_only_confirmed,
                require_buildable=True,
            )
            if not proposal.questions:
                buildability_questions = _buildability_questions(proposal.request)
                if buildability_questions:
                    proposal = AssistantProposal(
                        proposal.request,
                        proposal.assumptions,
                        buildability_questions,
                        proposal.model,
                    )
        except AssistantClarificationError as clarification:
            session = snapshot
            print("I need a little more information:", file=sink)
            print(f"- {clarification}", file=sink)
            continue
        except AssistantScopeError as error:
            session = snapshot
            print(f"That request is outside the supported scope: {error}", file=sink)
            print(
                "Choose a supported option; the earlier request was kept.",
                file=sink,
            )
            continue
        except AssistantError as error:
            session = snapshot
            print(f"I could not safely interpret that request: {error}", file=sink)
            if "404" in str(error) or "not found" in str(error).lower():
                print(f"Install the model with: ollama pull {model}", file=sink)
            elif "connection" in str(error).lower() or "refused" in str(error).lower():
                print("Start the Ollama application, then try again.", file=sink)
            else:
                print("Please rephrase that turn; the earlier request was kept.", file=sink)
            continue
        for notice in notices:
            print(f"Updated: {notice}.", file=sink)
        if proposal.questions:
            session.awaiting_dry_confirmation = any(
                "Hydration" in question for question in proposal.questions
            )
            session.awaiting_polarizable_boundary = any(
                "chain_boundary" in question for question in proposal.questions
            )
            session.awaiting_restraint_selector = any(
                "chain IDs or layer IDs" in question for question in proposal.questions
            )
            session.awaiting_restraint_force = any(
                "restraint force" in question.lower() for question in proposal.questions
            )
            print("I need a little more information:", file=sink)
            for question in proposal.questions:
                print(f"- {question}", file=sink)
            continue
        pending_proposal = proposal
        print("Here is the validated proposal. No files have been written:", file=sink)
        print(json.dumps(_proposal_payload(proposal), indent=2), file=sink)
        print("Type 'yes' to build it, 'no' to cancel, or describe a correction.", file=sink)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with CelluloseForge using local Ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument(
        "--allow-remote-ollama",
        action="store_true",
        help="permit a non-local --ollama-url; the request text then leaves this machine",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd() / "cellulose-forge-builds",
        help="directory in which approved builds are created",
    )
    parser.add_argument("--charmm-parameter-file", type=Path)
    parser.add_argument("--charmm-force-field-directory", type=Path)
    parser.add_argument("--drude-toppar-directory", type=Path)
    parser.add_argument("--amoeba-source-directory", type=Path)
    parser.add_argument("--openmm-python")
    parser.add_argument("--parmed-python")
    parser.add_argument("--tleap-executable", default="tleap")
    parser.add_argument("--namd-executable", default="namd3")
    parser.add_argument("--build-timeout", type=float, default=3600.0)
    args = parser.parse_args(argv)
    config = ServerConfig(
        workspace=args.workspace,
        charmm_parameter_file=args.charmm_parameter_file,
        charmm_force_field_directory=args.charmm_force_field_directory,
        drude_toppar_directory=args.drude_toppar_directory,
        amoeba_source_directory=args.amoeba_source_directory,
        tleap_executable=args.tleap_executable,
        parmed_python=args.parmed_python,
        openmm_python=args.openmm_python,
        namd_executable=args.namd_executable,
        build_timeout_seconds=args.build_timeout,
    )
    return run_chat(
        model=args.model,
        base_url=args.ollama_url,
        allow_remote=args.allow_remote_ollama,
        server_config=config,
    )


if __name__ == "__main__":
    raise SystemExit(main())
