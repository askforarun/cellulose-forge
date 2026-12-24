"""Local AI assistant that proposes, but never executes, build requests."""

from __future__ import annotations

import argparse
import copy
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cellulose_forge.mcp_server import schemas
from cellulose_forge.mcp_server.core import ToolError, validate_arguments

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_TIMEOUT_SECONDS = 300.0
SCHEMA_VERSION = "1"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ASSISTANT_FORCE_FIELDS = ("none", "glycam", "charmm36", "openff", "opls-aa", "opls-aa-sei")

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

SYSTEM_PROMPT = """You explain a deterministically extracted CelluloseForge request as JSON.
Return only the supplied schema. Never emit commands or paths. Every request value is already
fixed by the schema; copy it exactly. Use questions only for unresolved choices and assumptions
only for facts that are explicitly represented in request. The proposal is advisory and will be
validated by CelluloseForge before execution.
Initially supported force fields are: none, glycam, charmm36, openff, opls-aa, opls-aa-sei.
Preserve every explicitly stated setting in request. DP means degree_polymerization.
Never add restraints unless the user explicitly requests restraints.
Use either restrain_layers or restrain_chains, never both, and only the one the user named.
Omit restraint_force unless the user states a force constant.
A phrase such as "36-chain fibril" means fibril_model="36-chain".
A Miller face such as (110), 110, or 1 1 0 means face=[1,1,0], never slab_length.
"Ring atoms" means restrain_atom_names=["C1","C2","C3","C4","C5","O5"].
Example: "finite I-beta 110 slab DP 12, layers 2 and 3, ring atoms" maps to
shape="slab", allomorph="I-beta", face=[1,1,0], chain_boundary="finite",
degree_polymerization=12, restrain_layers=[2,3], and those six restrain_atom_names.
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


_RING_ATOM_NAMES = ["C1", "C2", "C3", "C4", "C5", "O5"]
_RESTRAINT_FIELDS = ("restrain_chains", "restrain_layers", "restrain_atom_names", "restraint_force")
_NO_RESTRAINTS = re.compile(
    r"\bunrestrained\b"
    r"|\b(?:no|not|never|without|don't|dont)\s+(?:\w+\s+){0,3}restrain"
    r"|\brestrain\w*\s+(?:nothing|none|no\s+\w+)\b"
)
_INDEX = r"(-?\s?[012])"
_FACE_SEPARATED = rf"{_INDEX}[\s,]+{_INDEX}[\s,]+{_INDEX}"
_FACE_PATTERNS = (
    # Most explicit first: parenthesised, then adjacent to the word "face".
    rf"\(\s*{_FACE_SEPARATED}\s*\)",
    rf"\(\s*{_INDEX}{_INDEX}{_INDEX}\s*\)",
    rf"\bface\s*(?:of|=|:)?\s*{_FACE_SEPARATED}(?![\d.])",
    rf"\bface\s*(?:of|=|:)?\s*{_INDEX}{_INDEX}{_INDEX}(?![\d.])",
    rf"(?<![\d.-]){_INDEX}{_INDEX}{_INDEX}\s+(?:face|surface|plane|slab)\b",
)
_BARE_FACE = re.compile(r"(?<![\w.-])([012])([012])([012])(?![\w.])")
_INTEGER_LIST = r"(\d+(?:\s*(?:,\s*and|,|and|&|-|to|through)\s*\d+)*)"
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


def _positive_matches(text: str, pattern: str) -> list[re.Match[str]]:
    """Return option matches that are not locally negated."""
    return [match for match in re.finditer(pattern, text) if not _is_negated(text, match.start())]


def _named_force_fields(lowered: str) -> list[str]:
    """Return distinct, positively requested force fields in textual order."""
    patterns = (
        (r"\bcharmm\s*36\b|\bcharmm36\b", "charmm36"),
        (r"\bglycam\b", "glycam"),
        (r"\bopenff\b|\bsage\b", "openff"),
        (r"\bopls[- ]aa[- ]sei\b", "opls-aa-sei"),
        (r"\bopls[- ]aa\b|\bopls\b", "opls-aa"),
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
    found: list[tuple[int, str]] = []
    for engine in schemas.ENGINES:
        for match in _positive_matches(lowered, rf"\b{re.escape(engine)}\b"):
            if engine == "amber" and re.match(r"\s+force field\b", lowered[match.end() :]):
                continue
            found.append((match.start(), engine))
    return list(dict.fromkeys(engine for _, engine in sorted(found)))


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
    bare = {match.groups() for match in _BARE_FACE.finditer(lowered)}
    if len(bare) == 1:
        return [int(group) for group in bare.pop()]
    return None


def _integer_list(text: str) -> list[int] | None:
    """Expand "1, 2 and 3" or "2-4"; None when a range runs backwards."""
    values: list[int] = []
    tokens = re.findall(r"\d+|-|to|through", text)
    index = 0
    while index < len(tokens):
        if tokens[index] in {"-", "to", "through"}:
            end = int(tokens[index + 1])
            if not values or end < values[-1]:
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
    elif re.search(r"\bcellulose\b", lowered):
        fields["polymer"] = "cellulose"

    allomorph_patterns = (
        (r"\bi\s*[- ]?alpha\b|\bi\u03b1\b", "I-alpha"),
        (r"\bi\s*[- ]?beta\b|\bi\u03b2\b", "I-beta"),
        (r"\biii\s*[- ]?i\b", "III-I"),
        (r"\bcellulose\s+ii\b", "II"),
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
        r"\b(?:dp|degree\s+of\s+polymeri[sz]ation)\s*(?:of|is|[-=:])?\s*(\d+)\b", lowered
    ) or re.search(r"\b(\d+)\s+(?:\w+\s+)?(?:residues|units)\s+(?:per|in\s+each)\s+chain", lowered)
    if dp_match:
        fields["degree_polymerization"] = int(dp_match.group(1))
    if fields.get("shape") == "slab":
        face = _requested_face(lowered)
        if face is not None:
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
    force_match = re.search(
        r"\brestraint\s+force\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)"
        r"|\bforce\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)\s*kj\b",
        lowered,
    )
    if force_match:
        force = float(force_match.group(1) or force_match.group(2))
        fields["restraint_force"] = [force, force, force]
    return fields


def _require_prompt_alignment(  # noqa: PLR0912
    prompt: str, request: Mapping[str, Any]
) -> None:
    """Refuse silent omissions, field swaps and anything the user did not ask for."""
    lowered = prompt.lower()
    explicit = _explicit_prompt_fields(prompt)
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


def _proposal_schema_for_prompt(prompt: str) -> dict[str, Any]:
    """Pin stated fields and withhold restraint fields the user did not ask for.

    The model can then neither omit or reassign a stated value nor emit a
    restraint the prompt does not call for. ``_require_prompt_alignment``
    checks the same rules again on the returned proposal.
    """
    schema = copy.deepcopy(PROPOSAL_SCHEMA)
    request_schema = schema["properties"]["request"]
    explicit = _explicit_prompt_fields(prompt)
    for field in set(request_schema["properties"]).difference(explicit):
        request_schema["properties"].pop(field)
    for field, value in explicit.items():
        request_schema["properties"][field] = {"const": value}
        if field not in request_schema["required"]:
            request_schema["required"].append(field)
    return schema


def _preflight_questions(prompt: str) -> tuple[str, ...]:
    """Questions that must be answered before asking a model for a proposal."""
    lowered = prompt.lower()
    explicit = _explicit_prompt_fields(prompt)
    questions: list[str] = []
    if "allomorph" not in explicit:
        questions.append("Which cellulose, chitin or mannan allomorph should be built?")
    if "shape" not in explicit:
        questions.append("Which shape should be built: unit cell, bulk, crystal, slab or fibril?")
    if len(_named_force_fields(lowered)) > 1:
        questions.append("Which one of the named force fields should be used?")
    if not _forbids_restraints(lowered) and not {
        "restrain_chains",
        "restrain_layers",
    }.intersection(explicit):
        questions.append("Which chain IDs or layer IDs should be restrained?")
    if re.search(r"\bwater\b|\bhydrat\w*\b|\bsolvat\w*\b", lowered):
        questions.append(
            "Hydration is not part of the current CelluloseForge build schema; "
            "should this request generate only the dry cellulose structure?"
        )
    return tuple(questions)


def _string_list(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AssistantError(f"assistant returned an invalid {field} list")
    return tuple(value)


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


def propose_with_ollama(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    allow_remote: bool = False,
) -> AssistantProposal:
    """Ask a local Ollama server for one schema-constrained proposal."""
    if not prompt.strip():
        raise AssistantError("a non-empty request is required")
    host = urllib.parse.urlsplit(base_url).hostname
    if not allow_remote and host not in _LOOPBACK_HOSTS:
        raise AssistantError("the Ollama endpoint must be local (127.0.0.1, localhost or ::1)")
    explicit = _explicit_prompt_fields(prompt)
    unsupported_force_field = explicit.get("force_field")
    if unsupported_force_field not in (None, *ASSISTANT_FORCE_FIELDS):
        raise AssistantError(f"assistant force field is not enabled yet: {unsupported_force_field}")
    questions = _preflight_questions(prompt)
    if questions:
        return AssistantProposal(
            request=_explicit_prompt_fields(prompt),
            assumptions=(),
            questions=questions,
            model=model,
        )
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": _proposal_schema_for_prompt(prompt),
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
    proposal = validate_proposal(value, model=model)
    _require_prompt_alignment(prompt, proposal.request)
    return proposal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Propose a CelluloseForge build with local Ollama")
    parser.add_argument("prompt", help="natural-language build request")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument(
        "--allow-remote-ollama",
        action="store_true",
        help="permit a non-local --ollama-url; the request text then leaves this machine",
    )
    args = parser.parse_args(argv)
    try:
        proposal = propose_with_ollama(
            args.prompt,
            model=args.model,
            base_url=args.ollama_url,
            allow_remote=args.allow_remote_ollama,
        )
    except AssistantError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "request": proposal.request,
                "assumptions": proposal.assumptions,
                "questions": proposal.questions,
                "model": proposal.model,
                "status": "proposal_only_not_executed",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
