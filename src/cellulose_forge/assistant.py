"""Local AI assistant that proposes, but never executes, build requests."""

from __future__ import annotations

import argparse
import copy
import json
import re
import urllib.error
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

SYSTEM_PROMPT = """You translate a user's CelluloseForge request into JSON.
Return only the supplied schema. Never emit commands or paths. Do not invent options.
Use questions for choices the user must make and assumptions for defaults you selected.
The proposal is advisory and will be validated by CelluloseForge before execution.
Initially supported force fields are: none, glycam, charmm36, openff, opls-aa, opls-aa-sei.
Preserve every explicitly stated setting in request. DP means degree_polymerization.
Never add restraints unless the user explicitly requests restraints.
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


def _require_prompt_alignment(prompt: str, request: Mapping[str, Any]) -> None:
    """Refuse common silent omissions or field swaps in model proposals."""
    lowered = prompt.lower()
    dp_match = re.search(r"\bdp\s*[-=:]?\s*(\d+)\b", lowered)
    if dp_match and request.get("degree_polymerization") != int(dp_match.group(1)):
        raise AssistantError("assistant did not preserve the requested degree of polymerization")
    face_pattern = r"\b(?:face\s*)?\(?([012])\s*[, ]?\s*([012])\s*[, ]?\s*([012])\)?\b"
    face_match = re.search(face_pattern, lowered)
    if "slab" in lowered and face_match:
        expected_face = [int(face_match.group(index)) for index in range(1, 4)]
        if request.get("face") != expected_face:
            raise AssistantError("assistant did not preserve the requested Miller face")
    layers_match = re.search(r"\blayers?\s+(\d+)\s+(?:and|,)\s*(\d+)\b", lowered)
    if layers_match:
        expected_layers = [int(layers_match.group(1)), int(layers_match.group(2))]
        if request.get("restrain_layers") != expected_layers:
            raise AssistantError("assistant did not preserve the requested restraint layers")
    if "ring atom" in lowered:
        expected_names = ["C1", "C2", "C3", "C4", "C5", "O5"]
        if request.get("restrain_atom_names") != expected_names:
            raise AssistantError("assistant did not preserve the requested ring-atom selection")
    restraint_fields = {
        "restrain_chains",
        "restrain_layers",
        "restrain_atom_names",
        "restraint_force",
    }
    if "restrain" not in lowered and restraint_fields.intersection(request):
        raise AssistantError("assistant invented restraints that the user did not request")


def _explicit_prompt_fields(prompt: str) -> dict[str, Any]:
    """Extract only unambiguous scientific fields for schema pinning."""
    lowered = prompt.lower()
    fields: dict[str, Any] = {}
    dp_match = re.search(r"\bdp\s*[-=:]?\s*(\d+)\b", lowered)
    if dp_match:
        fields["degree_polymerization"] = int(dp_match.group(1))
    face_pattern = r"\b(?:face\s*)?\(?([012])\s*[, ]?\s*([012])\s*[, ]?\s*([012])\)?\b"
    face_match = re.search(face_pattern, lowered)
    if "slab" in lowered and face_match:
        fields["face"] = [int(face_match.group(index)) for index in range(1, 4)]
    layers_match = re.search(r"\blayers?\s+(\d+)\s+(?:and|,)\s*(\d+)\b", lowered)
    if layers_match:
        fields["restrain_layers"] = [int(layers_match.group(1)), int(layers_match.group(2))]
    if "ring atom" in lowered:
        fields["restrain_atom_names"] = ["C1", "C2", "C3", "C4", "C5", "O5"]
    fibril_match = re.search(r"\b(18|24|36)[ -]chain\s+fibril\b", lowered)
    if fibril_match:
        fields["fibril_model"] = f"{fibril_match.group(1)}-chain"
    return fields


def _proposal_schema_for_prompt(prompt: str) -> dict[str, Any]:
    """Pin explicitly stated fields so the model cannot omit or reassign them."""
    schema = copy.deepcopy(PROPOSAL_SCHEMA)
    request_schema = schema["properties"]["request"]
    for field, value in _explicit_prompt_fields(prompt).items():
        request_schema["properties"][field] = {"const": value}
        if field not in request_schema["required"]:
            request_schema["required"].append(field)
    return schema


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
    request.pop("output", None)
    request.pop("overwrite", None)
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
) -> AssistantProposal:
    """Ask a local Ollama server for one schema-constrained proposal."""
    if not prompt.strip():
        raise AssistantError("a non-empty request is required")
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
    args = parser.parse_args(argv)
    try:
        proposal = propose_with_ollama(args.prompt, model=args.model, base_url=args.ollama_url)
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
