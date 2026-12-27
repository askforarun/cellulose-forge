"""Stable machine-readable codes for selected CelluloseForge refusals."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Refusal:
    """A stable code and its human-readable meaning."""

    code: str
    summary: str


REFUSALS: tuple[Refusal, ...] = (
    Refusal(
        "CF_POLARIZABLE_SCOPE",
        "The requested polymer, shape or build scope is unsupported by the polarizable "
        "force field.",
    ),
    Refusal(
        "CF_CHAIN_BOUNDARY_SCOPE",
        "The requested finite or periodic chain boundary is unsupported for this build.",
    ),
    Refusal(
        "CF_ENGINE_FORCE_FIELD_MISMATCH",
        "The requested MD engine and force-field combination is unsupported or incomplete.",
    ),
    Refusal(
        "CF_REQUEST_LIMIT",
        "The request carries a non-finite number or exceeds a resource-safety ceiling "
        "of the MCP server, chat assistant or web interface.",
    ),
    Refusal(
        "CF_REQUEST_SCOPE",
        "The request combines a polymer, allomorph, shape or geometry field that does not "
        "belong to the selected build scope.",
    ),
)

_CODES = frozenset(item.code for item in REFUSALS)
_PREFIX = re.compile(r"^\[(CF_[A-Z0-9_]+)\]\s*(.*)$", re.DOTALL)


def coded_refusal(code: str, message: str) -> str:
    """Prefix a CLI refusal with a declared stable code."""
    if code not in _CODES:
        raise ValueError(f"unknown refusal code {code!r}")
    return f"[{code}] {message}"


def parse_coded_refusal(message: str) -> tuple[str | None, str]:
    """Split a declared code from a CLI diagnostic, preserving uncoded messages."""
    match = _PREFIX.match(message)
    if match is None or match.group(1) not in _CODES:
        return None, message
    return match.group(1), match.group(2)
