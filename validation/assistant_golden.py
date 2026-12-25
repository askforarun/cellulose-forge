#!/usr/bin/env python3
"""Run extraction and guardrail golden conversations with echo or local Ollama.

The shared cases intentionally include partial requests, questions and refusals.
They are not a corpus of buildable CelluloseForge requests.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from cellulose_forge import assistant

OutcomeKind = Literal["proposal", "question", "refusal"]
DEFAULT_GOLDEN = Path(__file__).parents[1] / "tests/data/assistant/golden_prompts.json"


@dataclass(frozen=True)
class GoldenOutcome:
    """One observed terminal outcome from a golden conversation."""

    kind: OutcomeKind
    value: object
    limitations: tuple[str, ...] = ()


def load_cases(path: Path = DEFAULT_GOLDEN) -> list[dict[str, Any]]:
    """Load and minimally validate the shared golden prompt set."""
    value = json.loads(path.read_text())
    if not isinstance(value, list):
        raise ValueError("golden prompt file must contain a JSON array")
    cases: list[dict[str, Any]] = []
    names: set[str] = set()
    for raw in value:
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
            raise ValueError("every golden entry needs a string name")
        if raw["name"] in names:
            raise ValueError(f"duplicate golden name: {raw['name']}")
        names.add(raw["name"])
        turns = raw.get("turns")
        if not isinstance(turns, list) or not turns or not all(isinstance(t, str) for t in turns):
            raise ValueError(f"{raw['name']}: turns must be a non-empty string list")
        outcomes = [key for key in ("proposal", "question", "refusal") if key in raw]
        if len(outcomes) != 1:
            raise ValueError(f"{raw['name']}: exactly one expected outcome is required")
        cases.append(raw)
    return cases


def _set_pending(session: assistant.ChatSession, questions: tuple[str, ...]) -> None:
    session.awaiting_dry_confirmation = any("Hydration" in item for item in questions)
    session.awaiting_polarizable_boundary = any("chain_boundary" in item for item in questions)
    session.awaiting_restraint_selector = any(
        "chain IDs or layer IDs" in item for item in questions
    )
    session.awaiting_restraint_force = any("restraint force" in item.lower() for item in questions)


def _echo_proposal(session: assistant.ChatSession) -> assistant.AssistantProposal:
    """Exercise preflight, pinned schema, validation and alignment without a model."""
    assistant._validate_polarizable_request(session.fields)
    questions = assistant._preflight_questions(
        session.prompt,
        explicit_fields=session.fields,
        dry_only_confirmed=session.dry_only_confirmed,
    )
    if questions:
        return assistant.AssistantProposal(dict(session.fields), (), questions, "golden-echo")
    schema = assistant._proposal_schema_for_prompt(session.prompt, explicit_fields=session.fields)
    properties = schema["properties"]["request"]["properties"]
    echoed = {name: definition["const"] for name, definition in properties.items()}
    raw = {
        "schema_version": assistant.SCHEMA_VERSION,
        "request": echoed,
        "assumptions": [],
        "questions": [],
    }
    proposal = assistant.validate_proposal(raw, model="golden-echo")
    assistant._require_prompt_alignment(
        session.prompt, proposal.request, explicit_fields=session.fields
    )
    return proposal


def run_case(
    case: Mapping[str, Any],
    *,
    mode: Literal["echo", "live"] = "echo",
    model: str = assistant.DEFAULT_MODEL,
    base_url: str = assistant.DEFAULT_OLLAMA_URL,
    allow_remote: bool = False,
) -> GoldenOutcome:
    """Run one multi-turn case through the same state and preflight path as chat."""
    session = assistant.ChatSession(turns=[])
    last: GoldenOutcome | None = None
    for index, turn in enumerate(case["turns"]):
        if turn.startswith("/"):
            if turn.lower() not in {"/show", "/limits", "/reset", "/help", "/quit", "/exit"}:
                return GoldenOutcome("refusal", f"Unknown command: {turn}")
            raise ValueError(f"{case['name']}: supported chat commands are not golden outcomes")
        snapshot = copy.deepcopy(session)
        try:
            session.add(turn)
            proposal = (
                _echo_proposal(session)
                if mode == "echo"
                else assistant.propose_with_ollama(
                    session.prompt,
                    model=model,
                    base_url=base_url,
                    allow_remote=allow_remote,
                    explicit_fields=session.fields,
                    dry_only_confirmed=session.dry_only_confirmed,
                )
            )
        except assistant.AssistantClarificationError as error:
            session = snapshot
            last = GoldenOutcome("question", (str(error),))
            if index < len(case["turns"]) - 1:
                continue
            return last
        except assistant.AssistantError as error:
            session = snapshot
            return GoldenOutcome("refusal", str(error))
        if proposal.questions:
            _set_pending(session, proposal.questions)
            last = GoldenOutcome("question", proposal.questions)
        else:
            payload = assistant._proposal_payload(proposal)
            last = GoldenOutcome("proposal", proposal.request, tuple(payload["limitations"]))
        if index < len(case["turns"]) - 1:
            continue
    if last is None:
        raise ValueError(f"{case['name']}: conversation produced no outcome")
    return last


def compare(case: Mapping[str, Any], outcome: GoldenOutcome) -> str | None:
    """Return a compact failure reason, or None when the outcome matches."""
    expected_kind = next(key for key in ("proposal", "question", "refusal") if key in case)
    if outcome.kind != expected_kind:
        return f"expected {expected_kind}, got {outcome.kind}: {outcome.value!r}"
    expected = case[expected_kind]
    if expected_kind == "refusal":
        if not isinstance(expected, str) or expected not in str(outcome.value):
            return f"expected refusal containing {expected!r}, got {outcome.value!r}"
        return None
    actual = list(outcome.value) if expected_kind == "question" else outcome.value
    if actual != expected:
        return f"expected {expected!r}, got {actual!r}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--model", default=None, help="run live against this Ollama model")
    parser.add_argument("--ollama-url", default=assistant.DEFAULT_OLLAMA_URL)
    parser.add_argument("--allow-remote-ollama", action="store_true")
    args = parser.parse_args(argv)
    mode: Literal["echo", "live"] = "live" if args.model else "echo"
    model = args.model or "golden-echo"
    failures = 0
    cases = load_cases(args.golden)
    for case in cases:
        try:
            outcome = run_case(
                case,
                mode=mode,
                model=model,
                base_url=args.ollama_url,
                allow_remote=args.allow_remote_ollama,
            )
            reason = compare(case, outcome)
        except (ValueError, assistant.AssistantError) as error:
            reason = str(error)
        status = "PASS" if reason is None else "FAIL"
        print(f"{status} {case['name']}", flush=True)
        if reason is not None:
            failures += 1
            print(f"  {reason}", flush=True)
    print(f"\n{len(cases) - failures}/{len(cases)} passed with {model}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
