# Local AI build assistant

CelluloseForge includes a conversational, proposal-only natural-language assistant. Scientific
request fields are extracted deterministically from explicit phrases and
pinned in the same typed build schema used by the MCP server. A local
[Ollama](https://ollama.com/) model can explain that fixed request and phrase
remaining questions, after which CelluloseForge validates the result and
shows a validated proposal for review. The conversation remembers earlier
answers, so users do not need to encode a complete build in one long command.
It does **not** construct a system, run an engine, choose an output directory
or overwrite a file.

## Install and run

Install Ollama separately, then download the default free local model:

```bash
ollama pull qwen3:8b
```

With CelluloseForge installed, start a conversation:

```bash
cellulose-forge chat --model qwen3:8b
```

Then describe what you want in ordinary language and answer follow-up questions:

```text
You> I want a cellulose surface.
Assistant> Which cellulose, chitin or mannan allomorph should be built?

You> I-beta, face 110, finite chains with DP 12.
Assistant> Here is the validated proposal (not executed): ...
```

Use `/show` to inspect what the session remembers, `/limits` to list the
declared [limitations](limitations.md) that apply so far, `/reset` to discuss
another system, and `/quit` to leave. General limits are printed once when the
session starts. Every proposal also carries only its request-specific
`limitations` list, filtered by force field, polymer and shape and taken from
that registry rather than written by the model. The final proposal has
`status: proposal_only_not_executed`, the proposed `request`, documented
`assumptions`, and any remaining `questions`. Review it before translating it
into a normal `cellulose-forge build` invocation.

The old long-prompt one-shot command has been removed. The supported user
interface is the conversational `cellulose-forge chat` session.

## Safety contract

- The assistant never receives output paths, overwrite controls, executable
  paths, environment variables or shell commands.
- Explicit polymer, allomorph, shape, crystal repeats, chain boundary, force
  field, engine, DP, face and restraint selections are pinned in the model
  schema and verified again in the response.
- Unrequested engines, force fields, polymers, boundaries and restraints are
  refused. Negative restraint requests such as “leave every chain
  unrestrained” forbid every restraint field.
- Atom names must match the canonical one-to-four-character CLI names; values
  that resemble flags or paths are rejected.
- Requests without an allomorph or shape return questions instead of a guessed
  proposal. Hydration and solvation are outside the current build schema and
  also trigger a question.
- The default Ollama endpoint is `127.0.0.1`. A remote endpoint is refused
  unless `--allow-remote-ollama` is given explicitly.

## Current scope

The assistant proposes coordinate-only, GLYCAM06j-1, CHARMM36, OpenFF Sage,
OPLS-AA, OPLS-AA-SEI, CHARMM Drude and AMOEBA builds. Polarizable requests are
deliberately narrower than the ordinary CLI:

- CHARMM Drude: runnable finite-chain cellulose slabs and fibrils for NAMD,
  OpenMM or both;
- AMOEBA: runnable finite-chain cellulose slabs and fibrils for OpenMM.

The assistant never asks the model to invent external parameter paths. Those
paths remain trusted CLI inputs or MCP server launch options. Periodic-chain
polarizable output and unsupported engines are refused rather than downgraded.
All normal CLI compatibility and scientific validation rules still apply.

Choose another installed local model with `--model`, or change the local
endpoint with `--ollama-url`. Model output remains advisory regardless of the
model used.
