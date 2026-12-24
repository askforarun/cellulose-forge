# Local AI build assistant

CelluloseForge includes a proposal-only natural-language assistant. Scientific
request fields are extracted deterministically from explicit phrases and
pinned in the same typed build schema used by the MCP server. A local
[Ollama](https://ollama.com/) model can explain that fixed request and phrase
remaining questions, after which CelluloseForge validates the result and
prints JSON for review.
It does **not** construct a system, run an engine, choose an output directory
or overwrite a file.

## Install and run

Install Ollama separately, then download the default free local model:

```bash
ollama pull qwen3:8b
```

With CelluloseForge installed, request a proposal:

```bash
cellulose-forge-assistant \
  "Build a finite cellulose I-beta (110) slab with DP 12"
```

The output has `status: proposal_only_not_executed`, the proposed `request`,
documented `assumptions`, and any `questions` that must be answered. Review it
before translating it into a normal `cellulose-forge build` invocation.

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

The assistant currently proposes coordinate-only, GLYCAM06j-1, CHARMM36,
OpenFF Sage, OPLS-AA and OPLS-AA-SEI builds. Polarizable backends require
external parameter sources and are not enabled in this proposal interface.
All normal CLI compatibility and scientific validation rules still apply.

Choose another installed local model with `--model`, or change the local
endpoint with `--ollama-url`. Model output remains advisory regardless of the
model used.
