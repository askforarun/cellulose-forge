# Local AI build assistant

CelluloseForge includes a conversational natural-language assistant with explicit build approval. Scientific
request fields are extracted deterministically from explicit phrases and
pinned in the same typed build schema used by the MCP server. A local
[Ollama](https://ollama.com/) model can explain that fixed request and phrase
remaining questions, after which CelluloseForge validates the result and
shows a validated proposal for review. Type `yes` to run that exact request through
CelluloseForge's normal validated builder, or describe a correction before building. The conversation remembers earlier
answers, so users do not need to encode a complete build in one long command.
It never writes files before approval and never overwrites an existing build. Approved builds
are created under the configured workspace (by default `./cellulose-forge-builds`).

## Install and run

Install Ollama separately, then download the default free local model:

```bash
ollama pull qwen3:8b
```

With CelluloseForge installed, start a conversation:

```bash
cellulose-forge chat --model qwen3:8b --workspace ~/cf-builds
```

Then describe what you want in ordinary language and answer follow-up questions:

```text
You> I want a cellulose surface.
Assistant> Which cellulose, chitin or mannan allomorph should be built?

You> I-beta, face 110, finite chains with DP 12, 4 chains per layer,
     4 layers, and 12 angstrom longitudinal padding.
Assistant> Here is the validated proposal. No files have been written: ...
Assistant> Type 'yes' to build it, 'no' to cancel, or describe a correction.

You> yes
Assistant> Build completed successfully. ... -> builds/build_<id>
```

Before showing a proposal, the assistant asks for every value the builder
requires for the chosen shape: crystal repeats for a bulk crystal; the face,
width, thickness, length and chain boundary for a slab; the model, DP and chain
boundary for a fibril; longitudinal padding for finite force-field chains; and
a force constant and a force field when restraints are requested. A bare reply
such as `110`, `periodic`, `2x2x2`, `18-chain` or `1000` answers the matching
question. A restraint force may be one value or three values for x, y and z; a
force of zero is refused. These questions are asked without contacting the
model.

Use `/show` to list every turn you entered and the settings currently in force,
`/limits` to list the
declared [limitations](limitations.md) that apply so far, `/reset` to discuss
another system, and `/quit` to leave. General limits are printed once when the
session starts. Every proposal also carries only its request-specific
`limitations` list, filtered by force field, polymer and shape and taken from
that registry rather than written by the model. The final proposal has
`status: awaiting_explicit_approval`, the proposed `request`, documented
`assumptions`, and any remaining `questions`. Approval executes the exact reviewed
request through the same guarded build adapter used by MCP.

The old long-prompt one-shot command has been removed. The supported user
interface is the conversational `cellulose-forge chat` session.

## Local web interface

The loopback web interface also includes an optional local-AI panel. Launch it
with the same Ollama model selection used by chat:

```bash
cellulose-forge gui --workspace ~/cf-builds --assistant-model qwen3:8b
```

The panel asks the same deterministic questions and applies the same request
schema, scope checks, resource ceilings and limitations registry as chat. A
complete proposal fills the normal GUI form and opens its deterministic review.
It does not approve or start the build: the user must still review the command
preview and confirm through the ordinary GUI controls. Only the conversation
message is accepted by the assistant endpoint; output paths, overwrite controls
and executable settings are not model inputs.

## Safety contract

- The assistant never receives output paths, overwrite controls, executable
  paths, environment variables or shell commands.
- A build runs only after a complete validated proposal is displayed and the user
  explicitly approves it with a supported phrase such as `yes`, `y`, `ok`, `okay`,
  `build it`, `approve`, or `sure, go ahead`. A question such as `yes?` is not
  approval.
- Approved output is reserved inside the configured workspace; existing output is
  never overwritten by chat.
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

## Golden conversation validation

The repository keeps realistic single-turn and multi-turn requests in
`tests/data/assistant/golden_prompts.json`. CI evaluates every entry without
Ollama by echoing the deterministically pinned schema through the same
preflight, validation and alignment path used by chat.

This is an extraction and guardrail regression set, not a set of buildable
requests: it deliberately includes partial requests, questions and refusals.
Buildability is covered separately by chat preflight tests and end-to-end build
dialogues.

Maintainers can run the same conversations against a local model separately:

```bash
python validation/assistant_golden.py --model qwen3:8b
python validation/assistant_golden.py --model nemotron-3-nano:4b
```

The live runner reports every case and exits with a non-zero status if any
request, question or refusal differs from the golden expectation. Live model
results are validation evidence rather than a CI requirement.
