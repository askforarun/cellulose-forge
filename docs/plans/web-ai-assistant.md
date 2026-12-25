# CelluloseForge Web GUI and AI Assistant Plan

## Status

Implementation plan and local-assistant prototype for `feature/web-ai-assistant`.
The approved `feature/mcp-server` implementation is the starting service layer;
MCP, the future web API and the assistant must remain adapters over that layer.

The first implementation should be local, free, open source and deterministic.
It must not require a hosted account, paid service or a particular AI provider.

## Decisions from architectural review

- Reuse `mcp_server/core.py`; do not create an independent web validator.
- Initially validate by building in a disposable staging directory and discarding
  it. Pure `validate(request)` extraction from `cli.py` remains incremental work.
- The first AI backend is local Ollama with `qwen3:8b`; AI remains optional.
- The model returns proposals only. Explicit values are schema-pinned, model
  output is validated, and mismatches or invented restraints fail closed.
- A later local HTTP server requires a random launch token, strict Host and
  Origin checks, no CORS, and JSON-only requests.
- External parameter locations will be launch-time named handles, never paths
  supplied by model output or browser requests.
- The deterministic request form remains the eventual primary interface even
  though the assistant proposal prototype is being tested first.

## Goal

Provide an accessible browser-based interface for constructing, inspecting and
downloading CelluloseForge systems, with an optional AI assistant that converts
natural-language requests into editable structured build requests.

The GUI and assistant must use the same scientific backend as the CLI. They
must not copy capability rules, construct molecular structures independently or
silently alter unsupported requests.

## Design principles

1. **One scientific source of truth.** CelluloseForge core owns geometry,
   chemistry, capability checks and output generation.
2. **Structured requests before execution.** Natural language may propose a
   request, but only a validated typed request can reach the builder.
3. **User review before building.** The assistant fills an editable form and
   identifies assumptions; the user approves the final request.
4. **Fail closed.** Unknown fields, invalid combinations, unsafe paths and
   unsupported scientific claims are rejected.
5. **Reproducibility by default.** Every result records the exact request,
   equivalent CLI command, software version, commit, schema version and build
   report.
6. **Local-first privacy.** The initial release runs on `127.0.0.1`, stores jobs
   locally and sends no molecular files to an external service unless the user
   explicitly enables an AI provider that requires it.
7. **Provider independence.** The deterministic GUI works without AI. The AI
   integration is an adapter, not part of the scientific core.
8. **No arbitrary command execution.** Neither user text nor model output is
   interpreted as shell code.

## Proposed architecture

```text
Browser GUI                 Optional AI provider
    |                              |
    +------ editable BuildRequest -+
                   |
          schema validation
                   |
          capability validation
                   |
         CelluloseForge service
                   |
       isolated local job folder
                   |
   outputs + report + preview + ZIP
```

### Shared Python layer

Introduce a small public service layer that is reusable by the CLI, GUI and
future MCP server:

- `BuildRequest`: complete typed construction request;
- `CapabilityMatrix`: machine-readable supported combinations and constraints;
- `ValidationIssue`: error or warning with a stable code and affected field;
- `BuildResult`: output paths, counts, warnings, report and provenance;
- `JobManifest`: request, versions, checksums and equivalent CLI command.

This layer should call existing builder and writer functions. It should not
rewrite the current construction logic.

### Local server

Use FastAPI initially, bound to `127.0.0.1` by default. The server exposes only
typed operations such as:

- `GET /api/v1/capabilities`;
- `POST /api/v1/requests/validate`;
- `POST /api/v1/builds`;
- `GET /api/v1/builds/{job_id}`;
- `GET /api/v1/builds/{job_id}/manifest`;
- `GET /api/v1/builds/{job_id}/download`.

The server must not expose a general shell endpoint. Job identifiers must be
server-generated, and all resolved paths must stay inside the configured job
root.

### Browser interface

The first GUI should favour a small dependency footprint and accessibility over
visual complexity. It needs:

- polymer, allomorph, shape and boundary controls;
- dimensions, DP, face and fibril controls appropriate to the selected shape;
- force-field and engine selection derived from the capability endpoint;
- chain-, layer- and atom-name restraint controls;
- inline errors and warnings with explanations;
- an exact CLI-command preview;
- build progress and result summary;
- build-report and manifest viewer;
- downloadable ZIP bundle;
- molecular preview using NGL Viewer or another audited browser viewer.

Controls that are impossible under the current request should be disabled with
an explanation, not hidden without context.

### AI assistant

The AI assistant accepts a natural-language request and returns only a proposed
`BuildRequest` plus:

- assumptions;
- unresolved questions;
- explanations of important choices;
- citations to local CelluloseForge documentation where applicable.

The proposal is displayed in the same editable GUI form. It must pass normal
schema and capability validation and cannot override an error. Building remains
a separate user action.

The initial AI adapter should support either:

1. user-supplied provider credentials stored only in the local process; or
2. a fully local model endpoint.

No molecular coordinates, force-field files or build outputs should be sent to
the model merely to interpret a build request.

## Step-by-step milestones

### Milestone 0: architectural audit

- Inventory current CLI parsing, capability checks, builders and writers.
- Identify logic that must move behind a public typed API rather than be
  duplicated.
- Record backward-compatibility requirements for the existing CLI.
- Decide the minimum supported Python and browser versions.

**Exit criterion:** approved design note showing tool boundaries and reused
functions; no production behaviour changed.

### Milestone 1: typed deterministic API

- Implement request, capability, issue, result and manifest models.
- Add a dry-run validation operation with no filesystem writes.
- Generate the equivalent CLI command from the structured request.
- Route a small representative build matrix through the service layer.
- Keep existing CLI outputs byte-identical for equivalent requests.

**Exit criterion:** unit and integration tests prove that CLI and service calls
produce equivalent outputs and that invalid requests leave no files.

### Milestone 2: local read-only web prototype

- Add FastAPI application factory and versioned endpoints.
- Render capabilities and a build form in the browser.
- Validate requests and preview commands without executing builds.
- Bind to localhost only and add clear development startup instructions.

**Exit criterion:** a user can configure every initially supported request and
receive the same validation outcome as the CLI.

### Milestone 3: controlled local builds

- Add isolated job directories and bounded background execution.
- Display status, warnings, counts and provenance.
- Package outputs and manifest into a ZIP.
- Add cleanup controls and configurable retention.
- Test traversal, symlink, overwrite and concurrent-job cases.

**Exit criterion:** successful and failed jobs are deterministic, contained and
auditable; no arbitrary filesystem location can be written through the API.

### Milestone 4: molecular preview

- Add browser visualization for PDB/mmCIF and supported topology/coordinate
  pairs.
- Show box vectors, chains, layers, surfaces and restrained atoms.
- Treat visualization as inspection only; it must not rewrite coordinates.

**Exit criterion:** representative unit cell, slab, bulk and fibril outputs
render correctly, including triclinic boxes and large-system fallback formats.

### Milestone 5: optional AI request assistant

- Define a strict provider-neutral assistant interface.
- Supply capabilities and selected documentation as bounded context.
- Require schema-constrained output.
- Display assumptions and unresolved choices separately from populated fields.
- Add adversarial tests for fabricated options, prompt injection and attempts to
  request commands or arbitrary paths.

**Exit criterion:** the AI can propose common builds but cannot bypass normal
validation or start a build without user approval.

### Milestone 6: packaging and documentation

- Add a command such as `cellulose-forge gui`.
- Keep web dependencies in an optional installation extra.
- Document local privacy, AI-provider behaviour, supported scope and limits.
- Add screenshots and an end-to-end tutorial.
- Add CI for backend tests and a small browser test matrix.

**Exit criterion:** a clean installation can launch the GUI, complete a sample
build and reproduce it through the displayed CLI command.

### Milestone 7: optional public demonstration

This is not required for the first release. If pursued later:

- deploy the same versioned API in isolated containers;
- add authentication, rate limits, quotas and automatic deletion;
- allow only redistributable parameter sources;
- disable general MD production runs;
- publish privacy, retention and acceptable-use policies;
- monitor cost without making the open-source local version dependent on the
  hosted service.

## Initial supported scope

The first GUI should expose only combinations already supported by the released
core. It should not widen scientific scope. A practical initial matrix is:

- coordinate-only cellulose and chitin builds;
- currently supported allomorphs, slabs, bulk systems and fibrils;
- released fixed-charge force-field and engine combinations;
- existing finite/periodic boundary rules;
- existing chain, layer and atom-name restraints;
- report inspection and bundle download.

Polarizable paths can be exposed only where the core already accepts them and
must retain their documented parameter-source and validation limitations.

## Explicit non-goals for the first release

- Running production molecular dynamics in the browser.
- Accepting arbitrary shell commands, scripts or plugins.
- Inventing force-field parameters or filling unsupported chemistry.
- Automatically uploading user structures to third parties.
- Claiming scientific validity because a build or short simulation completed.
- Supporting functionalized cellulose before the core supports it.
- Paid accounts, subscriptions or proprietary restrictions.

## Updating the system

The capability endpoint and schemas must be versioned. A normal core update
should follow this sequence:

1. update CelluloseForge construction or capability logic;
2. update the shared schema only when the request representation changes;
3. run compatibility tests against stored requests;
4. let the GUI rediscover new capabilities;
5. update explanations and AI context;
6. release compatible core, server and GUI versions together.

Saved manifests must retain their original schema version. Migrations should be
explicit and tested; old requests must never acquire new semantics silently.

## Testing strategy

- Schema validation and serialization round trips.
- Capability matrix agreement with CLI refusals and accepted builds.
- CLI/service byte-equivalence for representative outputs.
- No-output tests for every refused request.
- Path traversal, symlink and overwrite tests.
- Concurrent job isolation and cleanup tests.
- API contract tests generated from the OpenAPI schema.
- Browser tests for conditional controls and accessibility.
- Golden assistant cases plus adversarial invalid requests.
- Provenance and ZIP-content reproducibility tests.
- Tests ensuring GUI and AI contain no independent compatibility tables.

## Decisions required before implementation

1. Whether the initial frontend should use server-rendered HTML or a separate
   React application. Server-rendered HTML is preferred for the first milestone
   unless the molecular viewer requires otherwise.
2. Which model providers, if any, are supported initially. The deterministic GUI
   must remain fully usable without one.
3. Whether user-supplied external parameter directories may be selected through
   the local browser, and how their paths are represented safely.
4. Maximum local build size and timeout defaults.
5. Job retention and deletion defaults.

## Definition of success

A new user can describe or configure a supported cellulose or chitin system,
understand every consequential assumption, validate the request, build it,
inspect it in three dimensions, and download a reproducible bundle without
learning the complete CLI. An expert can inspect and reproduce the exact same
request independently, and neither user can use the AI or web layer to bypass
CelluloseForge's scientific or security rules.
