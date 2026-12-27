# CelluloseForge Local Web GUI Implementation Plan

## Status

Proposed implementation plan for `feature/web-gui`.

This plan covers the deterministic local browser interface. It does not widen
the scientific scope of CelluloseForge, run production molecular dynamics, or
replace the existing CLI, MCP server, or local AI chat.

## Outcome

A user installs CelluloseForge, runs one command, and opens a local browser
interface where they can:

1. choose a supported polymer, allomorph and structure shape;
2. enter dimensions, chain boundary and optional restraint settings;
3. choose a force field and compatible output engines;
4. see limitations, environment requirements and an equivalent CLI command;
5. run deterministic request preflight before any output is written;
6. approve and run the build in an isolated workspace;
7. inspect the build report and structure in three dimensions; and
8. download a reproducible ZIP bundle.

The GUI must remain useful without an AI model. A later milestone may connect
the existing CelluloseForge assistant so that natural language populates the
same editable form.

## First-release user experience

The intended launch command is:

```bash
cellulose-forge gui
```

It starts a server on `127.0.0.1`, prints the exact local URL, and may open the
default browser. Version 1 has no non-loopback launch option.

The first page contains four clear stages:

1. **Describe** — select the system using an accessible structured form.
2. **Review** — display normalized settings, limitations and the CLI equivalent.
3. **Build** — require an explicit button press and show progress.
4. **Inspect** — show the structure, report, files and download link.

## Scope of version 1

### Included

- Coordinate-only cellulose, chitin and mannan combinations already accepted
  by the released core.
- Unit cells, bulk/crystal systems, slabs and supported fibrils.
- Finite and periodic chain choices within current rules.
- Released fixed-charge and polarizable force-field paths within their current
  documented scopes.
- Compatible GROMACS, OpenMM, LAMMPS, NAMD and Amber outputs.
- Chain-, layer- and canonical atom-name restraints.
- Environment readiness checks.
- Build-report, limitation and provenance display.
- PDB and mmCIF visualization with a browser molecular viewer.
- ZIP download containing outputs, request, manifest and checksums.

### Excluded

- Production MD execution.
- Solvation, ions and chemical functionalization not supported by the core.
- Arbitrary file uploads, shell commands, scripts or plugins.
- Browser-supplied absolute parameter paths.
- Public internet hosting, accounts, payments or multi-user operation.
- Any claim that successful construction proves force-field accuracy.

## Architectural rule

The GUI is an adapter, not another scientific implementation.

```text
Browser form
    |
versioned JSON request
    |
web adapter
    |
existing CelluloseForge service/MCP-independent core
    |
existing CLI and builders
    |
isolated job directory + report + manifest + ZIP
```

Capability rules, polarizable restrictions, refusal codes and limitation text
must continue to come from the existing schema, profile and limitation modules.
The frontend must not maintain an independent list of valid combinations.

## Technology choice

### Backend

- FastAPI application factory.
- Uvicorn for the local server.
- Existing `CelluloseForgeMCP` core reused behind a web-specific adapter.
- Request bodies accepted as plain dictionaries and validated directly with
  the existing compact schemas. Do not generate or hand-maintain duplicate
  Pydantic request models.
- Background work performed with bounded local tasks; no distributed queue in
  the first release.

The web adapter calls public core methods directly, not
`CelluloseForgeMCP.call`, because the MCP response layer deliberately clips
errors to a token budget. Before controlled builds are implemented,
`_check_server_configuration` and `_cli_arguments` must become tested public
functions with neutral names. The MCP-independent implementation should move
from the `mcp_server` package to a neutral service module before milestone 3;
compatibility imports may preserve the existing MCP API.

### Frontend

- Server-rendered HTML for the first release.
- Small, dependency-free JavaScript modules for conditional fields and API
  requests.
- CSS stored in the package; no runtime dependency on a CDN.
- NGL Viewer or 3Dmol.js vendored at a pinned version with SHA-256, primary and
  bundled third-party licences recorded in the source distribution. Audit
  worker/blob requirements before finalizing the Content Security Policy. If
  neither bundle is acceptable, keep a text/report fallback and defer 3D
  preview rather than loading code from a CDN.

This avoids a separate Node build system until the interaction model proves
that a dedicated frontend framework is necessary.

### Packaging

Add a `web` optional dependency group rather than increasing the minimal CLI
installation:

```toml
web = [
  "fastapi>=...",
  "uvicorn>=...",
  "jinja2>=...",
]
```

The CLI should give a precise installation message when `cellulose-forge gui`
is used without the web dependencies.

## API contract

All endpoints live under `/api/v1` except the HTML and static assets.

### Read-only endpoints

- `GET /api/v1/health` — version and schema version.
- `GET /api/v1/capabilities` — filtered supported combinations.
- `GET /api/v1/limitations` — registry-derived limitations.
- `GET /api/v1/environment` — compact doctor result.
- `GET /api/v1/builds/{build_id}` — status and compact result.
- `GET /api/v1/builds/{build_id}/report` — sanitized build report.
- `GET /api/v1/builds/{build_id}/manifest` — reproducibility manifest.
- `GET /api/v1/builds/{build_id}/structure` — preview coordinate file.
- `GET /api/v1/builds/{build_id}/download` — generated ZIP.

Only health, the initial HTML bootstrap and static assets are available before
the browser session is established. Capabilities, environment information and
every job-specific endpoint require the local session token even though they
do not mutate state.

### Mutating endpoints

- `POST /api/v1/requests/validate` — run deterministic request preflight and
  normalize without constructing the system. Here `validate` means **request
  accepted by the builder interface**, not scientific or force-field
  validation.
- `POST /api/v1/builds` — reserve a server-generated job and start the build.
- `DELETE /api/v1/builds/{build_id}` — remove one completed local job.

No endpoint accepts a shell command, executable name, arbitrary output path or
external parameter path.

The displayed CLI preview replaces the server-owned workspace/staging path and
every launch-time parameter source with documented placeholders. It never
exposes the real staging directory, external parameter directories or
executable locations. Shared-core errors use neutral **workspace** wording
rather than **MCP workspace** wording.

## Request lifecycle

1. Browser loads capabilities and schema version.
2. Conditional form controls are derived from that response.
3. Browser submits JSON with `Content-Type: application/json`.
4. Server runs deterministic preflight: schema, finite values, resource limits,
   server configuration, coded scope refusals and shared per-shape required
   fields. It does not run a disposable scientific build.
5. Server returns normalized request, stable issues, limitations and CLI
   preview.
6. User explicitly approves the normalized request.
7. Server generates the build ID and output location.
8. Existing core performs the request's first and only build inside the
   configured workspace.
9. Server verifies artifacts and writes a manifest and deterministic ZIP.
10. Browser displays the result and molecular preview.

Preflight must not reserve a build ID, write the registry or create a build
directory. Failed requests must not leave user-visible build directories. The
GUI must call this operation **Check request**, not **Validate model**.

The shared per-shape form model owns required-field questions now mirrored in
`assistant._buildability_questions`. Both the assistant and web adapter consume
the shared model; the GUI must not introduce a third copy.

### Shared resource policy

The compact schema validator rejects every non-finite number, including `NaN`,
positive infinity and negative infinity, for scalar and array values. JSON
decoding also rejects non-standard constants before schema validation.

Version 1 uses conservative process-wide safety ceilings shared by MCP, chat
and web requests:

- count-like scalar values: at most 10,000;
- each bulk repeat count: at most 1,000, with the product at most 1,000,000;
- absolute Miller-index component: at most 100, with `(0,0,0)` refused;
- distances and padding: finite and at most 10,000 angstrom;
- restraint-force component: 0 through 1,000,000,000 kJ/mol/nm2, with an
  all-zero triple refused when restraints are selected;
- restraint selector lists: at most 10,000 entries;
- fibril-profile rows: at most 256, each containing at most 1,000 chains; and
- a derived construction budget of at most 100,000 polymer repeat units for
  explicit count-based bulk, slab and fibril requests.

Dimension-based slab requests require a conservative pre-build repeat-unit
estimate from crystallographic spacing; if the estimate cannot be bounded, the
request is refused rather than attempted. These are resource-safety ceilings,
not scientific recommendations. They are named constants, documented in
capability output and covered by boundary tests before release.

## Manifest

Every downloadable bundle contains a sanitized `manifest.json` with:

- manifest schema version;
- normalized request;
- equivalent CLI command as an argument array and display string;
- CelluloseForge version and Git commit when available;
- Python and platform versions;
- build ID and UTC timestamps;
- build-report filename;
- output filenames, sizes and SHA-256 checksums;
- limitation codes shown before execution; and
- request-preflight and artifact-check status.

The original engine output may remain in the protected local job directory,
but every report is parsed, recursively redacted and rewritten into a separate
bundle-staging directory before zipping or browser display. The raw report is
never served or included in a ZIP. Local absolute paths, usernames, hostnames,
process IDs and staging-directory names must not appear in any ZIP member.

Engine-native files are never rewritten merely to make a bundle portable. Each
allowlisted member is scanned before packaging; if an absolute local path or
other prohibited provenance is detected, bundle creation is refused and the
GUI reports the offending file. The protected local build remains available
for inspection and correction.

ZIP membership is an allowlist: verified artifacts named by the sanitized
report, the sanitized report and the manifest. The control directory, registry,
logs, replacement backups and staging directories are always excluded.

## Security boundaries

The first release is a single-user local application, but browser protections
are still mandatory.

- Bind to `127.0.0.1` by default.
- Generate a high-entropy launch token. Print a one-time bootstrap URL, exchange
  it for an `HttpOnly`, `SameSite=Strict` session cookie, and immediately
  redirect to a clean URL. Do not retain the token in browser history, HTML,
  JavaScript, logs or downloadable files.
- Require the session cookie for every API endpoint except health. A token on
  mutations alone is insufficient because reports and structures may be
  scientifically sensitive.
- Make the session cookie name random per launch because cookies do not isolate
  loopback ports. Require a second per-session CSRF value in a custom header on
  every mutation.
- Allow only the exact `Host` values `127.0.0.1:<selected-port>` and
  `localhost:<selected-port>`, including for health, bootstrap and static
  assets. Reject every other hostname to prevent DNS rebinding.
- Require the exact expected `Origin` and CSRF header on every method except
  `GET`, `HEAD` and `OPTIONS`; missing values are errors. Require
  `Sec-Fetch-Site` to be exactly `same-origin` or `none` on every request; a
  missing header is refused. Record and test the minimum supported Chrome,
  Firefox, Safari and Edge versions before release.
- Compare the single-use bootstrap token in constant time. Bootstrap responses
  use `Cache-Control: no-store` and `Referrer-Policy: no-referrer`; reuse fails
  with a clear instruction to relaunch or use the newly printed URL.
- Do not enable CORS.
- Accept JSON only for API mutations.
- Set a restrictive Content Security Policy. Viewer code and all other scripts,
  styles and fonts must load locally; no remote analytics or CDN fallback.
- Use server-generated build IDs matching the existing safe pattern.
- Resolve and verify every path beneath the configured workspace.
- Refuse symlink escapes. Every file read, served or zipped from a completed job
  must be a regular non-symlink file whose resolved path remains beneath that
  job directory.
- Set request-size, build-size, concurrency and timeout limits.
- Never interpolate request values into a shell command.
- On POSIX systems, start builds in a dedicated process group. A timeout or
  cancellation terminates the complete group, waits for it and cleans its
  reservation; killing only the direct Python child is insufficient for
  external engines. Windows support requires the equivalent Job Object or
  process-tree termination implementation and tests; until then the GUI is
  explicitly unsupported on Windows rather than silently weakening cleanup.
- Escape all report and error text rendered into HTML.
- Redact local paths through the existing redaction layer.
- Mark downloads with safe filenames and `Content-Disposition: attachment`.

The browser token is a local capability secret and cross-site-request defence,
not multi-user authentication. Other processes running as the same operating-
system user remain inside the local trust boundary. Public or shared deployment
requires a separate threat model and is explicitly unsupported.

## Interface details

### Visual direction

The interface is a scientific workspace rather than a marketing dashboard.
Its interaction model draws on four established patterns:

- CHARMM-GUI's staged input-generation workflow and inspection at each step;
- Mol*'s large molecular canvas, collapsible controls and explicit selection
  feedback;
- Materials Cloud's configure, run, inspect and download workflow with visible
  provenance; and
- WCAG 2.2 form labels, focus visibility, status messages, error prevention and
  keyboard operation.

The CelluloseForge interpretation uses a persistent four-stage rail (Describe,
Review, Build, Inspect), one dominant structure viewport, capability-driven
controls and clearly separated scientific limitations. The design uses locally
served system fonts and assets, has no CDN or analytics dependency, respects
reduced-motion preferences and retains a text/report fallback when WebGL is
unavailable.

### Form behaviour

- Show polymer first, then valid allomorphs.
- Show only shape-relevant geometry fields.
- Disable incompatible force fields and engines with an explanation.
- Show the finite-chain-only Drude and AMOEBA scope directly beside those
  force-field controls rather than only after refusal.
- Make finite/periodic chain semantics explicit.
- Label every distance and force with units.
- Provide common face buttons `(100)`, `(010)` and `(110)`, plus explicit Miller
  indices.
- Explain chain and layer numbering before restraint selection.
- Keep advanced settings collapsed but discoverable.
- Preserve user-entered values when changing a compatible field.
- Clear incompatible stale values visibly when the shape or polymer changes.

### Review panel

- Human-readable summary.
- Exact normalized JSON.
- Equivalent CLI command with copy button.
- Limitations and warnings separated from errors.
- Environment requirements for selected engines.
- Explicit `Build` button disabled until request preflight succeeds.

### Results page

- Status, atom/chain counts and elapsed time.
- Structure viewer with chain colouring.
- Unit-cell-box and restrained-atom overlays only when their browser tests pass.
- A visible note that browser viewers infer bonds from coordinates: periodic-
  chain connectivity may appear missing or box-spanning, and the preview is not
  a topology validator.
- Report and manifest tabs.
- File list with size and checksum.
- Download ZIP and copy CLI-command actions.
- Clear failure message with stable refusal code and corrective action.

## Implementation milestones

### Milestone 0 — branch and contract audit

- Confirm the web adapter can reuse `CelluloseForgeMCP` without exposing MCP.
- Inventory all CLI-only validation that is not represented in the schema.
- Consume the compact JSON schema directly at the FastAPI boundary; do not
  generate or author a second request model.
- Freeze `BuildRequest` version 1 and stable web error envelope.
- Define the shared per-shape form model and move the assistant to it before a
  web form depends on it.
- Add shared finite-number, maximum-size and derived-budget validation without
  changing accepted normal-sized requests.
- Record browser, Python and accessibility targets.

**Exit:** an architectural decision record and schema-equivalence tests.

### Milestone 1 — read-only prototype

- Add optional web dependencies and application factory.
- Implement health, capabilities, limitations and environment endpoints.
- Add the initial server-rendered page and dynamic deterministic form.
- Add `cellulose-forge gui --workspace ... --no-open`.
- Implement the complete loopback security boundary: exact-port Host filter,
  one-time bootstrap exchange, random cookie name, CSRF header, Origin/fetch-
  metadata checks, CSP and no-store/no-referrer headers.
- No builds yet.

**Exit:** users can express all version-1 requests and see dynamically filtered
capabilities without copied compatibility tables.

### Milestone 2 — request preflight and CLI preview

- Implement schema parsing, shared form-model checks, configuration checks and
  stable issue responses without running a build.
- Apply the shared resource policy during preflight; preflight never constructs
  or parameterizes a system.
- Return normalized request, limitations and exact CLI preview.
- Ensure invalid requests leave no persistent files.

**Exit:** GUI and CLI accept and refuse the same representative matrix.

### Milestone 3 — controlled builds

- Add build reservation, bounded background execution and status polling.
- Add manifest, checksums, artifact verification and ZIP packaging.
- Add deletion and retention policy.
- Add interruption and timeout recovery.
- Start and terminate complete process groups for external-engine safety.
- Sanitize reports into a separate bundle-staging directory and ZIP only the
  explicit artifact allowlist.
- If an identical request is running, return its current job. If it already has
  a completed, verified build, return that build and offer View, Download or
  Delete. Do not silently overwrite or run it again. After explicit deletion,
  the user may rebuild it.

**Exit:** coordinate-only and representative force-field builds are isolated,
auditable and downloadable.

### Milestone 4 — molecular visualization

- Integrate the audited local viewer.
- Render PDB and mmCIF, orthorhombic and triclinic boxes.
- Add large-structure fallback and helpful viewer errors.
- Test unit cell, bulk, slab and fibril examples.

**Exit:** representative outputs display correctly without changing files.

For systems exceeding PDB chain-identifier capacity, chain colouring uses
mmCIF identifiers. Unit-cell-box and restrained-atom overlays are included only
if browser tests demonstrate them; otherwise they are deferred rather than
presented inaccurately.

### Milestone 5 — optional assistant panel

- Connect the existing local assistant as a proposal adapter.
- Natural language fills the same form; it does not call the build endpoint.
- Display questions, assumptions and limitations separately.
- Require deterministic request preflight and explicit user approval.

**Exit:** golden assistant cases populate valid form state and cannot bypass a
GUI or core refusal.

### Milestone 6 — documentation and release

- Add screenshots, local privacy explanation and a short tutorial.
- Add clean-install smoke test for the `web` extra.
- Add browser accessibility and keyboard-navigation checks.
- Document backup, deletion and update behaviour.

**Exit:** a new user can install, launch, build, inspect and download a sample
without using the CLI directly.

## Testing requirements

### Unit

- Request serialization and rejection of unknown fields.
- Schema/capability agreement with the existing core.
- Non-finite numbers, negative force constants, oversized dimensions and
  derived repeat-unit budgets refused at exact tested boundaries.
- Equivalent CLI argument generation and quoting.
- Stable issue and refusal codes.
- Token, origin, host and content-type enforcement.
- Bootstrap-token exchange, clean redirect, cookie flags and token non-leakage.
- Wrong-port Host, rebinding hostnames and missing Origin on mutations refused.
- A cookie issued by another loopback-port instance fails on GET as well as on
  mutation; cookie names and values are unique per launch. Mutations also
  require the matching per-session CSRF header.
- Bootstrap reuse refused; secrets absent from logs, HTML and JSON responses.
- Path containment, symlink and filename checks.
- Manifest redaction and checksum generation.
- Derived web request schema equals `BUILD_SCHEMA` minus `output`, `overwrite`
  and `detail`.

### Integration

- Coordinate-only builds for every supported allomorph and shape family.
- One accepted and one refused case for every force field and engine.
- CLI/web output equivalence for representative builds.
- Failed preflight and build cleanup.
- Concurrent job isolation and timeout recovery.
- ZIP members, checksums and reproducibility metadata.
- No absolute path, username, hostname, PID or staging name in any ZIP member,
  including the sanitized report.
- A symlink planted inside a completed build is neither served nor archived.
- A timed-out external-engine build leaves no descendant process.
- The displayed CLI argument array, executed with documented launch-time
  placeholders resolved, reproduces the same scientific files.

### Browser

- Conditional controls for shape, polymer and force field.
- Keyboard-only completion of a sample build.
- Accessible labels, focus order, errors and status updates.
- CLI copy action and report rendering.
- Viewer loading and non-WebGL fallback.
- Unit-cell-box and restrained-atom overlays, if shipped.

Browser tests should use Playwright only in the development dependency group.

## Initial resource defaults

- Host: `127.0.0.1` only.
- Concurrent builds: 1.
- Build timeout: reuse the existing 3600-second default.
- JSON request body: at most 64 KiB.
- Download ZIP: generated only from verified job files.
- Retention: keep local jobs until explicitly deleted for version 1; display
  their disk use and document manual cleanup.

These defaults may become launch options, never browser-controlled scientific
settings.

## Decisions for review

Claude should specifically review these choices:

1. Reusing `CelluloseForgeMCP` as the initial service layer instead of first
   extracting a new public builder API.
2. Server-rendered HTML plus small JavaScript modules instead of React.
3. Whether the exact-port Host filter, one-time bootstrap, random cookie name,
   CSRF header and method-specific Origin/fetch-metadata policy correctly cover
   a loopback-only single-user application.
4. Whether deterministic preflight covers every CLI refusal that can be known
   without constructing the system; no disposable validation build is planned.
5. How to package the molecular viewer without a CDN or licence problem.
6. Whether accepting plain dictionaries and validating them directly against
   the compact schema is sufficient for FastAPI/OpenAPI without creating a
   second request definition.
7. Which engine and force-field parameter locations should remain launch-time
   configuration only.
8. Whether any current build report contains information that must be redacted
   before browser display or ZIP download.

## First implementation split

The first work is split into two independently reviewed branches so scientific
request rules and browser security do not obscure one another.

### Part A — shared request safety

Branch: `feature/shared-request-limits`, created from `main`.

- finite-number refusal and the shared resource ceilings as named constants;
- exact boundary and regression tests;
- one shared per-shape form model;
- `assistant._buildability_questions` migrated to the shared model; and
- no web dependencies or web code.

Part A is reviewed and merged first. Normal-sized requests and existing CLI
outputs must remain unchanged.

### Part B — secure read-only GUI

Branch: `feature/web-gui`.

- `web` optional dependencies;
- `cellulose_forge.web.create_app()`;
- health, capabilities and limitations endpoints;
- one server-rendered page;
- `cellulose-forge gui --workspace ... --no-open`, loopback only;
- exact-port Host filtering, one-time bootstrap, per-launch cookie name, CSRF
  header, Origin and `Sec-Fetch-Site` checks, CSP, no-store and no-referrer;
- tests for security headers and token flow, loopback defaults, missing extras,
  API schemas and absence of copied capability tables; and
- no copied per-shape required-field rules while Part A is pending.

Part B may implement the security shell and read-only endpoints against the
current core. After Part A is reviewed, Part B rebases onto it and connects the
capability-driven page to the shared form model.

Neither part executes builds. Claude reviews Part B before request-preflight and
build endpoints are added.
