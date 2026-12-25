# 0005: Token-efficient MCP server

Status: implemented on `feature/mcp-server` (not merged)
Base: `origin/main` at `38ab938` (CelluloseForge 1.3.0 plus NAMD)

## Context

AI agents increasingly drive simulation set-up. An agent can already call the
`cellulose-forge` CLI through a shell, but it then has to parse free-form
output, may read large generated files into its context, and retries blindly
when a build is refused. The Model Context Protocol (MCP) lets any MCP client
(Claude, Codex, Cursor, LangGraph through MCP adapters) call typed tools
instead.

Agents pay tokens twice: the tool list is loaded into every conversation, and
every result is read back. The server is therefore designed around small,
predictable responses.

## Decision

Ship a stdio MCP server, `cellulose-forge-mcp`, with the standard
`pip install cellulose-forge` installation. It is a thin adapter: every build runs
the existing `cellulose-forge build` command in a subprocess. The server
contains no construction, force-field, engine-output or validation logic and
does not change any of them. Capability answers are derived from
`polymer_profiles.POLYMER_PROFILES` and `capability_error`; environment answers
reuse `doctor.run_diagnostics`.

The MCP SDK (`mcp>=2.3,<3`) and workspace lock (`filelock>=4.2,<5`) are standard
package dependencies. The SDK is imported only by
`cellulose_forge.mcp_server.server`, so ordinary CLI startup does not initialize it.

### Tools

Exactly five tools are exposed.

| Tool | Purpose | Default result |
|---|---|---|
| `build` | one typed schema for every polymer, shape, force field, engine and restraint option | status, build ID, output directory, identity, atom count, box, engines, warnings, artifact names |
| `list_capabilities` | supported polymer/force-field/shape/engine rows | only rows matching the filters; the full matrix only with `all=true` |
| `check_build` | artifacts present and build report self-consistent | `ok` or the list of problems |
| `doctor` | environment readiness, optionally per engine or force field | only missing components, or one "all OK" result |
| `explain_provenance` | one provenance topic of one build | only the requested topic |

`build` has no separate slab, bulk or fibril variants; shape-specific options
are optional fields of one schema, and the existing CLI performs the
semantic validation and refusals.

### Schemas

Input schemas are written by hand as compact JSON Schema (no titles, no
`anyOf` null unions, `additionalProperties: false`, enums for every closed
choice). Arguments are validated again by the server before any subprocess
starts, so a client that ignores the schema still gets a one-line refusal.

No `outputSchema` is published: it would roughly double the tool-list cost.
Result shapes are fixed and documented in `docs/mcp.md` and enforced by tests.

### Results

Every call returns a `CallToolResult` with:

- `structuredContent`: compact JSON, keys in a fixed order;
- one short text line for clients that ignore structured content;
- `isError` for refusals and failures.

`detail="summary"` is the default for `build`, `check_build`, `doctor` and
`explain_provenance`. `detail="full"` adds metadata (validation statuses,
artifact map, every check) but never file contents.

### Artifact handling

- Results name artifacts; they never contain PDB, mmCIF, GRO, topology, PSF,
  XML, PRM, MDP or log contents.
- Paths in results are relative to the workspace. Absolute local paths in
  build reports and messages are redacted to `<local>/basename`.
- Full subprocess output is kept at `.cellulose_forge_mcp/logs/<build_id>.log`;
  responses carry at most a 400-character diagnostic tail.
- Third-party force-field files and executable paths are never returned.

### Build IDs and registry

A build ID is `build_` plus six hexadecimal digits of the SHA-256 of the
normalized request and output directory, so the same request into the same
directory always gets the same ID. A collision with a different registered
request lengthens the digest. The registry is
`.cellulose_forge_mcp/registry.json` inside the workspace, written atomically.

### Shared workspaces

Separate MCP clients usually launch separate server processes, so a workspace
may be shared. Registry transactions take a thread lock and a cross-process
file lock (`filelock`, part of the standard installation) on
`.cellulose_forge_mcp/workspace.lock`. The lock is held only for short
transactions, never for a whole build:

1. **Reserve** (locked): resolve the output, refuse it if it is already
   reserved or occupied, move a build being overwritten aside, and record a
   reservation with an unguessable ownership token.
2. **Build** (unlocked): run the CLI in a reservation-specific staging
   directory, never in the final output directory.
3. **Commit or roll back** (locked): verify the ownership token, atomically
   install and register the staged build, or remove only that staging directory
   and restore the previous build, then drop the reservation.

A concurrent request for a reserved output is refused with a one-line
message. A reservation is recovered automatically only when a same-host POSIX
process identity (PID plus start identity) can be proved not to exist or no
longer match. An unverifiable reservation (for example, from another host or
Windows) is never reclaimed merely because it is old; this avoids two live
processes writing the same output. An administrator can recover it explicitly
with `--release-reservation OUTPUT` after stopping the original server. If the lock cannot be
obtained within the lock timeout (30 s by default, `--lock-timeout`), the
request is refused with a one-line error rather than queued.

The lock is a native OS lock (`flock`/`LockFileEx`) on a lock file that is
never deleted (`preserve_lock_file=True`), so one process can only wait for
another's active lock: nothing deletes it, ages it out or steals it, and a
filesystem without OS locking fails loudly instead of falling back to a
reclaimable soft lock. Registry files are replaced atomically, so reads by
`check_build` and `explain_provenance`, which take no lock, see either the
previous or the next complete registry, never a partial one.

### Engine constraints in capability rows

`ForceFieldCapability.finite_only_engines` in the central capability profile
declares engines whose output exists only for finite chains (currently Amber
for cellulose and chitin GLYCAM). `list_capabilities` reports it as
`finite_only_engines`; a test checks that the CLI refuses each declared
engine for periodic chains, so the declaration cannot drift from the builder.

### Errors

- CLI refusals (`parser.error`, exit 2) are passed through as one line,
  prefixed `refused:`; a remedy after the final `; ` becomes `fix`.
- Uncaught exceptions in the build subprocess become `failed:` plus the final
  exception line. Tracebacks stay in the log.
- Server-side exceptions are caught and reported as one line.
- A failed build is never retried automatically.

### Safety

- A workspace root is required (`--workspace` or
  `CELLULOSE_FORGE_MCP_WORKSPACE`); the server refuses to start without one.
- `output` must be a relative path; absolute paths, `..`, backslashes, the
  control directory and any path that resolves (through symlinks) outside the
  workspace are refused.
- An existing output is refused unless `overwrite=true`, and overwrite is
  allowed only for a directory this server registered.
- Executables, interpreters, the CHARMM parameter file and the CHARMM36
  directory are server configuration, set when the server is launched. MCP
  parameters cannot set paths, environment variables or shell commands.

### Token budgets

Tokens are estimated deterministically as `ceil(characters / 4)` of the
compact JSON. CI enforces:

| Item | Budget (tokens) |
|---|---|
| all five tool definitions | 1,500 |
| server limitation instructions | 300 |
| `build` summary | 350 |
| filtered `list_capabilities` | 400 |
| `check_build` summary | 250 |
| `doctor` summary | 250 |
| `explain_provenance` summary | 300 |
| error response | 150 |

A recorded six-build session test fails if any call exceeds its budget.
The current tool definitions are 967 estimated tokens and the limitation
instructions are 234; filtered `limits=true` responses share the 400-token
`list_capabilities` budget.

## Alternatives considered

- **An agent inside CelluloseForge (LangChain/LangGraph).** Rejected: it would
  tie builds to one model provider, add API keys and non-determinism to a
  scientific tool, and duplicate what MCP clients already do.
- **High-level `MCPServer` decorators.** Rejected for the tool surface:
  generated schemas add titles and null unions that roughly double the tool
  list. The low-level `Server` is still the SDK's documented stdio pattern.
- **In-process builds.** Rejected: the CLI reports refusals through
  `SystemExit`, external tools can hang, and a subprocess gives a clean log
  and timeout per build.
- **Returning artifacts as MCP resources.** Deferred; clients that need a file
  can read it from the workspace.

## Scientific consequences

None. The server invokes the validated builders exactly as the CLI does and
does not alter their inputs, outputs or reports.

## Validation requirements

- the existing test suite stays green;
- MCP tests cover the tool list, every tool, refusals, path safety, overwrite,
  log truncation, determinism and token budgets;
- the six-build session test records response sizes.
