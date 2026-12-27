# MCP server for AI agents

CelluloseForge ships a [Model Context Protocol](https://modelcontextprotocol.io)
server so that any MCP client (Claude, Codex, Cursor, or a LangGraph agent
through MCP adapters) can build systems through five typed tools.

**The server is a thin adapter.** Every build runs the existing, validated
`cellulose-forge build` command. The server adds no construction,
force-field, engine-output or validation logic of its own and does not change
any of them. Capability answers come from the same profiles the CLI uses, and
environment answers reuse `cellulose-forge doctor`.

The design record is [decision 0005](decisions/0005-mcp-server.md).

## Install

The MCP SDK and `cellulose-forge-mcp` command are installed automatically with
CelluloseForge.

```bash
pip install cellulose-forge
```

or run it without installing anything permanently:

```bash
uvx --from cellulose-forge cellulose-forge-mcp --workspace ~/cf-builds
```

The server needs Python 3.11–3.13 and `mcp>=2.3,<3`. Engines (GROMACS, NAMD,
LAMMPS, AmberTools) and the CHARMM36 files are installed separately, as for
the CLI; the `doctor` tool reports what is missing.

## Launch

The server speaks MCP over stdio. A workspace is mandatory: every build, log
and the build registry stay inside it.

```bash
cellulose-forge-mcp --workspace ~/cf-builds
```

or set `CELLULOSE_FORGE_MCP_WORKSPACE`. Paths to external files and
executables are launch options, never tool parameters:

| Option | Purpose |
|---|---|
| `--workspace` | root for all outputs (required) |
| `--charmm-parameter-file` | canonical `par_all36_carb.prm`, required for NAMD output |
| `--charmm-force-field-directory` | CHARMM36 GROMACS port, if not installed with `cellulose-forge forcefield install` |
| `--drude-toppar-directory` | user-supplied, pinned CHARMM Drude 2023 toppar stream directory |
| `--amoeba-source-directory` | audited AMOEBA parameter/topology source directory |
| `--tleap-executable`, `--parmed-python` | GLYCAM tooling |
| `--openmm-python` | interpreter with OpenMM, if not the server's own |
| `--lammps-executable`, `--namd-executable` | engine checks in `doctor` |
| `--build-timeout` | seconds per build (default 3600) |
| `--lock-timeout` | seconds to wait for the shared workspace lock before refusing (default 30) |

Drude and AMOEBA paths are server launch configuration, never model-controlled
tool arguments. The MCP schema exposes runnable finite cellulose builds only;
the CLI remains the authority and refuses periodic-chain or engine combinations
that are not scientifically supported.

### Client configuration

Claude Code:

```bash
claude mcp add cellulose-forge -- \
  uvx --from cellulose-forge cellulose-forge-mcp --workspace ~/cf-builds
```

Claude Desktop, Cursor and other clients that use an `mcpServers` file:

```json
{
  "mcpServers": {
    "cellulose-forge": {
      "command": "uvx",
      "args": ["--from", "cellulose-forge", "cellulose-forge-mcp",
               "--workspace", "/path/to/cf-builds"]
    }
  }
}
```

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `build` | the CLI build options in one schema, plus `output`, `overwrite`, `detail` | status, `build_id`, output directory, identity, atom count, box, engines, warnings, artifact names |
| `list_capabilities` | `polymer`, `shape`, `force_field`, `engine`, or `all` | matching capability rows (with `periodic_only` shapes and `finite_only_engines` where they apply) and allomorph names |
| `check_build` | `build_id`, `detail` | `ok`, or the list of problems |
| `doctor` | `engine`, `force_field`, `detail` | `ok` with the number of checks, or only the missing components with fixes |
| `explain_provenance` | `build_id`, `topic` (`crystal_source`, `force_field`, `engine`, `restraints`, `software`), `detail` | that topic only |

`build` option names are the CLI flags in snake case (`--chains-per-layer`
becomes `chains_per_layer`); `engines` replaces repeated `--md-engine`. The
CLI validates every combination and its refusals are returned unchanged. Selected
scope refusals also carry a stable `code` field so an agent does not need to
parse English; see [limitations.md](limitations.md#stable-refusal-codes).
A `build` request that carries a non-finite number or exceeds a resource-safety
ceiling is refused with the code `CF_REQUEST_LIMIT` before any output is
reserved. The ceilings are 10,000 for counts, 1,000 per bulk repeat, 10,000
angstrom for distances and 100,000 polymer repeat units in total; they protect
the machine and are not scientific recommendations.
Agents learn the limits of CelluloseForge without trial and error: the server
sends its general limitations as MCP server instructions, `list_capabilities`
with `limits=true` (optionally with `polymer`, `force_field`, `shape` or
`engine`) returns the
limits of a specific choice, and every successful `build` carries the `limits`
codes that apply to it. The full list is in [limitations.md](limitations.md).

`restrain_atom_names` accepts canonical real-heavy-atom names such as
`["C1", "C2", "C3", "C4", "C5", "O5"]`; the selected names are intersected
with `restrain_chains` or `restrain_layers`, translated for the chosen backend
and checked on every selected chain before output is written.

### Example calls

```json
{"tool": "list_capabilities", "arguments": {"polymer": "chitin", "engine": "namd"}}
```
```json
{"status": "ok",
 "rows": [{"polymer": "chitin", "force_field": "charmm36",
           "shapes": ["unit-cell", "bulk", "crystal", "slab"],
           "engines": ["gromacs", "openmm", "lammps", "namd"]}],
 "allomorphs": {"chitin": ["alpha", "beta"]}}
```

```json
{"tool": "build",
 "arguments": {"allomorph": "I-beta", "shape": "bulk", "cells": [3, 3, 3],
               "chain_boundary": "periodic", "force_field": "charmm36",
               "engines": ["gromacs", "openmm"]}}
```
```json
{"status": "ok", "build_id": "build_4a0cd0", "output": "builds/build_4a0cd0",
 "polymer": "cellulose", "allomorph": "I-beta", "shape": "bulk", "atoms": 2268,
 "box": {"lengths_angstrom": [23.35, 24.6, 31.14], "angles_degrees": [90.0, 90.0, 96.5]},
 "engines": ["gromacs", "openmm"], "warnings": [],
 "artifacts": ["cellulose_charmm36.itp", "charmm36.ff", "minim.mdp", "nvt.mdp",
               "run_openmm.py", "state.xml", "structure.gro", "structure.pdb",
               "system.top", "system.xml", "topology.cif"]}
```

A refusal is one line with a fix where the CLI gives one:

```json
{"status": "refused",
 "message": "the periodic box must exceed 28 angstrom (twice NAMD's 14 angstrom pair-list distance) in every direction; direction 2 is 24.373 angstrom",
 "fix": "increase --cells"}
```

For a coded refusal, the human message remains readable and the stable code is
returned separately, for example `"code": "CF_CHAIN_BOUNDARY_SCOPE"`.

```json
{"tool": "explain_provenance", "arguments": {"build_id": "build_4a0cd0", "topic": "crystal_source"}}
```
```json
{"status": "ok", "build_id": "build_4a0cd0", "topic": "crystal_source",
 "provenance": {"allomorph": "I-beta", "polymer": "cellulose", "space_group": "P2_1",
                "citation": "Nishiyama, Y.; Langan, P.; Chanzy, H. J. Am. Chem. Soc. 2002, 124, 9074-9082.",
                "doi": "10.1021/ja0257319"}}
```

## Results

Each call returns MCP `structuredContent` (compact JSON with a fixed key
order) and one short text line for clients that ignore structured content.
Refusals and failures set `isError`.

- `detail="summary"` (default) returns the fields above.
- `detail="full"` adds metadata, for example the build's force-field label,
  chain counts, validation statuses, the artifact-role map and the log path;
  `check_build` adds atom recounts and versions; `doctor` lists every check.
- No mode returns file contents: PDB, mmCIF, GRO, topologies, PSF, XML, PRM,
  MDP and logs stay on disk under the workspace.

Errors:

- CLI refusals become `refused: <message>` with `fix` when the CLI gives a
  remedy and `code` for the declared scope categories;
- exceptions in a build become `failed: <final exception line>`, pointing to
  the log;
- the full subprocess output is kept in
  `.cellulose_forge_mcp/logs/<build_id>.log`, and responses carry at most a
  short diagnostic tail;
- tracebacks are never returned, and failed builds are never retried
  automatically.

## Workspace and safety model

- `output` must be a relative path inside the workspace. Absolute paths, `..`
  and `.` components, backslashes, home-relative and hidden paths, the
  server's control directory, symbolic-link outputs and any path that
  resolves outside the workspace are refused.
- Without `output`, a build goes to `builds/<build_id>`.
- An existing output is refused. `overwrite=true` replaces it only if this
  server created it; the previous build is restored if the replacement fails.
- Build IDs (`build_` plus six hexadecimal digits) are derived from the
  normalized request and output directory, so they are stable; the mapping is
  stored in `.cellulose_forge_mcp/registry.json`.
- Several server processes (for example, two MCP clients) can share one
  workspace. Registry updates take a cross-process file lock, held only
  briefly; each build first reserves its output, so a second request for the
  same output is refused ("being built by another request") instead of
  interleaving. Each request builds in its own staging directory and must
  present its reservation token before the result is atomically installed.
  A dead same-host POSIX process is recovered automatically; unverifiable
  reservations are never reclaimed based only on age. The lock file
  (`.cellulose_forge_mcp/workspace.lock`) is never deleted, and a request that
  cannot take the lock within `--lock-timeout` is refused with a short error.
- After confirming that the original server or host is no longer building,
  recover an unverifiable crashed reservation with
  `cellulose-forge-mcp --workspace WORKSPACE --release-reservation OUTPUT`.
  The command restores an overwritten predecessor, removes only that
  reservation's staging directory, updates the registry, and exits. Never use
  it against a live builder.
- Results contain workspace-relative paths only. Local absolute paths inside
  build reports and messages are redacted to `<local>/name`.
- Tool parameters cannot set executables, interpreters, parameter files,
  environment variables or shell commands.

## Token budgets

Tokens are estimated as `ceil(characters / 4)` of the compact JSON plus the
text line. CI fails if any budget is exceeded. Measured values come from the
six-build session test (`tests/unit/test_mcp_core.py`), which runs the real CLI
for a coordinate-only build and replays stored real build reports for
CHARMM36/GROMACS+OpenMM, CHARMM36/NAMD with restraints, OpenFF and OPLS-AA.

| Item | Budget | Measured |
|---|---|---|
| tool list, as received by a client | 1,500 | 967 |
| server limitation instructions | 300 | 234 |
| `build` summary | 350 | 91–182 |
| `list_capabilities` (filtered) | 400 | 65–165 |
| `list_capabilities` (`limits=true`) | 400 | 27–259 |
| `list_capabilities` (`all=true`, explicit full table) | not budgeted | 449 |
| `check_build` summary | 250 | 14 |
| `doctor` summary | 250 | 11 |
| `explain_provenance` summary | 300 | 32–158 |
| error response | 150 | 91 |

The whole 18-call session (one capability query, one doctor call, six builds
of which one is refused, and a check and a provenance query per successful
build) costs about 1,400 tokens: 1,410 with the stored reports in CI, and
1,432 when every build runs through the real CLI.
