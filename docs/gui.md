# Local web interface

CelluloseForge includes a loopback-only web interface for configuring, building,
inspecting and downloading crystalline carbohydrate systems. The form and the
command-line interface use the same request schema, capability checks, resource
limits and build service.

## Install and launch

Install CelluloseForge with the optional web dependencies:

```bash
python -m pip install "cellulose-forge[web]"
```

Choose a workspace and launch the interface:

```bash
cellulose-forge gui --workspace ~/cellulose-forge-web-builds
```

The server binds only to `127.0.0.1`. It prints a one-time bootstrap URL and
normally opens that URL in the default browser. On a remote shell or when opening
the browser yourself, add `--no-open` and use the printed URL directly. Do not
share the bootstrap URL.

The workspace may be relative or absolute. CelluloseForge resolves it once when
the server starts, before any build worker changes directory. A relative value
therefore remains anchored to the directory from which the GUI was launched.

## Supported builds

The GUI can build what the installed core reports for these workflows:

| Workflow | Engines | Needs |
|---|---|---|
| Coordinates only | none | nothing beyond CelluloseForge |
| GLYCAM | as reported by the core | AmberTools (`tleap`), set with `--tleap-executable` |
| CHARMM36 | as reported by the core | the pinned CHARMM36 files from `cellulose-forge forcefield install charmm36`, or `--charmm-force-field-directory` |
| OpenFF Sage | GROMACS, OpenMM | OpenFF Toolkit, Interchange and OpenMM in the environment that runs the GUI |
| OPLS-AA, OPLS-AA-SEI | GROMACS, OpenMM, LAMMPS | OpenMM for OpenMM or LAMMPS output, in the GUI environment or given with `--openmm-python` |

OpenFF Sage is written inside the GUI's own Python process. Start the GUI from
the environment created with `environment-openff.yml`; `--openmm-python` does
not apply to it. A missing tool is reported before any build directory is
created.

CHARMM Drude and AMOEBA requests can be reviewed in the form, which shows the
equivalent command, but they are built from the command line.

## Build workflow

1. Choose the polymer, crystal form, geometry and force field.
2. Select the output engines supported by that force field.
3. Enter the geometry fields shown for the selected shape. A **unit cell** is
   the smallest crystallographic repeat. A **bulk crystal** replicates it by
   `cells` along `a`, `b` and `c` and is periodic in all three directions. A
   **surface slab** exposes the selected Miller-index `face`. The CLI retains
   `--shape crystal` as a backward-compatible alias for `--shape bulk`; the GUI
   shows only the clearer bulk-crystal choice because both invoke the same
   builder.
4. Optionally select chains or layers for position restraints, choose atom names
   or the default heavy-atom selection, and enter the three force components.
5. Check the normalized request and CLI preview.
6. Confirm the reviewed request to start the build.
7. Inspect the build log, report, file manifest and molecular structure.
8. Download the verified ZIP bundle.

The GUI never silently overwrites a build. An identical running request reuses
the running job, and an identical completed request opens the verified result.
Delete the completed build before intentionally rebuilding the same request.

## Generated paths

An approved build creates paths under the selected workspace:

```text
<workspace>/
├── gui-builds/<build-id>/          generated engine and coordinate files
└── .cellulose_forge_gui/           private job registry and verified artifacts
    ├── bundles/<build-id>.zip
    ├── logs/<build-id>.log
    ├── manifests/<build-id>.json
    └── staging/<build-id>/
```

The downloaded ZIP uses relative member names and contains only files declared
by the build report, plus the sanitized report and checksum manifest. If an
engine-native file contains a local absolute path or user identity, the GUI keeps
the local build but refuses to create a downloadable bundle.

## Optional local AI assistant

With Ollama running locally, launch the same interface with an assistant model:

```bash
cellulose-forge gui \
  --workspace ~/cellulose-forge-web-builds \
  --assistant-model qwen3:8b
```

The assistant can propose form values and ask deterministic follow-up questions.
It cannot select output paths, change executable settings, approve a proposal or
bypass preflight checks. Review the populated form and confirm the build through
the ordinary controls.

## External tools

Use launch options when an external tool is outside the GUI environment:

```bash
cellulose-forge gui \
  --workspace ~/cellulose-forge-web-builds \
  --tleap-executable /path/to/tleap \
  --parmed-python /path/to/python \
  --openmm-python /path/to/python
```

Run `cellulose-forge gui --help` for CHARMM, LAMMPS, NAMD, timeout, port and
browser options. These settings are fixed at launch and cannot be supplied by a
browser request or AI model.

## Backup, deletion and updates

- Stop the GUI before backing up or moving a workspace. Copy the complete
  workspace so the job registry, manifests, bundles and generated files remain
  consistent.
- **Delete local build** removes that finished build directory, its log,
  manifest, staging data, bundle and registry entry. Running builds must be
  cancelled before deletion.
- Upgrade with `python -m pip install --upgrade "cellulose-forge[web]"`, then
  restart the GUI. Existing workspaces are read at launch; keep a backup before
  crossing a major version boundary.
- The interface makes no external web requests. Its molecular viewer and license
  are packaged with CelluloseForge.

## Troubleshooting

- If the page reports that the link must be opened directly, paste the printed
  bootstrap URL into the browser address bar rather than opening it through
  another website.
- If a port is occupied, choose another with `--port`. The browser is opened only
  after the server binds successfully.
- If a force-field build is refused, run `cellulose-forge doctor --json` and
  supply the reported executable or interpreter through a launch option. For
  OpenFF Sage, restart the GUI from an environment that provides OpenFF and
  OpenMM instead.
- Browser requests are limited to 64 KiB, and scientific requests are subject to
  the same bounded resource policy as MCP and chat.
