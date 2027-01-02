# MACE-POLAR-1 integration plan

## Status

Proposed implementation on `feature/gui-polish-mlip`. Do not expose a MACE
choice in the CLI or GUI until the runtime adapter and its first scientific
checks pass.

## Goal

Add an optional machine-learning interatomic-potential workflow using
MACE-POLAR-1. Keep it distinct from the existing parameterized force fields:
MACE-POLAR-1 is an energy/force model with explicit long-range electrostatics,
not a source of GROMACS, OpenMM, NAMD, or LAMMPS topology parameters.

MACE-MDP is not the target for this feature: it predicts dipoles and
polarizabilities, and its documentation says it is not suitable for energies
or forces.

## User experience

The user should not have to make a separate coordinate-only build and then
manually connect it to MACE. In the GUI, the user configures the cellulose
system as usual, selects **MACE-POLAR-1** as the interaction model, reviews the
request, and starts one **Build and evaluate** action. In the first
implementation, “evaluate” means one single-point calculation of energy,
forces, and (for periodic structures) stress. It does not start molecular
dynamics or create a trajectory. CelluloseForge builds the coordinates
internally and passes the same atom order, cell vectors, and periodic-boundary
settings to ASE and MACE-POLAR.

In the CLI, provide one command that combines structure construction and the
MACE single-point calculation. Keep the implementation split into a
structure-builder step and an MLIP adapter internally, so failures and reports
can identify which step failed. “Coordinate-only” remains available for users
who only want a structure, but it should not be a required manual intermediate
step for MACE.

The model remains visibly distinct from classical force fields: the UI should
use an **Interaction model** or **Calculator** choice, with MACE-POLAR described
as an MLIP, and should not imply that it emits GROMACS/OpenMM/NAMD topology
files. Runtime installation and checkpoint availability should be checked with
an actionable message before the user submits the run.

Molecular dynamics is a later, separately named mode. It must ask for and
record the integration settings (for example ensemble, temperature, timestep,
and step count), and must not silently apply assumed production settings.

## Proposed first scope

- Model family: MACE-POLAR-1.
- Initial checkpoint: `polar-1-m`, with an explicit option to select another
  supported checkpoint or a user-provided checkpoint path.
- Initial structure: a CelluloseForge-built cellulose unit cell, with periodic
  electrostatics and no solvent. This establishes coordinate, cell, energy,
  force, and stress handling before widening to slabs, fibrils, chitin, or
  cellulose-water interfaces.
- Runtime: optional ASE-backed local execution, separate from the existing
  classical MD-engine list. Do not imply that ASE output is a portable engine
  topology.
- Model weights are downloaded/cached by the MACE runtime or supplied by the
  user; CelluloseForge must never silently download weights during a normal
  coordinate-only build.

## Architecture

1. Add a separately installable MACE runtime extra only after dependency and
   license review. Keep the standard installation free of PyTorch/MACE.
2. Add a small adapter that accepts the already-built CelluloseForge system,
   preserving atom order, atom identities, coordinates, and periodic cell.
3. Use the official MACE `mace_polar` ASE calculator API. Validate the selected
   checkpoint and required runtime dependencies before creating output files.
4. Write a reproducible run directory containing the request, model/checkpoint
   identity, runtime versions, input structure, and result report. Never copy
   model weights into the output bundle by default.
5. Only after the CLI adapter works, add the same capability to the GUI from
   shared capability data; do not maintain a web-only compatibility table.

## Milestones and acceptance criteria

### 1. Runtime feasibility

- Confirm the official MACE-POLAR-1 API and dependency installation in an
  isolated environment, without changing the project's default environment.
- Run one real CPU inference on a small cellulose structure if the host can
  support it; record checkpoint, package versions, runtime and memory use.
- Confirm finite energy, forces, and periodic stress, plus deterministic
  behavior for an unchanged input.
- Refuse clearly when the optional runtime or checkpoint is missing. Do not
  create partial output.

### 2. CLI adapter

- Add an explicit MLIP/calculator option without overloading the classical
  `--force-field` choices or `--md-engine` names.
- Preserve atom and cell ordering through conversion and verify round trips.
- Add unit tests with a fake ASE calculator and optional integration tests with
  the real model.
- Add finite-difference force checks and a small periodic-cell smoke test.

### 3. Scientific validation before GUI exposure

- Establish a documented reference set and compare model energies/forces with
  consistent DFT references for cellulose configurations, including distorted
  structures and more than one cell size.
- Check cell/stress behavior and short trajectory stability separately from
  single-point inference.
- Document the tested systems, settings, errors, and limitations. Do not claim
  cellulose accuracy, liquid-interface transferability, or production
  stability from a successful inference or smoke run alone.

### 4. GUI and documentation

- Expose the calculator only for combinations that passed the CLI preflight.
- Label it as an MLIP calculator, not as a classical force field, and show the
  checkpoint and runtime requirements before a run.
- Keep the GUI usable without MACE installed; return an actionable install or
  checkpoint message when the user selects the optional workflow.

## Key risks to resolve

- MACE-POLAR-1's model domain and periodic electrostatics need cellulose-specific
  validation; element coverage alone does not establish domain accuracy.
- The runtime requires `mace-torch` 0.3.16 or newer and the
  `graph_electrostatics` 0.4.4 runtime package according to the upstream guide.
- CPU/GPU memory and throughput may constrain structure size. Measure rather
  than assuming feasibility from atom count alone.
- The checkpoint and code licenses must be documented separately from
  CelluloseForge's license.
- MACE's periodic electrostatic boundary modes must match the actual geometry;
  slab behavior cannot be inferred from bulk periodic tests.

## Out of scope for the first milestone

- Exporting MACE parameters into classical engine topology formats.
- Automatic training or fine-tuning.
- Automatic solvation, ions, or liquid construction.
- Treating MACE-MDP as an energy/force potential.
- Advertising MACE as cellulose-validated before the validation milestone.
