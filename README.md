<div align="center">

# CelluloseForge

### Crystallography-first construction and cross-engine validation of atomistic cellulose and chitin models

[![CI](https://github.com/askforarun/cellulose-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/askforarun/cellulose-forge/actions/workflows/ci.yml)
[![Python 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](#requirements)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Engines](https://img.shields.io/badge/engines-GROMACS%20%7C%20OpenMM%20%7C%20LAMMPS%20%7C%20NAMD%20%7C%20Amber-orange)](#-cross-engine-validation-one-model-one-energy)
[![Cross-engine agreement](https://img.shields.io/badge/cross--engine%20agreement-%E2%89%A41e--6%20per%20term-brightgreen)](#-cross-engine-validation-one-model-one-energy)

[Quick start](#quick-start) ·
[Local GUI](#local-web-interface) ·
[AI-agent tutorial PDF](tutorials/ai_agents_beamer/cellulose_forge_ai_agents.pdf) ·
[Run Jupyter tutorial in Colab](https://colab.research.google.com/github/askforarun/cellulose-forge/blob/main/tutorials/jupyter/cellulose_forge_visualization.ipynb) ·
[Cross-engine validation](#-cross-engine-validation-one-model-one-energy) ·
[Full tutorial](docs/tutorial.md) ·
[Validation details](#validation) ·
[Common errors](#common-errors)

</div>

![CelluloseForge overview showing supported crystal geometries, force fields, and molecular-dynamics engines](docs/assets/celluloseforge-force-fields-banner.png)

> [!IMPORTANT]
> ## Start with the illustrated AI-agent tutorial
>
> Before using CelluloseForge through local chat, Codex, Claude Code or an MCP
> client such as GitHub Copilot, first read the
> **[illustrated AI-agent tutorial PDF](tutorials/ai_agents_beamer/cellulose_forge_ai_agents.pdf)**.
> It explains installation, supported AI
> workflows, explicit build approval, scientific limitations, validation
> evidence and the non-AI command-line route.
> `cellulose-forge chat` is a local AI agent powered by an Ollama model and
> constrained by CelluloseForge's deterministic scientific rules.
>
> Prefer a guided browser workflow? Install `cellulose-forge[web]`, then run
> `cellulose-forge gui --workspace ~/cellulose-forge-web-builds`. The local GUI
> checks the request before building, displays progress and the build report,
> provides an interactive molecular viewer, and downloads verified ZIP and PDB
> files. See the **[local GUI guide](docs/gui.md)**.
>
> Prefer an interactive structure demonstration? **[Run the Jupyter
> cellulose-building and visualization tutorial in Google
> Colab](https://colab.research.google.com/github/askforarun/cellulose-forge/blob/main/tutorials/jupyter/cellulose_forge_visualization.ipynb)**
> and follow its
> **[dedicated-environment setup](https://github.com/askforarun/cellulose-forge/blob/main/tutorials/jupyter/README.md)**.

CelluloseForge builds atomistic crystalline polysaccharide structures directly
from primary diffraction data: cellulose and chitin crystals, coordinate-only
Mannan I crystals, chain-parallel surface slabs, and literature-defined
fibrils. Its non-polarizable backends are GLYCAM06j-1, CHARMM36, OpenFF Sage
2.3, OPLS-AA and OPLS-AA-SEI. Polarizable backends provide CHARMM Drude and
AMOEBA cellulose models within the narrower scopes documented below.
CelluloseForge writes engine-native
inputs and, where a reference route exists, checks that engines evaluate the
**same energy function** for the same model.

## ✨ Why CelluloseForge?

| | |
|---|---|
| 🔬 **Diffraction-derived crystals** | Cellulose I-alpha, I-beta, II and III-I, and alpha- and beta-chitin, built from primary diffraction data with full triclinic symmetry. The configuration of every stereocentre is checked on every build. |
| 🧱 **Any crystalline geometry** | Periodic bulk crystals, chain-parallel slabs from signed Miller indices, 36-chain fibrils, and I-beta 18- and 24-chain presets and custom row profiles. Chains can be finite or covalently periodic. |
| ⚙️ **Fixed-charge and polarizable models** | GLYCAM06j-1 (via AmberTools) and CHARMM36 (read directly, no VMD or `psfgen`), plus OpenFF Sage 2.3, OPLS-AA and OPLS-AA-SEI. CHARMM Drude and AMOEBA backends cover finite native-cellulose systems within explicitly gated scopes. |
| 🖥️ **Five engines** | GROMACS, OpenMM, LAMMPS, NAMD and Amber, with engine-appropriate starting run inputs. NAMD is available for CHARMM36; Amber is available for finite GLYCAM chains. |
| ✅ **Verified, not just converted** | Topologies are compared with independent reference tools, and energies term by term across engines, down to 10⁻⁶ ([details](#-cross-engine-validation-one-model-one-energy)). |
| 🔁 **Reproducible by design** | Deterministic chain and residue numbering, byte-identical rebuilds, and a machine-readable build report. Every validation result records the commit and software versions that produced it. |
| 🤖 **Automation-ready** | One scriptable CLI and an importable package, with explicit errors and JSON diagnostics for workflow managers and LLM-based agents. Automatic mmCIF output above 99,999 atoms. |

## 🎯 Cross-engine validation: one model, one energy

A topology that every engine accepts can still encode a **different energy
function**: 1-4 scaling, exclusions, switching functions, Ewald conventions
and periodic images are each handled differently by different programs.
CelluloseForge therefore evaluates the *same* model in every engine and
compares the energies **term by term**: bonds, angles, torsions, 1-4 pairs,
Lennard-Jones, Coulomb and the total.

```mermaid
flowchart LR
    X["Diffraction data<br/>Iα · Iβ · II · IIIᵢ · chitin"] --> M["CelluloseForge model<br/>coordinates + topology"]
    M --> G["GROMACS"]
    M --> O["OpenMM"]
    M --> L["LAMMPS"]
    G --> C{"Term-by-term<br/>energy comparison"}
    O --> C
    L --> C
    C --> V["✅ Same energy function"]
```

| Force field | Engines compared | Systems | Measured agreement |
|---|---|---|---|
| GLYCAM06j-1, CHARMM36 (cellulose) | OpenMM vs GROMACS | Periodic slabs of all four allomorphs, a finite I-beta slab, and an I-beta bulk crystal | Bonded and 1-4: ≤ 8 × 10⁻⁶ relative · total nonbonded: ≤ 1.3 × 10⁻⁴ |
| CHARMM36 (cellulose) | LAMMPS vs GROMACS and OpenMM | I-beta, I-alpha, II slabs | Total ≤ 2.7 × 10⁻⁵ after three documented LAMMPS conventions · bonded and 1-4 within 0.2 kJ/mol |
| CHARMM36 (chitin) | OpenMM and LAMMPS vs GROMACS | Alpha and beta, finite and periodic (1 0 0) slabs | Bonded within 0.03 kJ/mol · nonbonded totals within 0.7 kJ/mol |
| OPLS-AA, OPLS-AA-SEI | OpenMM and LAMMPS vs **double-precision** GROMACS | 36 systems: slabs, bulk crystals and fibrils of every allomorph | Bonded, pair and Lennard-Jones terms ≤ 10⁻⁶ · Coulomb and totals ≤ 3 × 10⁻⁶ |
| OpenFF Sage 2.3 | OpenMM vs GROMACS | Slabs, bulk crystals and fibrils of every supported allomorph | Within the documented mixed-precision criterion, max(10⁻⁵, 4 ε₃₂ √N) |
| CHARMM Drude | OpenMM vs NAMD | Finite I-beta (110), I-beta (100) and cellulose II (110) slabs at matched 0.01 and 0.02 Å Drude displacements | Spring/anisotropy response ≤ 2.5 × 10⁻⁵ relative · total polarization response 3.9 × 10⁻⁵ to 2.5 × 10⁻⁴ relative |

**What the comparisons caught.** Files that "just work" would have hidden each
of these:

- 🔎 **LAMMPS CHARMM conventions.** Three documented offsets (the CHARMM
  Coulomb constant, constant 1-4 offsets of `dihedral_style charmmfsw`, and the
  vfswitch/force-switch shift) account for almost all of a raw 2 × 10⁻⁴ gap
  ([`docs/lammps.md`](docs/lammps.md)).
- 🔎 **An OpenMM Reference-platform discrepancy.** For boxes whose third vector
  is tilted (I-alpha bulk), OpenMM 8.6.1's Reference platform disagreed with an
  exact nearest-image sum by 0.14--0.40 %, so the CPU platform is used there
  ([`validation/measure_openmm_tilted_box.py`](validation/measure_openmm_tilted_box.py)).
- 🔎 **GROMACS pair-list buffers.** `grompp` rejects boxes only just above
  twice the cutoff, so CelluloseForge requires a 0.5 Å margin on each side
  ([Periodic box size](#periodic-box-size)).
- 🔎 **Coordinate rounding.** GRO files round positions to 0.001 nm, which
  places pairs exactly on the cutoff, so the OPLS comparison uses unrounded
  coordinates ([`validation/README.md`](validation/README.md)).

> Validation establishes that each model is **built and translated
> correctly**. It does not assess how well a force field reproduces cellulose;
> see [What is not validated](#what-is-not-validated).

## Current support

| Structure | Polymers and allomorphs | Force-field output |
|---|---|---|
| Unit cell | Cellulose I-alpha, I-beta, II, III-I; alpha- and beta-chitin; Mannan I | Coordinate-only: a single cell is narrower than twice any force-field cutoff, so use a periodic bulk crystal for force-field output |
| Periodic bulk | Cellulose I-alpha, I-beta, II, III-I; alpha- and beta-chitin; Mannan I | GLYCAM06j-1 and CHARMM36 (cellulose and chitin), plus OpenFF Sage, OPLS-AA and OPLS-AA-SEI (cellulose); coordinate-only (Mannan I) |
| Slab | Chain-parallel faces of the four cellulose allomorphs and of alpha- and beta-chitin | GLYCAM06j-1 and CHARMM36 (cellulose and chitin), plus OpenFF Sage, OPLS-AA and OPLS-AA-SEI (cellulose); AMOEBA for finite cellulose slabs |
| 36-chain fibril | Cellulose I-alpha, I-beta, II | GLYCAM06j-1, CHARMM36, OpenFF Sage, OPLS-AA and OPLS-AA-SEI; AMOEBA for finite chains |
| 18- and 24-chain fibril, custom profiles (`main`) | Cellulose I-beta | GLYCAM06j-1, CHARMM36, OpenFF Sage, OPLS-AA and OPLS-AA-SEI; AMOEBA for finite chains |

Simulation engines by force field and chain boundary:

| Engine | GLYCAM06j-1 | CHARMM36 | OpenFF Sage | OPLS-AA, OPLS-AA-SEI | Status |
|---|---|---|---|---|---|
| GROMACS | Finite and periodic | Finite and periodic | Finite and periodic | Finite and periodic | Released |
| OpenMM | Finite and periodic | Finite and periodic | Finite and periodic | Finite and periodic | Released (1.2.0) |
| LAMMPS | Finite and periodic | Finite and periodic | Not available | Finite and periodic | Validated implementation |
| NAMD | Not available | Finite and periodic | Not available | Not available | Validated on `main` |
| Amber | Finite only | Not available | Not available | Not available | Released (1.2.0) |

The polarizable backends have narrower engine support:

| Polarizable backend | Runnable output | Current validation boundary |
|---|---|---|
| CHARMM Drude | NAMD and OpenMM, finite cellulose chains | Native topology and parameter coverage; short finite-system engine regressions; matched NAMD–OpenMM polarization-response energies. Periodic chains are construction-only because boundary-crossing lone-pair reconstruction is unresolved. |
| AMOEBA | OpenMM, finite cellulose chains | Audited external parameter/topology source, complete OpenMM force construction and finite-energy smoke checks. No independent Tinker energy comparison or force-field-accuracy validation yet. |

Both use the common chain/layer restraint selectors for finite systems and
restrain real heavy atoms only by default. `--restrain-atom-names` optionally
limits that selection in the canonical mapped-template namespace; Drude
particles, lone pairs and hydrogens stay unrestrained. See
[`ADR 0008`](docs/decisions/0008-polarizable-drude.md) and
[`ADR 0009`](docs/decisions/0009-polarizable-amoeba.md) for the scientific and
engine limitations.

Native Amber output cannot represent covalently periodic chains because Amber
does not minimum-image bonded terms across the box boundary; use GROMACS or
OpenMM for those. The software excludes functionalization, native CHARMM/PSF
output, and arbitrary branched glycans.

## Table of contents

- [Why CelluloseForge?](#-why-celluloseforge)
- [Cross-engine validation](#-cross-engine-validation-one-model-one-energy)
- [Current support](#current-support)
- [Requirements](#requirements)
- [Installation](#installation)
- [Verify the installation](#verify-the-installation)
- [Quick start](#quick-start)
- [Local GUI](#local-web-interface)
- [Chitin and mannan](#chitin-and-mannan)
- [Force-field workflows](#force-field-workflows)
- [Output files and run inputs](#output-files-and-run-inputs)
- [Command reference](#command-reference)
- [Large systems](#large-systems)
- [Scientific conventions](#scientific-conventions)
- [Validation](#validation)
- [Common errors](#common-errors)
- [Full tutorial](#full-tutorial)
- [Workflow-manager and LLM-agent orchestration](#workflow-manager-and-llm-agent-orchestration)
- [Development and testing](#development-and-testing)

## Requirements

### Coordinate-only builds

- Python 3.11, 3.12, or 3.13
- NumPy 1.26 or newer, below 2.3

### GLYCAM/GROMACS builds

In addition to the coordinate-only requirements:

- AmberTools with `tleap`
- GLYCAM06j-1, distributed with AmberTools as `leaprc.GLYCAM_06j-1`
- ParmEd
- GROMACS for preprocessing, minimization, and simulation

AmberTools and ParmEd are not required when `--force-field none` is used.
GROMACS is not required to generate files, but it is required to validate and
simulate the generated system.

### CHARMM36/GROMACS builds

In addition to the coordinate-only requirements:

- Internet access for the one-time force-field download, or a local copy of
  the official pinned archive
- GROMACS for preprocessing, minimization, and simulation

AmberTools, ParmEd, VMD, and `psfgen` are not required for CHARMM36 builds.
CelluloseForge reads the official GROMACS CHARMM36 files directly.

### OpenMM, LAMMPS, OpenFF Sage and OPLS builds

- OpenMM output (and GLYCAM and CHARMM36 LAMMPS output, which is converted
  through OpenMM) requires the `openmm` Python package.
- OPLS-AA and OPLS-AA-SEI need no extra packages for GROMACS and LAMMPS
  output; their OpenMM output needs `openmm`.
- OpenFF Sage builds require the separate conda environment in
  `environment-openff.yml` (OpenFF Toolkit, Interchange, NAGL and OpenMM).
  AmberTools is not required.

## Installation

### Install from PyPI

```bash
python -m pip install cellulose-forge
cellulose-forge --help
```

This installs the coordinate builder and the CHARMM36, OPLS-AA and
OPLS-AA-SEI backends, which need only NumPy (CHARMM36 also needs a one-time
`cellulose-forge forcefield install charmm36`). GLYCAM06j-1 additionally needs
AmberTools and ParmEd, OpenMM output needs `openmm`
(`pip install "cellulose-forge[openmm]"`), and OpenFF Sage needs the conda
environment described below. To work from the source repository instead, use
one of the following.

Engine dependencies are deliberately selective. CelluloseForge never installs
the GROMACS, NAMD, LAMMPS, or Amber executables as hidden dependencies. For an
Amber/GLYCAM-only installation from a source checkout, use
`environment-amber.yml`; it installs AmberTools and ParmEd but not GROMACS,
NAMD, LAMMPS, or OpenMM. The pip extras install Python-side dependencies only:

```bash
python -m pip install 'cellulose-forge[amber]'   # ParmEd; install AmberTools with conda
python -m pip install 'cellulose-forge[openmm]'
python -m pip install 'cellulose-forge[lammps-converter]'  # does not install LAMMPS
```

### Coordinate-only installation with uv

```bash
git clone https://github.com/askforarun/cellulose-forge.git
cd cellulose-forge
uv sync
uv run cellulose-forge --help
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first if
the `uv` command is unavailable.

### Coordinate-only installation with pip

```bash
git clone https://github.com/askforarun/cellulose-forge.git
cd cellulose-forge
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
cellulose-forge --help
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`.

### Recommended GLYCAM installation

The repository provides an `environment.yml` containing CelluloseForge,
AmberTools, and ParmEd.
Create it from the repository root:

```bash
git clone https://github.com/askforarun/cellulose-forge.git
cd cellulose-forge
conda env create -f environment.yml
conda activate cellulose-forge
cellulose-forge doctor
```

AmberTools supplies `antechamber`, `parmchk2`, and `tleap`; the current GLYCAM
adapter uses `tleap`, while ParmEd converts and writes the matched GROMACS
topology. The editable package entry in `environment.yml` installs the local
CelluloseForge checkout, so run `conda env create` from the repository root.
GROMACS is not installed by this environment; install it separately when
preprocessing or simulation validation is required.

To update an existing environment after the file changes:

```bash
conda env update -n cellulose-forge -f environment.yml --prune
```

Users who only need coordinate generation or CHARMM36 construction may use the
lighter `uv` or `pip` installation above instead.

### Install the CHARMM36 force field

After installing CelluloseForge, download and install the supported official
CHARMM36/CGenFF release:

```bash
cellulose-forge forcefield install charmm36
```

When using the `uv` environment from this repository, run:

```bash
uv run cellulose-forge forcefield install charmm36
```

The installer downloads the pinned February 2026 CHARMM36/CGenFF 5.0 GROMACS
archive from the MacKerell Laboratory, verifies its SHA-256 checksum, validates
the required files, and installs it under the user data directory. Confirm the
exact path with:

```bash
cellulose-forge forcefield path charmm36
```

For an offline machine or compute cluster, first obtain the same official
archive and install from the local file:

```bash
cellulose-forge forcefield install charmm36 \
  --archive /path/to/charmm36-feb2026_cgenff-5.0.ff.tgz
```

Set `CELLULOSE_FORGE_DATA_DIR` before installation if the default
`~/.local/share/cellulose-forge` location is unsuitable. Normal builds discover
this installed release automatically; `--charmm-force-field-directory` is only
needed to override discovery deliberately.

### Install the OpenFF Sage environment

```bash
conda env create -f environment-openff.yml
conda activate cellulose-forge-openff
```

The environment pins OpenFF Toolkit, Interchange, NAGL, the NAGL model
package, and OpenMM. Without it, `--force-field openff` exits with an
installation message.

### Check external tools

Verify the external tools with one diagnostic command:

```bash
cellulose-forge doctor
```

`doctor` checks Python, NumPy, `tleap`, ParmEd, OpenMM, LAMMPS, and GROMACS,
reports which build modes are ready, and suggests a fix for anything missing.
Pass `--json` for machine-readable output. GROMACS is commonly installed
separately using the package manager or module system appropriate to the
workstation or cluster. Consult the
[GROMACS installation guide](https://manual.gromacs.org/current/install-guide/index.html).

If ParmEd is installed in a different Python environment, pass its interpreter
with `--parmed-python /path/to/python` to both `doctor` and `build`. Likewise,
a non-default `tleap` can be selected with `--tleap-executable /path/to/tleap`,
and OpenMM in another interpreter with `--openmm-python /path/to/python`.

## Verify the installation

```bash
cellulose-forge --version
cellulose-forge build --help
```

For a source checkout with development dependencies:

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run mypy src
```

## Quick start

### Local web interface

Install the optional web dependencies and start the loopback-only interface:

```bash
python -m pip install "cellulose-forge[web]"
cellulose-forge gui --workspace ~/cellulose-forge-web-builds
```

![CelluloseForge local GUI showing the guided workflow, installed capabilities and molecular structure preview](docs/assets/celluloseforge-gui.png)

*The local GUI guides request setup, review, building and structure inspection in
one browser workflow.*

The GUI reviews requests before creating a workspace and requires an explicit
confirmation before execution. It supports coordinate-only, GLYCAM, CHARMM36,
OpenFF Sage, OPLS-AA and OPLS-AA-SEI builds within the capabilities reported by
the installed core. It shows build progress and logs, renders generated
structures with the bundled offline viewer, and provides a verified ZIP
containing the report-declared engine files, a sanitized build report and a
checksum manifest. Selective chain- or layer-based position restraints use the
same shared request model as the CLI.

CHARMM36 can use the pinned installation from
`cellulose-forge forcefield install charmm36`; GLYCAM requires AmberTools
(`tleap`). OpenFF Sage runs inside the GUI's own Python environment, so start the
GUI from the environment created with `environment-openff.yml`; OPLS OpenMM and
LAMMPS output can use a separate interpreter given with `--openmm-python`.
CHARMM Drude and AMOEBA builds remain command-line workflows. Local parameter paths and executable choices are launch settings,
not browser inputs. The optional assistant panel proposes values through a local
Ollama model but cannot approve a build. See the [local GUI guide](docs/gui.md)
or run `cellulose-forge gui --help`.

### Unit cell

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape unit-cell \
  --output ibeta_unit_cell.pdb
```

### Periodic bulk crystal

The values supplied to `--cells` are repetitions along the crystallographic
`a`, `b`, and `c` axes. Bulk geometry contains complete crystallographic unit
cells.

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape bulk \
  --cells 4 4 5 \
  --output ibeta_4x4x5_bulk.pdb
```

### I-beta `(110)` slab using exact counts

Degree of polymerization is the number of anhydroglucose units in each chain.
The current slab builder requires an even value. I-beta `(110)` slabs also
require an even `--chains-per-layer` so the transverse periodic box contains a
complete origin/center-chain lattice repeat. Dimension-based width requests
round upward to the next even chain count automatically.

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape slab \
  --face 1 1 0 \
  --layers 4 \
  --chains-per-layer 20 \
  --degree-polymerization 12 \
  --chain-boundary finite \
  --vacuum 30 \
  --output ibeta_110_slab.pdb
```

> **Finite-chain simulation boxes require longitudinal padding.** The
> `--vacuum` option pads the slab-normal direction; it does not separate the
> chemically capped chain ends from their periodic images. Before using a
> finite slab with GROMACS, supply at least 3 Å of chain-direction padding with
> `--padding-longitudinal` (for example, `--padding-longitudinal 20`). Without it, terminal atoms can
> overlap their periodic images and produce catastrophically large nonbonded
> energies. Values below 12 Å produce a warning because the ends may remain
> within a typical nonbonded cutoff; validated examples use 12--20 Å. Periodic
> chains must instead use zero longitudinal padding because
> their final and first residues are intentionally bonded across the box.

### I-beta `(110)` slab using physical dimensions

Dimensions are specified in angstrom. CelluloseForge rounds upward to complete
chains, molecular layers, and cellobiose repeats, and records the realized
dimensions in the output metadata.

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape slab \
  --face 1 1 0 \
  --slab-width 120 \
  --slab-thickness 25 \
  --slab-length 60 \
  --chain-boundary periodic \
  --vacuum 30 \
  --output ibeta_110_sized_slab.pdb
```

Sizing is selected independently for each axis. Supply exactly one option from
each pair: `--chains-per-layer` or `--slab-width`, `--layers` or
`--slab-thickness`, and `--degree-polymerization` or `--slab-length`. This
allows hybrid requests such as four exact layers with minimum 40 Å width and
40 Å chain length:

```bash
cellulose-forge build \
  --allomorph I-beta --shape slab --face 1 1 0 \
  --layers 4 --slab-width 40 --slab-length 40 \
  --chain-boundary finite --vacuum 30 \
  --output ibeta_110_hybrid.pdb
```

### Fibril cross-sections

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape fibril \
  --fibril-model 36-chain \
  --degree-polymerization 12 \
  --chain-boundary periodic \
  --vacuum 30 \
  --output ibeta_36chain_dp12.pdb
```

The preset is an explicit published chain arrangement, not an ideal regular
hexagon. Cellulose III-I has no supported 36-chain reference preset.

The development branch also provides I-beta 18- and 24-chain profiles:

```bash
cellulose-forge build \
  --allomorph I-beta --shape fibril \
  --fibril-model 18-chain \
  --degree-polymerization 12 --chain-boundary periodic \
  --vacuum 30 --output ibeta_18chain_dp12.pdb
```

The 18-chain profile is `2,3,4,4,3,2`; the 24-chain profile is
`3,4,5,5,4,3`. Rows are listed from low to high Cartesian `z`. A custom
profile within the validated I-beta 36-chain lattice envelope can be supplied
directly:

```bash
cellulose-forge build \
  --allomorph I-beta --shape fibril \
  --fibril-profile 1,2,3,2,1 \
  --degree-polymerization 12 --chain-boundary periodic \
  --vacuum 30 --output ibeta_custom_dp12.pdb
```

The 18-/24-chain and custom-profile paths currently support I-beta only. A
custom row list is a geometric request and is not described as a
literature-defined fibril unless its exact arrangement has a cited source.

For independent transverse box control, use `--padding-x` for Cartesian `x`
and `--padding-y` for the second transverse direction, Cartesian `z`. Both
values are total padding and are divided equally between opposite sides. For a
finite fibril, `--padding-longitudinal` controls total padding beyond the
chain ends along the chain axis:

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape fibril \
  --fibril-model 36-chain \
  --degree-polymerization 12 \
  --chain-boundary finite \
  --padding-x 30 \
  --padding-y 40 \
  --padding-longitudinal 20 \
  --output ibeta_36chain_finite_padded.pdb
```

For periodic chains, the y box length is fixed by the crystallographic repeat;
nonzero `--padding-longitudinal` is rejected because it would break the covalent bond
across the boundary. `--vacuum N` remains a shorthand that applies `N` total
padding to both transverse directions unless the corresponding option
overrides it. The historical `--padding-z` spelling is accepted as a
deprecated alias.

## Chitin and mannan

### Chitin

`--polymer chitin` builds alpha- and beta-chitin unit cells, periodic bulk
crystals, and chain-parallel slabs:

```bash
cellulose-forge build --polymer chitin --allomorph alpha \
  --shape bulk --cells 4 2 3 --output alpha_chitin.pdb
```

The alpha-chitin structure (P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>, 293 K) is
from Sikorski, Hori and Wada, *Biomacromolecules* 2009, 10, 1100-1105
(doi:10.1021/bm801251e); its disordered hydroxymethyl group is selected with
`--o6-conformation major|minor`. Anhydrous beta-chitin (P2<sub>1</sub>, setting P 1 1 2<sub>1</sub>, 293 K) is from
Nishiyama, Noishiki and Wada, *Macromolecules* 2011, 44, 950-957
(doi:10.1021/ma102240r). Residues are written as `NAG`, and every residue's
C1-C5 configuration is checked against N-acetyl-beta-D-glucosamine.

Chitin slabs use the same general reciprocal-lattice construction as cellulose,
for any `(h k 0)` face and finite or periodic chains:

```bash
cellulose-forge build --polymer chitin --allomorph beta --shape slab \
  --face 1 0 0 --layers 3 --chains-per-layer 4 --degree-polymerization 6 \
  --chain-boundary periodic --vacuum 20 --output beta_chitin_100.pdb
```

`--force-field charmm36` builds chitin with the CHARMM36 `BGLCNA` residue,
linked by the `14bb` patch, for GROMACS and, with `--md-engine openmm` or
`--md-engine lammps`, for OpenMM and LAMMPS:

```bash
cellulose-forge build --polymer chitin --allomorph beta --shape slab \
  --face 1 0 0 --layers 3 --chains-per-layer 4 --degree-polymerization 6 \
  --chain-boundary periodic --vacuum 20 --force-field charmm36 --output beta_chitin_100
```

The output directory contains `chitin_charmm36.itp` (cellulose keeps
`cellulose_charmm36.itp`), `system.top`, `structure.gro`, the run inputs, and
a local `charmm36.ff`. Each residue carries the two acetyl impropers. Finite
chains use free-sugar termini: the reducing end keeps O1/HO1 (-0.18 e) and the
non-reducing end keeps HO4 (+0.18 e). Position restraints for chitin use the
`POSRES_CHITIN` define.

`--force-field glycam` uses the GLYCAM06j-1 `0YB`, `1YB`, and `4YB`
N-acetylglucosamine residues. GROMACS output supports finite and covalently
periodic chitin chains; native Amber output is additionally available for
finite chains. The amide H-N-C-O 1-4 interaction uses GLYCAM's distinct
SCEE=1.2 and SCNB=2.0 scaling and is written explicitly in GROMACS rather than
being forced into the unity scaling used by the carbohydrate torsions. A
finite beta-chitin slab was evaluated on identical coordinates with `sander`
and double-precision GROMACS: every bonded and 1-4 category agreed within
0.000124 kcal/mol after accounting for the engines' Coulomb constants.
OpenMM and LAMMPS output preserve the same mixed scaling for finite and
covalently periodic chains. OpenMM stores the affected pairs as native
nonbonded exceptions. LAMMPS uses explicit tabulated 1-4 corrections for only
the affected atom pairs; these are an evaluation mechanism, not additional
chemical bonds. Across alpha/beta slabs and periodic bulk crystals, bonded and
explicit-pair energies agree with double-precision GROMACS within 8.4 × 10^-6
relative difference.

```bash
cellulose-forge build --polymer chitin --allomorph beta --shape slab \
  --face 1 0 0 --layers 3 --chains-per-layer 4 --degree-polymerization 6 \
  --chain-boundary periodic --vacuum 20 --force-field glycam \
  --md-engine gromacs --md-engine openmm --md-engine lammps \
  --output beta_chitin_glycam
```

Native Amber output remains finite-chain-only. OpenFF Sage output
is available for anhydrous alpha/beta periodic bulk crystals and finite or
periodic slabs in GROMACS and OpenMM; chitin fibrils remain unavailable.

### Mannan

`--polymer mannan` currently builds coordinate-only Mannan I unit cells and
periodic bulk crystals:

```bash
cellulose-forge build --polymer mannan --allomorph I \
  --shape bulk --cells 4 4 5 --output mannan_i.pdb
```

The model uses the orthorhombic P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub> cell
(`a = 8.92`, `b = 7.21`, `c = 10.27` A) and antiparallel two-fold helices of
Chanzy *et al.*, *Macromolecules* 1987, 20, 2407-2413
(doi:10.1021/ma00176a014). Table I supplies the non-hydroxyl coordinates and
the paper supplies the chain transforms. The tabulated O1 duplicates the
screw-related O4 glycosidic oxygen and is stored once as O4. Hydroxyl
hydrogens, absent from the table, are modelled with tetrahedral C-O-H geometry
toward acceptors in the reported hydrogen-bond network and are identified as
modelled in the package-data provenance and build report. Their coupled
torsions avoid periodic hydrogen clashes while preserving the primary heavy
atoms. The Table I O3...O5 contact is 2.385 A, shorter than later refinements;
any future force-field use must therefore begin with a restrained relaxation
of the modelled hydrogens.

Slabs and force-field output remain disabled for mannan until separately
implemented and validated. Mannan II is not yet enabled because its hydrated
four-chain atomic model and water sites must first be recovered and audited
against the primary structural source; it will not be inferred from Mannan I.

## Force-field workflows

### GLYCAM and GROMACS

Select `--force-field glycam` and provide an output directory instead of a
coordinate filename:

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape fibril \
  --fibril-model 36-chain \
  --degree-polymerization 12 \
  --chain-boundary periodic \
  --vacuum 30 \
  --force-field glycam \
  --output ibeta_fibril
```

CelluloseForge asks `tleap` to construct one GLYCAM chain, converts that
reference with ParmEd, maps the crystallographic coordinates into GLYCAM atom
order, and repeats the topology for the generated chains.

For cellulose II, the diffraction dataset does not contain hydroxyl-hydrogen
coordinates. Force-field output constructs HO2, HO3, and HO6 on an exact
tetrahedral cone (0.96 A O-H, 108.5 degree C-O-H). Hydrogens are placed class
by class (HO3, HO2, HO6) so that equivalent hydroxyls are treated identically:
HO3 takes the intrachain O3-H...O5 bond present in every cellulose allomorph,
while HO2 and HO6 use the chain-specific acceptors identified by neutron
diffraction: O2o-H...O6o, O6o-H...O6c, O2c-H...O2o and O6c-H...O2c. The
diffraction-derived heavy-atom coordinates remain unchanged; minimize before
dynamics. Origin and center
chains are mapped in opposite residue directions to preserve the allomorph's
antiparallel connectivity. This construction is recorded in
`build_report.json`.

Preprocess and minimize the generated system with GROMACS:

```bash
gmx grompp \
  -f ibeta_fibril/minim.mdp \
  -c ibeta_fibril/structure.gro \
  -p ibeta_fibril/system.top \
  -o ibeta_fibril/minim.tpr

gmx mdrun -deffnm ibeta_fibril/minim
```

### CHARMM36

Install the pinned official February 2026 CHARMM36/CGenFF 5.0 GROMACS port once:

```bash
cellulose-forge forcefield install charmm36
```

Build a finite cellulose I-beta (110) slab with native CHARMM36/GROMACS
topology:

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape slab \
  --face 1 1 0 \
  --layers 4 \
  --chains-per-layer 20 \
  --degree-polymerization 12 \
  --chain-boundary finite \
  --vacuum 30 \
  --padding-longitudinal 20 \
  --force-field charmm36 \
  --output ibeta_110_charmm36
```

The output directory contains chemically complete `structure.gro` and
`structure.pdb` files in force-field atom order, the original diffraction-derived
geometry as `crystal_structure.pdb`, `cellulose_charmm36.itp`, `system.top`,
`minim.mdp`, `nvt.mdp`, the pinned local force-field files, and
`build_report.json`. Preprocess it with:

```bash
gmx grompp \
  -f ibeta_110_charmm36/minim.mdp \
  -c ibeta_110_charmm36/structure.gro \
  -p ibeta_110_charmm36/system.top \
  -o ibeta_110_charmm36/minim.tpr

gmx mdrun -deffnm ibeta_110_charmm36/minim
```

The installer verifies the archive checksum and records a stable local release;
upstream updates are adopted only through an explicit CelluloseForge update.
CelluloseForge reads `BGLC` from the installed force field, applies finite or
cyclic `14bb` linkages, and writes matched GRO/ITP/TOP output
directly without a reference-chain ITP, VMD, or `psfgen`. See
the [full tutorial](docs/tutorial.md#11-generate-charmm36gromacs-systems) for
finite and periodic examples and [`docs/charmm36.md`](docs/charmm36.md) for
the implementation.

### AMOEBA

CelluloseForge can construct dry, finite slabs of cellulose I-beta, II and
III-I, plus the supported I-alpha, I-beta and II fibrils, with the
published AMOEBA beta-(1->4)-D-glucose model. Supported chain lengths are DP
2, 4, 6, 8 and 10. OpenMM reads the generated Tinker-format XYZ topology and
the audited parameter file through its `TinkerFiles` interface; this does not
constitute support for the Tinker MD engine. The generated OpenMM smoke run is
NVT so that pressure coupling cannot collapse the vacuum around a slab or
fibril. Parameters are transferred without refitting across allomorphs, so this
construction and execution support does not establish force-field accuracy or
relative crystal stability.

I-alpha slabs are temporarily refused because the shared slab builder can
create close contacts across the lateral periodic seam for some chain counts.
The I-alpha 36-chain fibril has no such seam and remains supported. The slab
geometry will be corrected and revalidated across all force fields separately.

The source repository has no explicit licence file, so CelluloseForge neither
bundles nor downloads its parameter files. Supply a local checkout of the
audited source commit; the accepted parameter and topology files are pinned by
SHA-256 and modified files are refused.

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape fibril \
  --fibril-model 18-chain \
  --degree-polymerization 6 \
  --chain-boundary finite \
  --vacuum 30 \
  --padding-longitudinal 20 \
  --force-field amoeba \
  --md-engine openmm \
  --amoeba-source-directory /path/to/Newman_D-Glucose_2026 \
  --output amoeba_ibeta_fibril
```

The output contains `structure.xyz`, a local copy of the user-supplied cleaned
parameter file, `build_report.json`, and `run_amoeba_openmm.py`. This is a
validated finite-chain construction and OpenMM execution scope. Periodic
chains, water, a III-I fibril, general force-field accuracy and
Tinker-versus-OpenMM energy agreement remain outside that scope. See
[`ADR 0009`](docs/decisions/0009-polarizable-amoeba.md).

The OpenMM runner disables the isotropic vdW long-range correction because
slabs and fibrils contain transverse vacuum. OpenMM's Tinker-format reader
enables it by default, so the runner overrides the resulting force explicitly.
AMOEBA restraints use `--restrain-chains` or `--restrain-layers` together with
`--restraint-force FX FY FZ`. The generated OpenMM force acts only on the real
heavy atoms of the selected chains by default. The optional canonical-name
filter and independent Cartesian force constants are supported.

### OpenFF Sage

CelluloseForge includes an optional OpenFF Sage 2.3 backend for
finite and periodic cellulose slabs and fibrils, periodic cellulose bulk
crystals, and anhydrous alpha/beta-chitin slabs and periodic bulk crystals,
with GROMACS and OpenMM output in the same layout as GLYCAM and CHARMM36. It
constructs the molecular graph directly and assigns NAGL charges; AmberTools is
not required. Model construction is validated, but force-field accuracy for
crystalline cellulose or chitin has not been assessed.

```bash
conda activate cellulose-forge-openff
cellulose-forge build \
  --allomorph I-beta --shape fibril --fibril-model 36-chain \
  --degree-polymerization 6 --chain-boundary periodic --vacuum 20 \
  --force-field openff --md-engine gromacs --md-engine openmm \
  --output openff_ibeta_fibril
```

Chitin fibrils, mannan, Amber, LAMMPS, unit cells, finite bulk crystals, and
position restraints are rejected for OpenFF. See [`docs/openff.md`](docs/openff.md) for
the precise scope.

### OPLS-AA and OPLS-AA-SEI

`--force-field opls-aa` applies the OPLS-AA carbohydrate parameters of Damm et
al. (1997) and `--force-field opls-aa-sei` the OPLS-AA-SEI refinement of Kony
et al. (2002), which reparameterizes several torsions and divides 1-5
electrostatics within each residue by 1.26 (1-6 hydroxymethyl/C4-hydroxyl
pairs by 1.22). Both cover finite and periodic cellulose slabs and fibrils and
periodic bulk crystals, with GROMACS, OpenMM and LAMMPS output, and need no
external parameter files. The topologies are validated against the published
parameters and across the three engines; force-field accuracy for cellulose
has not been assessed.

```bash
cellulose-forge build \
  --allomorph I-beta --shape slab --face 1 1 0 \
  --layers 3 --chains-per-layer 4 --degree-polymerization 6 \
  --chain-boundary periodic --vacuum 30 \
  --force-field opls-aa-sei \
  --md-engine gromacs --md-engine openmm --md-engine lammps \
  --output opls_sei_ibeta_slab
```

In LAMMPS the SEI-scaled pairs are tabulated pseudo-bonds, so their energy
appears in `ebond`. Chitin, mannan, Amber, unit cells, finite bulk crystals
and position restraints are rejected. See [`docs/opls.md`](docs/opls.md) for
parameter sources, the three interpretations needed to apply the
monosaccharide parameters to cellulose, and each engine's representation.

### Selective chain position restraints

GLYCAM, CHARMM36, CHARMM Drude and AMOEBA builds can apply position restraints
to the real heavy atoms of selected chains. Hydrogens, Drude particles and
lone-pair virtual sites remain unrestrained. Chain and
transverse-layer IDs are deterministic, one-based identifiers reported in
`build_report.json`. Select explicit chains with `--restrain-chains` or
complete layers with `--restrain-layers`. The two selectors are mutually
exclusive. For example, this one-sided four-layer slab restrains the heavy
atoms in layers 1 and 2 while layers 3 and 4 remain fully flexible:

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape slab \
  --face 1 1 0 \
  --layers 4 \
  --chains-per-layer 20 \
  --degree-polymerization 12 \
  --chain-boundary finite \
  --vacuum 30 \
  --padding-longitudinal 20 \
  --force-field glycam \
  --restrain-layers 1 2 \
  --restraint-force 1000 1000 1000 \
  --output restrained_4layer_slab
```

Without another selector, every real heavy atom in those chains is restrained.
Add `--restrain-atom-names` to take the intersection with canonical
mapped-template names. This example holds only the pyranose-ring framework and
leaves C6, O6 and all hydroxyl groups mobile:

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape slab \
  --face 1 1 0 \
  --layers 4 \
  --chains-per-layer 20 \
  --degree-polymerization 12 \
  --chain-boundary finite \
  --vacuum 30 \
  --padding-longitudinal 20 \
  --force-field amoeba \
  --md-engine openmm \
  --amoeba-source-directory /path/to/audited/source \
  --restrain-layers 1 2 \
  --restrain-atom-names C1 C2 C3 C4 C5 O5 \
  --restraint-force 1000 1000 1000 \
  --output ring_restrained_4layer_slab
```

Canonical names are defined by CelluloseForge's mapped polymer templates, not
by backend-specific output names. For example, chitin `C7` is translated to
CHARMM36's `C` internally. Unknown names are rejected for the selected polymer,
and every selected chain must resolve at least one atom. Per-chain-specific
name lists are outside the current GROMACS molecule-topology model.

Slab and fibril layers are numbered from low to high Cartesian `z`. Fibril
cross-sections are displayed with the documented 90-degree counterclockwise
rotation, and their layers follow the explicit bottom-to-top rows of the
literature-defined preset. Within each fibril layer, chain IDs increase from
low to high Cartesian `x`. The generated topology separates free and restrained chains while
preserving the coordinate-to-topology order. The build report records the
layer-to-chain expansion and maps each selected chain ID to its GROMACS
molecule index and global atom range. Its `atom_selection` field records that
only heavy atoms in those chains are restrained.

The generated `minim.mdp` and `nvt.mdp` contain a commented `define` line.
Uncomment it, or add the define to your own MDP file, to enable the
restraints:

```ini
define = -DPOSRES_CELLULOSE
```

Then pass the reference coordinates with `gmx grompp -r`:

```bash
gmx grompp \
  -f restrained_4layer_slab/nvt.mdp \
  -c restrained_4layer_slab/structure.gro \
  -r restrained_4layer_slab/structure.gro \
  -p restrained_4layer_slab/system.top \
  -o restrained_4layer_slab/nvt.tpr
```

Omitting the define disables the restraints without requiring a new
structure or topology. Chitin uses `-DPOSRES_CHITIN`. The three values
supplied to `--restraint-force` are the x, y, and z force constants in
kJ mol$^{-1}$ nm$^{-2}$.

For LAMMPS output, the selected heavy-atom IDs are written as a LAMMPS group
and restrained with `fix spring/self`. For CHARMM36/NAMD output, the same
selectors write `restraints_namd.pdb` and activate NAMD harmonic restraints in
`run_namd.conf`. Both preserve selected chains and layers, leave zero-valued
axes free, and require equal nonzero axis force constants because each backend
uses one coefficient per atom.

CHARMM Drude uses the same NAMD restraint-PDB convention and an OpenMM
`CustomExternalForce`; AMOEBA uses the corresponding OpenMM force. OpenMM
supports independent X/Y/Z constants. NAMD stores one scalar coefficient, so
all nonzero requested axis constants must be equal; unsupported combinations
are refused before any output is written. Selected atoms carry a unit mask in
the restraint PDB, while NAMD's `constraintScaling` records the exact converted
force coefficient without PDB-field rounding.

## Output files and run inputs

### Coordinate-only mode

The filename extension selects PDB or PDBx/mmCIF. Every coordinate-only build
also writes a sibling `<structure>.build_report.json` containing the interpreted
geometry, chain count, derived degree of polymerization, and actual coordinate
filename:

```text
structure.pdb
structure.build_report.json
structure.cif
structure.mmcif
```

When `--chain-boundary finite` is selected for cellulose or chitin, the
coordinate-only file is chemically complete: O1/HO1 cap each reducing end and
HO4 caps each non-reducing end. These coordinates are generated before and
independently of force-field assignment. Periodic chains correctly remain
uncapped. Unit-cell and bulk coordinate-only files without a finite boundary
remain diffraction-derived crystallographic models.

Cellulose II requires one additional reconstruction step: its diffraction
definition omits HO2, HO3, and HO6. Finite chemically complete output models
those three hydroxyl hydrogens on every residue using the documented shared
hydrogen-placement procedure. The build report lists these generated atoms;
they are modelled coordinates, not diffraction-derived coordinates.

When physical slab dimensions are requested, the report records both the
requested and realized dimensions in `geometry_annotations`. The reported DP
is the even number of anhydroglucose units obtained by rounding the requested
chain-direction length upward to complete cellobiose repeats.

### Force-field mode

```text
ibeta_fibril/
├── structure.pdb       # chemically complete, in force-field atom order
├── crystal_structure.pdb # diffraction-derived diagnostic geometry
├── structure.gro       # GROMACS coordinates            (--md-engine gromacs)
├── system.top          # standalone GROMACS topology
├── minim.mdp           # GROMACS minimization input
├── nvt.mdp             # GROMACS 1 ps NVT smoke test
├── system.xml          # OpenMM system                  (--md-engine openmm)
├── state.xml           # OpenMM starting state
├── topology.cif        # OpenMM topology and coordinates
├── run_openmm.py       # configurable OpenMM runner
├── system.data         # LAMMPS data file               (--md-engine lammps)
├── in.cellulose        # LAMMPS input (in.chitin for chitin)
├── structure.prmtop    # Amber topology                 (--md-engine amber)
├── structure.inpcrd    # Amber coordinates
├── min.in              # Amber minimization input
├── nvt.in              # Amber 1 ps NVT smoke test
└── build_report.json   # inputs, provenance, counts, and generated files
```

Only the files for the selected engines are written.

Native Amber files describe the complete multi-chain system and use the same
mapped coordinates, periodic box, GLYCAM charges, and bonded topology as the
GROMACS output; they are available for finite GLYCAM chains only. See
[`docs/amber.md`](docs/amber.md).

OpenMM output needs only OpenMM to run (`pip install 'cellulose-forge[openmm]'`
or `environment.yml`). For periodic chains, every bonded force and the
nonbonded 1--4 exceptions use periodic boundary conditions. OpenMM barostats
move molecules rigidly, so periodic chains are run with the chain axis fixed;
use GROMACS for fully anisotropic NPT of periodic crystals. See
[`docs/openmm.md`](docs/openmm.md).

LAMMPS output (`--md-engine lammps`) writes `system.data` and
`in.cellulose`; generation uses OpenMM as a topology parser but does not
require GROMACS. The generated input performs a `run 0` energy check, not a
production simulation. Position restraints are not yet implemented. See
[`docs/lammps.md`](docs/lammps.md).

Existing scripts using `--topology-format gromacs|amber|both` remain valid but
emit a deprecation warning. New workflows should use `--md-engine`.

### Nonbonded settings in the generated inputs

| Force field | GROMACS (`minim.mdp`, `nvt.mdp`) | OpenMM (`system.xml`) | LAMMPS | Amber (`min.in`, `nvt.in`) |
|---|---|---|---|---|
| GLYCAM06j-1 | PME, plain 1.0 nm cut-off | PME, 1.0 nm cut-off | `lj/cut/coul/long 10.0` | `cut = 10.0` |
| CHARMM36 | PME, plain 1.0 nm cut-off (smoke test only, labelled in the file) | PME, 1.0 nm cut-off | `lj/charmmfsw/coul/long 10.0 12.0` (official force switch) | not available |
| OpenFF Sage | PME 0.9 nm; Lennard-Jones potential switch 0.8--0.9 nm | Sage switch 0.8--0.9 nm, PME 0.9 nm | not available | not available |
| OPLS-AA, OPLS-AA-SEI | PME, plain 1.0 nm cut-off | PME, 1.0 nm cut-off; geometric-mixing Lennard-Jones in a `CustomNonbondedForce` | `lj/cut/coul/long 10.0`, `mix geometric`; SEI pairs as tabulated pseudo-bonds | not available |

Long-range dispersion correction follows one rule in every engine: GLYCAM06,
OPLS-AA and Sage use it for bulk crystals and unit cells only, CHARMM36 never uses it,
and slabs and fibrils never use it. It appears as `DispCorr` in GROMACS, as
the flags of both nonbonded forces in OpenMM, as `pair_modify tail` in LAMMPS,
Native Amber output is finite-chain-only and therefore limited to slabs and
fibrils, where the isotropic correction is disabled; its `sander` inputs set
`vdwmeth=0` in Amber's `&ewald` namelist.

The generated inputs are smoke-test protocols, not production settings.
OpenMM files use `ewaldErrorTolerance = 5e-4`; GROMACS files use the default
`fourierspacing = 0.12` nm and PME order 4. For CHARMM36, GROMACS and OpenMM
use a plain 1.0 nm cut-off because OpenMM cannot reproduce the CHARMM force
switch and the two engines were validated with matching settings; production
CHARMM36 runs normally use `vdw-modifier = force-switch`, `rvdw-switch = 1.0`
and `rvdw = rcoulomb = 1.2`, which requires every box height above 2.4 nm. For
finite chains, ensure that the periodic box provides sufficient separation
between chain ends.

## Command reference

```text
cellulose-forge build --allomorph ALLOMORPH --shape SHAPE [OPTIONS] --output PATH
```

| Option | Values or units | Meaning |
|---|---|---|
| `--polymer` | `cellulose`, `chitin`, `mannan` | Crystalline polysaccharide (default `cellulose`) |
| `--allomorph` | cellulose `I-alpha`, `I-beta`, `II`, `III-I`; chitin `alpha`, `beta`; mannan `I` | Crystal allomorph |
| `--o6-conformation` | `major`, `minor` | Alpha-chitin hydroxymethyl position |
| `--shape` | `unit-cell`, `bulk`, `slab`, `fibril` | Structure type |
| `--cells NA NB NC` | positive integers | Bulk repetitions along `a`, `b`, and `c` |
| `--face H K L` | signed integers | Slab Miller index; the index along the allomorph's chain axis must be zero |
| `--layers` | positive integer | Complete molecular layers in an exact-count slab |
| `--chains-per-layer` | positive integer | Chains in each exact-count slab layer |
| `--degree-polymerization` | positive even integer | Residues per chain |
| `--slab-width` | angstrom | Minimum transverse width |
| `--slab-thickness` | angstrom | Minimum thickness normal to the surface |
| `--slab-length` | angstrom | Minimum chain-direction length |
| `--fibril-model` | `18-chain`, `24-chain`, `36-chain` | Named fibril preset; 18/24 currently require I-beta |
| `--fibril-profile` | comma-separated positive integers | Custom I-beta row counts from low to high Cartesian z |
| `--chain-boundary` | `finite`, `periodic` | Terminal groups or a covalent bond across the chain boundary |
| `--vacuum` | angstrom | Total transverse vacuum padding |
| `--padding-x` | angstrom | Total fibril x padding; overrides `--vacuum` for x |
| `--padding-y` | angstrom | Total fibril padding in its second transverse direction (Cartesian z); overrides `--vacuum` |
| `--padding-longitudinal` | angstrom | Total chain-axis padding; periodic chains require zero |
| `--padding-z` | angstrom | Deprecated alias for `--padding-longitudinal` |
| `--force-field` | `none`, `glycam`, `charmm36`, `openff`, `opls-aa`, `opls-aa-sei` | Coordinate-only construction or molecular-mechanics parameter set; support boundaries differ by polymer, shape and engine |
| `--md-engine` | `gromacs`, `amber`, `openmm`, `lammps` | Target engine; repeat for multiple outputs |
| `--topology-format` | `gromacs`, `amber`, `both` | Deprecated compatibility alias for GLYCAM builds |
| `--tleap-executable` | executable path | `tleap` used for GLYCAM builds |
| `--parmed-python` | Python path | Interpreter containing ParmEd |
| `--openmm-python` | Python path | Interpreter containing OpenMM |
| `--charmm-template` | ITP path | Optional periodic reference topology for regression studies |
| `--charmm-force-field-directory` | directory | Optional override for the installed CHARMM36 release |
| `--restrain-chains` | one or more IDs | Restrain selected deterministic chain IDs |
| `--restrain-layers` | one or more IDs | Restrain geometry-defined transverse layers |
| `--restrain-atom-names` | one or more canonical names | Optionally restrict selected chains/layers to named real heavy atoms |
| `--restraint-force` | `FX FY FZ` | Position-restraint force constants in kJ mol$^{-1}$ nm$^{-2}$ |
| `--output` | file or directory | Coordinate file for `none`; directory for force-field builds |

Run `cellulose-forge build --help` for the authoritative parser help.

## Large systems

PDB atom serial numbers are limited to five columns. If a requested PDB would
contain more than 99,999 atoms, CelluloseForge writes a sibling `.cif` file and
prints its path. It never silently truncates or wraps a PDB.

For a parameterized system exceeding this limit:

- use `structure.cif` for visualization and unambiguous identifiers;
- use `structure.gro` with `system.top` for GROMACS;
- use the compiled `.tpr` for simulation.

GRO atom and residue identifiers are also five-column fields and therefore wrap
for very large systems. GROMACS reads the coordinate records in topology order,
but mmCIF should be used when unique human-readable identifiers matter.

## Scientific conventions

### Slab orientation

Slabs use a simulation-oriented Cartesian frame compatible with GROMACS
semi-isotropic pressure coupling:

- transverse surface direction: `x`;
- cellulose chain direction: `-y`;
- outward surface normal and vacuum direction: `-z`.

The requested face is the low-`z` surface. Layers increase toward high `z`, and
chains within a layer are ordered from low `x` to high `x`.

### Chain identifiers

Chains have stable one-based numeric identifiers. PDB one-character chain labels
are reused after 62 chains, while the segment field records `C001`, `C002`, and
so on. Use numeric chain mappings or mmCIF identifiers for restraints and
analysis of large systems.

### Slab faces

Additional chain-parallel faces beyond the validated reference faces are
generated by the same reciprocal-lattice, whole-chain construction and should
be checked for the intended application. Following the Cellulose-Builder
convention for I-beta, `(100)` and `(010)` expose origin-chain layers, whereas
`(200)` and `(020)` expose center-chain layers halfway through the unit cell.

### Periodic box size

Every force-field build requires each perpendicular box height to exceed twice
the GROMACS/OpenMM nonbonded cutoff plus a 0.5 Å pair-list buffer on each side:
21 Å for GLYCAM06, CHARMM36, OPLS-AA and OPLS-AA-SEI (1.0 nm cutoff) and 19 Å
for OpenFF Sage (0.9 nm). GROMACS and OpenMM evaluate pairs by the
minimum-image convention. The 0.5 Å margin is a conservative CelluloseForge
policy, not a general pair-list requirement: the Verlet buffer GROMACS adds
before its own box check depends on the MD settings (temperature, time step,
`nstlist`, `verlet-buffer-tolerance`). With the generated inputs a 1.0 nm cutoff
was rejected on a 20.62 Å box and accepted on 21.04 Å; production settings
with longer time steps or neighbour-list intervals may need larger boxes. LAMMPS replicates ghost atoms for every periodic image and has no
such limit, but the same rule applies to every build so that all engines'
files remain usable. A slab or fibril with less transverse vacuum than the
longest interaction range (10 Å GLYCAM and OPLS, 12 Å CHARMM36, 9 Å Sage)
produces a warning, because the vacuum-based choice to disable dispersion correction then
no longer holds.

## Validation

Most validation establishes that CelluloseForge builds each force-field model
correctly and that the generated systems run. The scoped I-beta bulk benchmark
below additionally assesses lattice retention; it does not establish broader
structural or mechanical accuracy, which requires longer simulations and more
measured observables. Scripts are in
[`validation/`](validation/) and results in
[`validation/results/`](validation/results/); results files record the
CelluloseForge commit and software versions used.

### Anhydrous cellulose I-beta bulk-lattice benchmark

An anhydrous periodic cellulose I-beta bulk matrix produced the following
reported mean deviations from the diffraction reference lattice:

| Force field | Δa | Δb | Δc | Δγ | Δcell volume |
|---|---:|---:|---:|---:|---:|
| GLYCAM06j-1 | -2.08% | +0.22% | +3.88% | +0.70° | +1.80% |
| CHARMM36 | +1.43% | +1.59% | +0.67% | +1.72° | +3.33% |
| OpenFF Sage | -0.68% | -1.38% | +1.71% | +0.26° | -0.43% |
| OPLS-AA | +2.28% | -0.74% | +0.56% | +2.67° | +1.44% |
| OPLS-AA-SEI | +0.21% | -1.16% | +0.30% | +0.44° | -0.75% |

All differences use the sign convention **simulation minus experiment**. The
reference I-beta cell is from Nishiyama, Langan and Chanzy, *J. Am. Chem.
Soc.* 2002, 124, 9074-9082 (doi:10.1021/ja0257319).

Every case used a 4x4x3 I-beta supercell and three replicas (velocity seeds
17011, 27011, and 37011): steepest-descent minimization, 500 ps unrestrained
NVT at 300 K, 2 ns fully anisotropic Berendsen relaxation at 300 K and 1 bar,
and 100 ns fully anisotropic Parrinello--Rahman production in GROMACS. Only
production averages were used. Prepared inputs and the protocol are documented
in [`validation/npt_bulk_matrix/`](validation/npt_bulk_matrix/); the aggregate
values and their evidence limitation are recorded in
[`validation/results/ibeta_bulk_lattice_summary.json`](validation/results/ibeta_bulk_lattice_summary.json).

The table is a scoped, descriptive benchmark, not a universal force-field
ranking. The underlying per-replica summaries and trajectories are not
distributed in this repository, so the aggregate values cannot yet serve as
independently reproducible validation evidence. They do not validate
hydration, mechanics, other allomorphs, slabs, fibrils, CHARMM Drude, or
AMOEBA. Axis-specific deviations are reported because cell-volume agreement
can conceal compensating changes in individual lattice parameters.

### Crystallography and stereochemistry

- Unit cells: crystallographic cell, symmetry, and atom counts are tested for
  every allomorph.
- Geometry: right-handed slab orientation transforms are enforced, and
  stereocentre preservation is tested for supported allomorphs and reference
  faces. Every build checks the configuration of each residue (D-glucose for
  cellulose, N-acetyl-D-glucosamine at C1--C5 for chitin, beta-D-mannose at all
  five ring stereocentres for Mannan I).
- Chitin slabs: beta (100), (010), (110) and alpha (100), (010), (110) are tested
  for chain directions, periodic O4-C1 bonds, flat layers, an exact lattice
  repeat across the periodic box, and no interchain clashes. Reference faces
  for chitin force-field validation have not yet been selected from the
  literature.
- Mannan I: covalent distances, periodic O4-C1 linkages, antiparallel-chain
  packing, and interchain clashes are tested.
- Cellulose II modelled hydrogens: `validate_cellulose_ii_hydroxyls.py`
  records the hydrogen-bond network per chain. Every modelled hydroxyl
  hydrogen-bonds, identically in equivalent residues, and the network matches
  Table 3 of Langan, Nishiyama and Chanzy (1999): O3-H...O5 in both chains,
  O2o-H...O6o, O6o-H...O6c, O2c-H...O2o and O6c-H...O2c.

### Topology against reference tools

- GLYCAM06j-1: each chain is generated by `tleap` and converted by ParmEd;
  the multi-chain topology repeats that reference exactly. Chitin uses the
  official `0YB`, `1YB`, and `4YB` residues; its distinct amide 1-4 scaling is
  preserved as explicit GROMACS pair parameters.
- CHARMM36 cellulose: generated finite and periodic topologies match
  independent `psfgen` builds from the official CHARMM files, including all
  atom types, charges, and 2,883 bond, pair, angle, and dihedral interactions
  in the finite reference ([`docs/charmm36.md`](docs/charmm36.md)).
- CHARMM36 chitin: the finite DP6 topology matches an independent `psfgen`
  build from `top_all36_carb.rtf` (`validate_chitin_charmm36_reference.py`),
  covering atom properties, terminal composition, interaction graphs,
  impropers, 1-4 pairs, and function types. psfgen was used only to build the
  reference; CelluloseForge does not need it.

### GROMACS workflows

- Finite and periodic GLYCAM06j-1 and CHARMM36 slabs for I-alpha `(010)`,
  I-beta `(110)`, II `(110)`, and III-I `(110)`, and GLYCAM06j-1 and CHARMM36
  periodic bulk crystals of all four allomorphs, pass `gmx grompp` with zero
  warnings, minimization, and a 1 ps NVT smoke test.
- 36-chain fibrils: the geometry presets are tested, and periodic GLYCAM06j-1
  and finite and periodic CHARMM36 GROMACS workflows are validated.
- I-beta 18-chain finite and 24-chain periodic presets pass GROMACS
  preprocessing with GLYCAM and CHARMM36.
- Chitin CHARMM36: alpha and beta periodic bulk, periodic (1 0 0) slabs, and
  finite (1 0 0) slabs pass `gmx grompp`, minimization, and a 1 ps NVT smoke
  test (`validate_chitin_charmm36_gromacs.py`).
- Chitin GLYCAM06j-1: the same alpha/beta periodic-bulk and finite/periodic
  (1 0 0) slab matrix passes zero-warning preprocessing, minimization, and a
  1 ps NVT smoke test. A finite beta slab also passes native AmberTools
  `sander` minimization and NVT (`validate_chitin_glycam.py`).
- Large systems: a finite I-beta `(110)` slab with 100,800 crystallographic
  atoms was mapped to 102,000 GLYCAM atoms and passed GROMACS 2024.2
  `gmx grompp` with PME, zero warnings, and no `-maxwarn` allowance.

### Cross-engine energy agreement

- OpenMM against GROMACS (`validate_openmm_engine.py`): for all four
  cellulose allomorphs and both force fields, bonded and 1--4 energies agree
  within 8 × 10^-6 relative and total nonbonded energies within 1.3 × 10^-4
  with matching settings.
- LAMMPS against GROMACS and OpenMM (`validate_charmm36_engines.py`,
  [`docs/lammps.md`](docs/lammps.md)): the raw 1.8--2.5 × 10^-4
  total-potential gap for CHARMM36 cellulose slabs is almost entirely three
  documented LAMMPS conventions (the CHARMM Coulomb constant, constant 1-4
  offsets of `dihedral_style charmmfsw`, and the constant shift between CHARMM
  vfswitch and GROMACS force-switch). After removing them, total potentials
  agree within 2.7 × 10^-5 and every bonded and 1-4 term within 0.2 kJ/mol.
- Chitin CHARMM36: OpenMM and LAMMPS energies were compared with GROMACS term
  by term for alpha and beta, finite and periodic (1 0 0) slabs; bonded terms
  agree within 0.03 kJ/mol and nonbonded totals within 0.7 kJ/mol. LAMMPS
  impropers use `improper_style harmonic` with K = k/2.
- Amber: generated files reload in ParmEd with the expected atom count,
  residue count, total charge, and box, and complete a `sander` minimization
  ([`docs/amber.md`](docs/amber.md)).

### OpenFF Sage

Model construction is validated by the OpenFF validators and the provenance-
bearing results under [`validation/results/`](validation/results/):

- the molecular graph matches PubChem stereochemistry, and every C1--C5 centre
  is checked by signed parity at build time, with inversion and mirror
  negative controls in the validators;
- periodic chains receive complete, translationally identical bonded terms
  across the boundary, and NAGL charges are neutral and equivalent across
  residues;
- slabs, bulk crystals, and fibrils of every supported allomorph pass
  term-by-term OpenMM/GROMACS energy comparison and GROMACS and OpenMM
  minimization and 1 ps NVT; the exact shipped files are run as well.

Energies are accepted within an empirical mixed-precision criterion,
`max(1e-5, 4 eps32 sqrt(N))` relative, documented with its measured evidence
(`measure_openff_mixed_precision.py`). These checks do not establish the
accuracy of OpenFF Sage for crystalline cellulose or chitin.

### OPLS-AA and OPLS-AA-SEI

[`validation/validate_opls_cellulose.py`](validation/validate_opls_cellulose.py)
covers finite and periodic slabs and 36-chain fibrils and periodic bulk
crystals of every supported allomorph, for both variants
([`validation/results/opls_cellulose_matrix.json`](validation/results/opls_cellulose_matrix.json)):

- the Kony et al. Table 3 OPLS-AA torsions and every explicit bond and angle
  parameter equal the installed GROMACS `oplsaa.ff`;
- torsion, 1-4 and SEI-pair energies recomputed in NumPy agree with
  double-precision GROMACS, and the OPLS-AA-SEI minus OPLS-AA nonbonded energy
  equals the analytic effect of the scaling;
- OpenMM and LAMMPS agree with double-precision GROMACS term by term
  (bonds, angles, torsions, 1-4 and SEI pairs, Lennard-Jones) within 10^-6
  relative, and in Coulomb and total energy within 10^-5 of the total
  potential, on identical, unrounded coordinates; the LAMMPS SEI tables are
  compared separately with an independent recomputation of the SEI pairs;
- GROMACS (`grompp -maxwarn 0`, minimization, 1 ps NVT), the generated OpenMM
  runner (minimization and 1 ps) and the generated LAMMPS input all run.

These checks do not establish the accuracy of either force field for
crystalline cellulose.

### Polarizable validation protocols

The polarizable workflows were evaluated with two different kinds of tests:

| Model | System | Length and ensemble | Engine |
| --- | --- | --- | --- |
| CHARMM Drude / SWM4-NDP | Cellulose Iβ `(110)` slab with six layers, 10 DP12 chains per layer, an approximately 30 Å water film and 3,804 waters | 18 ns NVT production with dual Langevin, followed by a 400 ps NVT high-frequency trajectory; a separate Nosé–Hoover control continued for 1 ns plus 400 ps NVT | OpenMM 8.6.1, CUDA mixed precision |
| AMOEBA | Frozen cellulose–water clusters extracted from the interface structures, containing 7–14 waters and 198–390 atoms | Static cluster-energy calculations; no MD length or ensemble | OpenMM with AMOEBA-BIO-2018 water and mutual polarization |

The Drude runs assess stability for the stated hydrated slab and protocols.
The AMOEBA calculations assess the static cluster-energy workflow and do not
establish molecular-dynamics stability.

### What is not validated

- Force-field accuracy against experiment beyond the scoped anhydrous I-beta
  bulk-lattice benchmark above. In particular, that benchmark does not
  validate hydration, mechanics, other allomorphs, slabs, fibrils, Drude or
  AMOEBA accuracy.
- Simulation stability was tested where dynamics were performed, within the
  documented systems and protocols. Those results do not establish stability
  for every allomorph, geometry, environment or production protocol; the
  AMOEBA validation above is static rather than dynamical.
- Production protocols: the generated run inputs are starting points.

## Common errors

**`the periodic box must exceed N angstrom (twice the ... nonbonded cutoff plus a 0.5 angstrom pair-list buffer on each side) in every direction`**
: The box is too small for the force field's cutoff in at least one direction
  (21 Å for GLYCAM06, CHARMM36, OPLS-AA and OPLS-AA-SEI; 19 Å for OpenFF
  Sage). Increase `--cells`
  for bulk crystals, or `--chains-per-layer`, `--layers`,
  `--degree-polymerization`, the padding, or `--vacuum` for slabs and fibrils.

**`finite force-field chains require at least 3 angstrom longitudinal padding`**
: Finite chains need space between chain ends and their periodic images. Add
  `--padding-longitudinal 12` or more. Values between 3 and 12 Å are accepted
  with a warning.

**`finite-chain periodic-image clash: chain ... are ... angstrom apart`**
: Chain ends overlap their periodic images. Increase
  `--padding-longitudinal`.

**`--padding-longitudinal must be zero with --chain-boundary periodic`**
: Periodic chains are bonded across the box; chain-direction padding would
  break that bond. Remove the option or use `--chain-boundary finite`.

**Warning: `the slab|fibril has less than N angstrom of transverse vacuum`**
: Periodic images of the slab or fibril are within the interaction range, so
  the system is no longer an isolated surface and the vacuum-based choice to
  disable dispersion correction no longer holds. Use `--vacuum 20` or more.

**`native Amber output currently supports finite chains only`**
: Amber cannot minimum-image a bonded term across the chain boundary. Use
  `--chain-boundary finite` with longitudinal padding, or GROMACS or OpenMM for
  periodic chains.

**`--output must be a directory when --force-field glycam|charmm36 is selected`**
: Force-field builds write several files. Give a directory name without a file
  extension.

**`--chain-boundary finite|periodic is required ...`**
: Slabs, fibrils, and force-field builds need an explicit chain boundary. GLYCAM
  bulk crystals and unit cells require `--chain-boundary periodic`.

**`tleap executable was not found` / `Python executable for ParmEd was not found`**
: GLYCAM builds need AmberTools and ParmEd. Activate the `environment.yml`
  environment, or pass `--tleap-executable` and `--parmed-python`. Run
  `cellulose-forge doctor` to check every tool.

**`CHARMM36 ... is not installed; run 'cellulose-forge forcefield install charmm36'`**
: Install the pinned force field once, or use `--archive` with a local copy on
  offline machines.

**`OpenFF Sage support requires the optional OpenFF environment`**
: Create and activate `environment-openff.yml`.

**`OpenFF supports --md-engine gromacs and openmm only`**
: OpenFF covers cellulose slabs, fibrils, and periodic bulk crystals plus
  anhydrous alpha/beta-chitin slabs and periodic bulk crystals. Use GLYCAM06
  or CHARMM36 for other combinations.

**`OPLS-AA support is limited to cellulose` / `OPLS-AA and OPLS-AA-SEI support --md-engine gromacs, openmm, and lammps`**
: OPLS-AA and OPLS-AA-SEI cover cellulose slabs, fibrils, and periodic bulk
  crystals with GROMACS, OpenMM or LAMMPS output (no Amber, no restraints).

**`mannan force-field output is not implemented; use --force-field none`**
: Mannan I is coordinate-only.

**`chitin supports --force-field none, charmm36, glycam, or openff`**
: GLYCAM chitin supports GROMACS, OpenMM and LAMMPS, plus finite-chain Amber
  output. CHARMM36 supports GROMACS, OpenMM and LAMMPS. OpenFF
  supports GROMACS and OpenMM for anhydrous bulk crystals and slabs.

**`... requires an even degree of polymerization`**
: Slabs and 36-chain fibrils are built from complete cellobiose repeats; use an
  even `--degree-polymerization`.

**GROMACS: `The cut-off length is longer than half the shortest box vector`**
: This occurs if a generated MDP file is edited to a longer cutoff, for
  example the CHARMM36 production force switch (1.2 nm), on a box built for
  1.0 nm. Build a larger system so every box height exceeds 2.4 nm.

**A PDB was not written and a `.cif` file appeared instead**
: Not an error. PDB files cannot hold more than 99,999 atoms, so
  CelluloseForge writes mmCIF and prints its path.

## Full tutorial

The [step-by-step tutorial](docs/tutorial.md) covers installation, unit cells,
bulk crystals, exact-count and dimension-based slabs, alternative faces,
36-chain fibrils, GLYCAM generation, GROMACS preprocessing and minimization,
large systems, visualization, chain numbering, and troubleshooting.

## Workflow-manager and LLM-agent orchestration

CelluloseForge does not embed an LLM, and an LLM is never required. Its
deterministic CLI, JSON diagnostics, and JSON build reports allow an external
workflow manager or software agent to use exactly the same documented commands
as a human. Check dependency availability in machine-readable form first:

```bash
cellulose-forge doctor --json
```

For example, an external agent can translate this request:

> Build a validated cellulose I-beta (110) slab with 4 layers, 20 chains per
> layer, DP 12, finite chains, 30 angstrom vacuum, and GLYCAM output.

into the following independently reproducible action:

```bash
cellulose-forge build \
  --allomorph I-beta \
  --shape slab \
  --face 1 1 0 \
  --layers 4 \
  --chains-per-layer 20 \
  --degree-polymerization 12 \
  --chain-boundary finite \
  --vacuum 30 \
  --padding-longitudinal 20 \
  --force-field glycam \
  --output ibeta_110_slab
```

The generated `build_report.json` records the interpreted scientific choices
and realized system, including a residue-level C1 chirality check confirming
D-cellulose geometry. Consumers should inspect that report and run the normal
validation workflow instead of trusting an agent's textual account. A retained
proof-of-concept record is available in
[`validation/agent_orchestration_demo/`](validation/agent_orchestration_demo/).

### MCP server

Agents that speak the Model Context Protocol can use CelluloseForge through
five typed tools (`build`, `list_capabilities`, `check_build`, `doctor`,
`explain_provenance`) instead of a shell. The server wraps the same validated
CLI builders and adds no scientific logic; responses are compact summaries
with build IDs, and generated files stay in a configured workspace. Agents can
read the declared limits before acting: `cellulose-forge limitations` on the
command line, or `list_capabilities` with `limits=true` over MCP; see
[docs/limitations.md](docs/limitations.md).

```bash
pip install cellulose-forge
cellulose-forge-mcp --workspace ~/cf-builds
```

See [docs/mcp.md](docs/mcp.md) for client configuration, the safety model and
the measured token budgets.

### Local AI build assistant

`cellulose-forge chat` is a local AI agent powered by an Ollama model and
constrained by CelluloseForge's deterministic scientific rules. Describe the
system naturally, answer follow-up questions, and review the validated
proposal. CelluloseForge manages the model, deterministic request extraction
and scientific guardrails behind the conversation. It runs a build only after
explicit approval, chooses a protected workspace output automatically and
never overwrites an existing build.
The guarded schema includes the non-polarizable backends plus runnable finite
CHARMM Drude (NAMD/OpenMM) and AMOEBA (OpenMM) cellulose slabs and fibrils.
External polarizable parameter locations are never selected by the model.

```bash
ollama pull qwen3:8b
cellulose-forge chat --model qwen3:8b
```

The default endpoint is loopback-only. A non-local Ollama endpoint is refused
unless the user explicitly supplies `--allow-remote-ollama`, because doing so
sends the request text off the machine. See
[docs/assistant.md](docs/assistant.md) for the supported scope and safety
contract.

## Development and testing

```bash
uv sync --extra dev
uv run pytest --cov=cellulose_forge --cov-report=term-missing
uv run ruff check .
uv run mypy src
```

Continuous integration tests Python 3.11 and 3.13 on Linux and macOS, runs the
GROMACS, OpenMM, and LAMMPS workflows, and runs the OpenFF tests and reduced
OpenFF validators in their own environment.

## License

CelluloseForge is distributed under the GNU General Public License, version 3
or later. See [LICENSE](LICENSE) or [Licence.txt](Licence.txt).
