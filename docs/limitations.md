# Limitations

<!-- Generated from src/cellulose_forge/limitations.py by
     `cellulose-forge limitations --markdown`; do not edit by hand. -->

What CelluloseForge does not do, has not validated, or needs from the user. People and AI agents should read this before describing a build. Polymers: cellulose, chitin, mannan.

The same list is available from the command line (`cellulose-forge limitations`, optionally `--force-field` or `--polymer`, `--json` for machine-readable output) and from the MCP server (`list_capabilities` with `limits=true`).

## Stable refusal codes

Selected CLI refusals begin with a stable code in square brackets. MCP returns the same value in its structured `code` field. The initial compatibility layer covers these categories; other refusals remain human-readable but uncoded.

| Code | Meaning |
|---|---|
| `CF_POLARIZABLE_SCOPE` | The requested polymer, shape or build scope is unsupported by the polarizable force field. |
| `CF_CHAIN_BOUNDARY_SCOPE` | The requested finite or periodic chain boundary is unsupported for this build. |
| `CF_ENGINE_FORCE_FIELD_MISMATCH` | The requested MD engine and force-field combination is unsupported or incomplete. |
| `CF_REQUEST_LIMIT` | The request carries a non-finite number or exceeds a resource-safety ceiling of the MCP server, chat assistant or web interface. |
| `CF_REQUEST_SCOPE` | The request combines a polymer, allomorph, shape or geometry field that does not belong to the selected build scope. |

| Code | Applies to | Limitation |
|---|---|---|
| `polymer_only` | all builds | CelluloseForge builds the requested carbohydrate structure and its force-field topology. It does not currently add solvent, ions or other components; add them using tools appropriate to the chosen MD engine. |
| `inputs_not_production` | all builds | CelluloseForge writes structures, topologies and starting run inputs. It does not run production MD, and the generated run inputs are starting points, not protocols. |
| `launch_configuration` | all builds | Executables and external parameter locations are launch configuration. An agent cannot set them through tool arguments and must not guess paths. |
| `lattice_benchmark_scope` | cellulose, charmm36, glycam, openff, opls-aa, opls-aa-sei | The only accuracy-related benchmark is the anhydrous I-beta bulk lattice. It does not validate hydration, mechanics, other allomorphs, slabs or fibrils, and its per-replica data are not distributed. |
| `benchmark_stability_scope` | charmm36, glycam, openff, opls-aa, opls-aa-sei | Stability was evaluated in the anhydrous I-beta bulk benchmark. Results apply to the tested systems and protocols; other geometries and allomorphs have shorter engine and regression coverage. |
| `polarizable_stability_scope` | amoeba, charmm-drude | CHARMM Drude stability was evaluated for the documented hydrated cellulose slab and protocols. AMOEBA validation used static cellulose-water cluster energies and does not establish molecular-dynamics stability. |
| `unit_cell_coordinate_only` | unit-cell | A single unit cell is coordinate-only. Use a periodic bulk crystal for force-field output. |
| `mannan_coordinate_only` | mannan | Mannan I is coordinate-only: unit cell, bulk and crystal, with no force field. |
| `chitin_scope` | chitin | Chitin has no fibril builder and no OPLS, CHARMM Drude or AMOEBA output. |
| `amber_finite_glycam_only` | amber | Amber output exists only for finite GLYCAM chains. |
| `namd_charmm_only` | namd | NAMD output exists only for CHARMM36 and CHARMM Drude; CHARMM36 NAMD output needs the canonical CHARMM carbohydrate parameter file. |
| `drude_scope` | charmm-drude | CHARMM Drude: cellulose only, NAMD or OpenMM. Runnable output is finite-chain slabs and fibrils; periodic chains are construction-only. Needs user-supplied pinned Drude 2023 toppar streams. Evidence is finite-system engine regressions and matched NAMD-OpenMM polarization-response energies, not accuracy. |
| `amoeba_scope` | amoeba | AMOEBA: cellulose only, OpenMM only, finite-chain slabs and fibrils. Needs a user-supplied audited parameter source. Evidence is construction and OpenMM finite-energy smoke checks only; there is no independent Tinker energy comparison. |
| `assistant_explicit_approval` | assistant | The local chat assistant requires explicit approval before building. Approved builds run through CelluloseForge's validated builder in the configured workspace. |
