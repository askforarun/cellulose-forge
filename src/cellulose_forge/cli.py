"""Command-line interface for CelluloseForge."""

from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path

from cellulose_forge import __version__
from cellulose_forge.amber import write_glycam_amber_system
from cellulose_forge.amoeba import (
    AMOEBA_SOURCE_COMMIT,
    AMOEBA_SOURCE_REPOSITORY,
    validate_amoeba_source_directory,
    write_amoeba_system,
)
from cellulose_forge.assistant import DEFAULT_MODEL, run_chat
from cellulose_forge.charmm36 import (
    FiniteCharmm36Topology,
    PeriodicCharmm36Topology,
    derive_periodic_charmm36_topology,
    finite_charmm36_interaction_counts,
    map_finite_charmm36,
    map_periodic_charmm36,
    native_finite_charmm36_topology,
    native_periodic_charmm36_topology,
    periodic_charmm36_interaction_counts,
    write_charmm36_system,
)
from cellulose_forge.clashes import (
    validate_finite_periodic_image_contact,
    validate_periodic_glycosidic_bonds,
    validate_periodic_gromacs_topology_bonds,
)
from cellulose_forge.coordinates import write_coordinates, write_mapped_coordinates
from cellulose_forge.crystallography import AllomorphDefinition, MillerIndex, load_allomorph
from cellulose_forge.doctor import render_json, render_text, run_diagnostics
from cellulose_forge.drude import (
    DRUDE_RELEASE,
    validate_drude_toppar_directory,
    validate_namd_restraint_force,
    write_drude_namd_system,
)
from cellulose_forge.forcefields import (
    CHARMM36_RELEASE,
    discover_charmm36_directory,
    install_charmm36,
)
from cellulose_forge.geometry import (
    I_BETA_FIBRIL_PROFILES,
    BulkCrystal,
    build_36_chain_fibril,
    build_bulk_crystal,
    build_i_beta_profile_fibril,
    build_slab_with_sizing,
    build_unit_cell,
    validate_cellulose_chirality,
    validate_mannose_chirality,
    validate_pyranose_chirality,
)
from cellulose_forge.glycam import GLYCAM_LEAPRC, generate_glycam_gromacs_reference
from cellulose_forge.glycam_mapping import (
    GlycamMappedSystem,
    map_crystal_to_finite_glycam,
    map_crystal_to_periodic_glycam,
)
from cellulose_forge.gromacs import write_glycam_gromacs_system
from cellulose_forge.lammps import LammpsSystemFiles, write_lammps_system
from cellulose_forge.limitations import limitations_for
from cellulose_forge.limitations import render_markdown as render_limitations_markdown
from cellulose_forge.limitations import render_text as render_limitations_text
from cellulose_forge.mcp_server.core import ServerConfig
from cellulose_forge.mcp_server.schemas import REMOVED_SHAPES
from cellulose_forge.namd import (
    NamdSystemFiles,
    validate_charmm_parameter_file,
    validate_namd_one_four_pairs,
    write_namd_system,
)
from cellulose_forge.openff_sage import (
    SAGE_FORCE_FIELD,
    VALIDATION_SCOPE,
    build_sage_system,
    periodic_box_heights,
    write_sage_outputs,
    write_sage_report,
)
from cellulose_forge.openmm import (
    OpenMMSystemFiles,
    heavy_atom_restraints,
    write_openmm_system,
)
from cellulose_forge.opls import (
    OplsBuild,
    build_opls_system,
    topology_report,
    write_opls_report,
    write_opls_system,
)
from cellulose_forge.opls_engines import write_opls_lammps, write_opls_openmm
from cellulose_forge.polymer_mapping import map_chemically_complete_structure
from cellulose_forge.polymer_profiles import (
    POLYMER_PROFILES,
    capability_error,
    engine_capability_error,
)
from cellulose_forge.refusals import coded_refusal
from cellulose_forge.request_model import (
    ALLOMORPH_DEFINITIONS,
    MINIMUM_FINITE_PADDING_ANGSTROM,
)
from cellulose_forge.restraints import (
    ChainRestraints,
    group_mapped_chains,
    resolve_chain_restraints,
    resolve_mapped_restraint_atoms,
)
from cellulose_forge.run_inputs import (
    GROMACS_CUTOFF_ANGSTROM,
    INTERACTION_RANGE_ANGSTROM,
    PAIRLIST_BUFFER_ANGSTROM,
    dispersion_correction,
    is_vacuum_shape,
    write_amber_run_inputs,
    write_gromacs_run_inputs,
)

_CELLULOSE_ALLOMORPHS = ALLOMORPH_DEFINITIONS["cellulose"]
_CHITIN_ALLOMORPHS = ALLOMORPH_DEFINITIONS["chitin"]
_MANNAN_ALLOMORPHS = ALLOMORPH_DEFINITIONS["mannan"]
_MINIMUM_FINITE_LONGITUDINAL_PADDING_ANGSTROM = MINIMUM_FINITE_PADDING_ANGSTROM
_RECOMMENDED_FINITE_LONGITUDINAL_PADDING_ANGSTROM = 12.0
_OPLS_FORCE_FIELDS = frozenset({"opls-aa", "opls-aa-sei"})


def _parse_fibril_profile(value: str) -> tuple[int, ...]:
    """Parse a comma-separated, bottom-to-top fibril row profile."""
    try:
        rows = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "fibril profiles must be comma-separated positive integers"
        ) from error
    if not rows or any(row < 1 for row in rows):
        raise argparse.ArgumentTypeError(
            "fibril profiles must be comma-separated positive integers"
        )
    return rows


def _shape_name(value: str) -> str:
    """Name the replacement when a removed shape name is given."""
    replacement = REMOVED_SHAPES.get(value)
    if replacement is not None:
        raise argparse.ArgumentTypeError(
            f"the duplicate shape name {value!r} has been removed; use --shape {replacement}"
        )
    return value


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    """Create the top-level command-line parser."""
    parser = argparse.ArgumentParser(
        prog="cellulose-forge",
        description="Build crystalline cellulose structures for GROMACS simulations.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")
    build = subparsers.add_parser("build", help="build a cellulose, chitin, or mannan structure")
    build.add_argument(
        "--polymer",
        choices=["cellulose", "chitin", "mannan"],
        default="cellulose",
        help="crystalline polysaccharide (default: cellulose)",
    )
    build.add_argument(
        "--allomorph",
        choices=[*_CELLULOSE_ALLOMORPHS, *_CHITIN_ALLOMORPHS, *_MANNAN_ALLOMORPHS],
        required=True,
        help="cellulose: I-alpha, I-beta, II, III-I; chitin: alpha, beta; mannan: I",
    )
    build.add_argument(
        "--o6-conformation",
        choices=["major", "minor"],
        help=(
            "alpha-chitin hydroxymethyl conformation from the disordered refinement: "
            "major (occupancy 0.61, default) or minor (0.39)"
        ),
    )
    build.add_argument(
        "--shape",
        type=_shape_name,
        choices=["unit-cell", "bulk", "slab", "fibril"],
        required=True,
    )
    build.add_argument(
        "--cells",
        nargs=3,
        type=int,
        metavar=("NA", "NB", "NC"),
        help="unit-cell repetitions along crystallographic a, b, and c",
    )
    build.add_argument(
        "--face",
        nargs=3,
        type=int,
        metavar=("H", "K", "L"),
        help="signed Miller index of the exposed slab face",
    )
    build.add_argument("--layers", type=int, help="number of complete molecular slab layers")
    build.add_argument("--chains-per-layer", type=int, help="cellulose chains in each slab layer")
    build.add_argument(
        "--degree-polymerization",
        type=int,
        help="anhydroglucose units (AGUs) in each cellulose chain",
    )
    build.add_argument(
        "--fibril-model",
        choices=["18-chain", "24-chain", "36-chain"],
        help="named fibril cross-section",
    )
    build.add_argument(
        "--fibril-profile",
        type=_parse_fibril_profile,
        help=("custom I-beta row counts from low to high Cartesian z, for example 2,3,4,4,3,2"),
    )
    build.add_argument(
        "--chain-boundary",
        choices=["finite", "periodic"],
        help="finite termini or a covalent beta(1->4) bond across the chain boundary",
    )
    build.add_argument("--slab-width", type=float, help="minimum slab width in angstrom")
    build.add_argument("--slab-thickness", type=float, help="minimum slab thickness in angstrom")
    build.add_argument(
        "--slab-length", type=float, help="minimum chain-direction length in angstrom"
    )
    build.add_argument(
        "--vacuum",
        type=float,
        default=0.0,
        help="total slab-normal or fibril-transverse padding in angstrom (default: 0)",
    )
    build.add_argument(
        "--padding-x",
        type=float,
        help="total fibril padding along Cartesian x; overrides --vacuum for x",
    )
    build.add_argument(
        "--padding-y",
        type=float,
        help=(
            "total fibril padding along the second transverse direction "
            "(Cartesian z); overrides --vacuum"
        ),
    )
    build.add_argument(
        "--padding-longitudinal",
        type=float,
        help=(
            "total chain-direction padding for finite slabs or fibrils; "
            "periodic chains require zero"
        ),
    )
    build.add_argument(
        "--padding-z",
        type=float,
        help="deprecated alias for --padding-longitudinal",
    )
    build.add_argument(
        "--force-field",
        choices=[
            "none",
            "glycam",
            "charmm36",
            "charmm-drude",
            "amoeba",
            "openff",
            "opls-aa",
            "opls-aa-sei",
        ],
        default="none",
        help=(
            "write coordinates only or a force-field system; openff, opls-aa and "
            "opls-aa-sei are experimental"
        ),
    )
    build.add_argument(
        "--topology-format",
        choices=["gromacs", "amber", "both"],
        help="deprecated alias for --md-engine on GLYCAM builds",
    )
    build.add_argument(
        "--md-engine",
        choices=["gromacs", "amber", "openmm", "lammps", "namd"],
        action="append",
        help=(
            "target MD engine; repeat for multiple outputs (default: gromacs for "
            "force-field builds)"
        ),
    )
    build.add_argument(
        "--charmm-template",
        type=Path,
        help="externally supplied periodic CHARMM36 cellulose-chain ITP",
    )
    build.add_argument(
        "--charmm-force-field-directory",
        type=Path,
        help="CHARMM36 GROMACS force-field directory containing forcefield.itp",
    )
    build.add_argument(
        "--charmm-parameter-file",
        type=Path,
        help="canonical CHARMM carbohydrate PRM copied into NAMD output",
    )
    build.add_argument(
        "--drude-toppar-directory",
        type=Path,
        help=(
            "official CHARMM Drude 2023 directory containing the audited 2023a main and "
            "carbohydrate streams"
        ),
    )
    build.add_argument(
        "--amoeba-source-directory",
        type=Path,
        help=(
            "user-supplied checkout of WelbornGroup/Newman_D-Glucose_2026 at the "
            "audited source commit; CelluloseForge does not redistribute these files"
        ),
    )
    build.add_argument(
        "--drude-construction-only",
        action="store_true",
        help=(
            "write the CHARMM Drude PSF and coordinates without NAMD or OpenMM run "
            "inputs; required for periodic chains because neither engine images their "
            "cross-boundary lone-pair hosts correctly"
        ),
    )
    build.add_argument(
        "--tleap-executable",
        default="tleap",
        help="tleap executable used for GLYCAM reference generation",
    )
    build.add_argument(
        "--parmed-python",
        type=Path,
        help="optional Python interpreter containing ParmEd",
    )
    build.add_argument(
        "--openmm-python",
        type=Path,
        help="optional Python interpreter containing OpenMM",
    )
    restraint_selector = build.add_mutually_exclusive_group()
    restraint_selector.add_argument(
        "--restrain-chains",
        nargs="+",
        type=int,
        metavar="CHAIN_ID",
        help="sequential CelluloseForge chain IDs to restrain",
    )
    restraint_selector.add_argument(
        "--restrain-layers",
        nargs="+",
        type=int,
        metavar="LAYER_ID",
        help=("one-based transverse layers defined by the selected slab or fibril geometry"),
    )
    build.add_argument(
        "--restraint-force",
        nargs=3,
        type=float,
        metavar=("FX", "FY", "FZ"),
        help="heavy-atom position-restraint force constants in kJ mol^-1 nm^-2",
    )
    build.add_argument(
        "--restrain-atom-names",
        nargs="+",
        metavar="ATOM_NAME",
        help=(
            "optional canonical mapped-template atom names within the selected chains or "
            "layers; the default restrains all real heavy atoms"
        ),
    )
    build.add_argument("--output", type=Path, required=True)

    doctor = subparsers.add_parser(
        "doctor",
        help="check the environment for coordinate-only, GLYCAM, and GROMACS readiness",
    )
    doctor.add_argument(
        "--tleap-executable",
        default="tleap",
        help="tleap executable to check for GLYCAM reference generation",
    )
    doctor.add_argument(
        "--parmed-python",
        type=Path,
        help="Python interpreter to check for an importable ParmEd",
    )
    doctor.add_argument(
        "--openmm-python",
        type=Path,
        help="Python interpreter to check for an importable OpenMM",
    )
    doctor.add_argument(
        "--lammps-executable",
        default="lmp",
        help="LAMMPS executable to check for experimental LAMMPS output",
    )
    doctor.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    limitations = subparsers.add_parser(
        "limitations",
        help="list what CelluloseForge does not do, has not validated, or needs from you",
    )
    limitations.add_argument("--polymer", choices=sorted(POLYMER_PROFILES))
    limitations.add_argument(
        "--force-field",
        choices=sorted(
            {name for profile in POLYMER_PROFILES.values() for name in profile.force_fields}
        ),
    )
    limitations_format = limitations.add_mutually_exclusive_group()
    limitations_format.add_argument(
        "--json", action="store_true", help="emit machine-readable JSON"
    )
    limitations_format.add_argument(
        "--markdown", action="store_true", help="emit the full docs/limitations.md page"
    )

    forcefield = subparsers.add_parser(
        "forcefield", help="install or locate supported force-field data"
    )
    forcefield_subparsers = forcefield.add_subparsers(dest="forcefield_command", required=True)
    forcefield_install = forcefield_subparsers.add_parser(
        "install", help="download and install a supported force-field release"
    )
    forcefield_install.add_argument("name", choices=["charmm36"])
    forcefield_install.add_argument(
        "--archive",
        type=Path,
        help="install from a local official archive instead of downloading it",
    )
    forcefield_path = forcefield_subparsers.add_parser(
        "path", help="print the installed path of a supported force field"
    )
    forcefield_path.add_argument("name", choices=["charmm36"])
    chat = subparsers.add_parser(
        "chat", help="start a guarded conversation with a local Ollama model"
    )
    chat.add_argument("--model", default="qwen3:8b", help="installed Ollama model name")
    chat.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    chat.add_argument(
        "--allow-remote-ollama",
        action="store_true",
        help="permit a non-local Ollama URL; conversation text then leaves this machine",
    )
    chat.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd() / "cellulose-forge-builds",
        help="directory in which approved chat builds are created",
    )
    chat.add_argument("--charmm-parameter-file", type=Path)
    chat.add_argument("--charmm-force-field-directory", type=Path)
    chat.add_argument("--drude-toppar-directory", type=Path)
    chat.add_argument("--amoeba-source-directory", type=Path)
    chat.add_argument("--openmm-python")
    chat.add_argument("--parmed-python")
    chat.add_argument("--tleap-executable", default="tleap")
    chat.add_argument("--namd-executable", default="namd3")
    chat.add_argument("--build-timeout", type=float, default=3600.0)
    gui = subparsers.add_parser("gui", help="start the local CelluloseForge web interface")
    gui.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd() / "cellulose-forge-web-builds",
        help="directory reserved for local GUI jobs",
    )
    gui.add_argument("--charmm-parameter-file", type=Path)
    gui.add_argument("--charmm-force-field-directory", type=Path)
    gui.add_argument("--tleap-executable", default="tleap")
    gui.add_argument("--parmed-python")
    gui.add_argument("--openmm-python")
    gui.add_argument("--lammps-executable", default="lmp")
    gui.add_argument("--namd-executable", default="namd3")
    gui.add_argument("--build-timeout", type=float, default=3600.0)
    gui.add_argument("--assistant-model", default=DEFAULT_MODEL)
    gui.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    gui.add_argument("--port", type=int, default=8765, help="loopback port (default: 8765)")
    gui.add_argument("--no-open", action="store_true", help="do not open the browser")
    return parser


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0911, PLR0912, PLR0915
    """Run the command-line interface."""
    args = build_parser().parse_args(argv)
    if args.command == "gui":
        try:
            from cellulose_forge.web import run_gui  # noqa: PLC0415
        except ImportError as error:
            raise SystemExit(
                "the local GUI dependencies are missing; install cellulose-forge[web]"
            ) from error
        config = ServerConfig(
            workspace=args.workspace,
            charmm_parameter_file=args.charmm_parameter_file,
            charmm_force_field_directory=args.charmm_force_field_directory,
            tleap_executable=args.tleap_executable,
            parmed_python=args.parmed_python,
            openmm_python=args.openmm_python,
            lammps_executable=args.lammps_executable,
            namd_executable=args.namd_executable,
            build_timeout_seconds=args.build_timeout,
        )
        try:
            return run_gui(
                config,
                port=args.port,
                open_browser=not args.no_open,
                assistant_model=args.assistant_model,
                ollama_url=args.ollama_url,
            )
        except (RuntimeError, ValueError) as error:
            raise SystemExit(str(error)) from error
    if args.command == "chat":
        config = ServerConfig(
            workspace=args.workspace,
            charmm_parameter_file=args.charmm_parameter_file,
            charmm_force_field_directory=args.charmm_force_field_directory,
            drude_toppar_directory=args.drude_toppar_directory,
            amoeba_source_directory=args.amoeba_source_directory,
            tleap_executable=args.tleap_executable,
            parmed_python=args.parmed_python,
            openmm_python=args.openmm_python,
            namd_executable=args.namd_executable,
            build_timeout_seconds=args.build_timeout,
        )
        return run_chat(
            model=args.model,
            base_url=args.ollama_url,
            allow_remote=args.allow_remote_ollama,
            server_config=config,
        )
    if args.command == "limitations":
        if args.markdown:
            print(render_limitations_markdown(), end="")
            return 0
        limits = limitations_for(force_field=args.force_field, polymer=args.polymer, audience="cli")
        if args.json:
            print(
                json.dumps(
                    [{"code": limit.code, "summary": limit.summary} for limit in limits], indent=2
                )
            )
        else:
            print(render_limitations_text(limits))
        return 0
    if args.command == "forcefield":
        if args.forcefield_command == "install":
            installed = install_charmm36(archive_path=args.archive)
            print(f"Installed {CHARMM36_RELEASE}: {installed}")
        else:
            print(discover_charmm36_directory())
        return 0
    if args.command == "doctor":
        checks = run_diagnostics(
            tleap_executable=args.tleap_executable,
            parmed_python=str(args.parmed_python) if args.parmed_python else None,
            openmm_python=str(args.openmm_python) if args.openmm_python else None,
            lammps_executable=args.lammps_executable,
        )
        print(render_json(checks) if args.json else render_text(checks))
        optional_engines = {"gmx", "openmm", "charmm36", "lammps"}
        return 0 if all(check.ok for check in checks if check.name not in optional_engines) else 1
    if args.command == "build":
        _resolve_md_engines(args, build_parser())
        _validate_namd_options(args, build_parser())
        _validate_amoeba_options(args, build_parser())
        if args.padding_longitudinal is not None and args.padding_z is not None:
            build_parser().error(
                "--padding-longitudinal and deprecated --padding-z are mutually exclusive"
            )
        if args.padding_z is not None:
            warnings.warn(
                "--padding-z is deprecated; use --padding-longitudinal",
                FutureWarning,
                stacklevel=1,
            )
        args.padding_longitudinal = (
            args.padding_z if args.padding_longitudinal is None else args.padding_longitudinal
        )
        definition = _load_definition(args, build_parser())
        unsupported = capability_error(
            args.polymer,
            args.force_field,
            args.shape,
            args.md_engines,
            args.chain_boundary,
        )
        if unsupported is not None:
            code = (
                "CF_CHAIN_BOUNDARY_SCOPE"
                if "periodic chains" in unsupported or "finite chains" in unsupported
                else "CF_POLARIZABLE_SCOPE"
                if args.force_field in {"charmm-drude", "amoeba"}
                else None
            )
            build_parser().error(coded_refusal(code, unsupported) if code else unsupported)
        if args.shape != "fibril" and any(
            value is not None for value in (args.padding_x, args.padding_y)
        ):
            build_parser().error("--padding-x and --padding-y are valid only with --shape fibril")
        if args.shape not in {"slab", "fibril"} and args.padding_longitudinal is not None:
            build_parser().error("--padding-longitudinal is valid only with --shape slab or fibril")
        _validate_longitudinal_padding(args, build_parser())
        if args.shape in {"unit-cell", "bulk"} and args.chain_boundary == "finite":
            build_parser().error(
                "finite chains are supported only for slabs and fibrils; "
                "unit-cell and bulk crystal models are periodic"
            )
        if args.shape == "unit-cell":
            if args.cells is not None:
                build_parser().error("--cells is not valid with --shape unit-cell")
            crystal = build_unit_cell(definition)
        elif args.shape == "bulk":
            if args.cells is None:
                build_parser().error("--cells NA NB NC is required for bulk crystals")
            crystal = build_bulk_crystal(definition, tuple(args.cells))
        elif args.shape == "slab":
            crystal = _build_slab(args, definition, build_parser())
        else:
            crystal = _build_fibril(args, definition, build_parser())
        if args.force_field == "glycam":
            _check_force_field_box(args, crystal, build_parser())
            _write_glycam_build(args, crystal, build_parser())
        elif args.force_field == "charmm36":
            _check_force_field_box(args, crystal, build_parser())
            _write_charmm36_build(args, crystal, build_parser(), definition)
        elif args.force_field == "charmm-drude":
            _check_force_field_box(args, crystal, build_parser())
            _write_drude_build(args, crystal, build_parser(), definition)
        elif args.force_field == "amoeba":
            _check_force_field_box(args, crystal, build_parser())
            _write_amoeba_build(args, crystal, build_parser(), definition)
        elif args.force_field == "openff":
            _check_force_field_box(args, crystal, build_parser())
            _write_openff_build(args, crystal, build_parser(), definition)
        elif args.force_field in _OPLS_FORCE_FIELDS:
            _check_force_field_box(args, crystal, build_parser())
            _write_opls_build(args, crystal, build_parser(), definition)
        else:
            if any(
                value is not None
                for value in (
                    args.restrain_chains,
                    args.restrain_layers,
                    args.restraint_force,
                    args.restrain_atom_names,
                )
            ):
                build_parser().error("chain restraints require a supported force-field backend")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            chemical_atom_count = None
            if args.chain_boundary == "finite":
                try:
                    mapped = map_chemically_complete_structure(
                        crystal, args.chain_boundary, args.polymer
                    )
                except ValueError as error:
                    build_parser().error(str(error))
                written_path = write_mapped_coordinates(mapped, crystal, args.output)
                chemical_atom_count = mapped.atom_count
            else:
                written_path = write_coordinates(crystal, args.output)
            _write_coordinate_only_report(
                args,
                crystal,
                written_path,
                definition,
                chemical_atom_count=chemical_atom_count,
            )
            if written_path != args.output:
                written_atom_count = chemical_atom_count or crystal.atom_count
                print(
                    f"Requested structure has {written_atom_count} atoms; "
                    f"wrote mmCIF instead of PDB: {written_path}"
                )
    return 0


def _load_definition(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> AllomorphDefinition:
    """Resolve the polymer and allomorph options to a crystal definition."""
    if args.polymer == "cellulose":
        if args.allomorph not in _CELLULOSE_ALLOMORPHS:
            parser.error(f"cellulose allomorphs are {', '.join(_CELLULOSE_ALLOMORPHS)}")
        if args.o6_conformation is not None:
            parser.error("--o6-conformation applies only to alpha-chitin")
        return load_allomorph(_CELLULOSE_ALLOMORPHS[args.allomorph])
    if args.polymer == "mannan":
        if args.allomorph not in _MANNAN_ALLOMORPHS:
            parser.error(f"mannan allomorphs are {', '.join(_MANNAN_ALLOMORPHS)}")
        if args.o6_conformation is not None:
            parser.error("--o6-conformation applies only to alpha-chitin")
        return load_allomorph(_MANNAN_ALLOMORPHS[args.allomorph], polymer="mannan")
    if args.allomorph not in _CHITIN_ALLOMORPHS:
        parser.error(f"chitin allomorphs are {', '.join(_CHITIN_ALLOMORPHS)}")
    if args.o6_conformation is not None and args.allomorph != "alpha":
        parser.error("--o6-conformation applies only to alpha-chitin")
    if args.force_field == "charmm36" and args.charmm_template is not None:
        parser.error("--charmm-template is not supported for chitin")
    name = _CHITIN_ALLOMORPHS[args.allomorph]
    if args.o6_conformation == "minor":
        name = "alpha_o6_minor"
    return load_allomorph(name, polymer="chitin")


def _validate_polymer_chirality(crystal: BulkCrystal, polymer: str) -> dict[str, object]:
    if polymer == "cellulose":
        return validate_cellulose_chirality(crystal)
    if polymer == "mannan":
        return validate_mannose_chirality(crystal)
    return validate_pyranose_chirality(crystal, "N-acetyl-beta-D-glucosamine")


def _resolve_md_engines(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Resolve the engine selector and its deprecated topology-format alias."""
    if args.md_engine is not None and args.topology_format is not None:
        parser.error("--md-engine and deprecated --topology-format are mutually exclusive")
    if args.topology_format is not None:
        warnings.warn(
            "--topology-format is deprecated; use one or more --md-engine options",
            FutureWarning,
            stacklevel=1,
        )
        legacy_engines = {
            "gromacs": ("gromacs",),
            "amber": ("amber",),
            "both": ("gromacs", "amber"),
        }
        engines = legacy_engines[args.topology_format]
    elif args.md_engine is not None:
        engines = tuple(dict.fromkeys(args.md_engine))
    elif args.force_field == "none":
        engines = ()
    elif args.force_field == "charmm-drude":
        engines = ("namd",)
    elif args.force_field == "amoeba":
        engines = ("openmm",)
    else:
        engines = ("gromacs",)

    unsupported = engine_capability_error(args.polymer, args.force_field, engines)
    if unsupported is not None:
        parser.error(coded_refusal("CF_ENGINE_FORCE_FIELD_MISMATCH", unsupported))

    args.md_engines = engines


def _validate_amoeba_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate experimental AMOEBA inputs before crystal construction."""
    if args.force_field != "amoeba":
        if args.amoeba_source_directory is not None:
            parser.error(
                coded_refusal(
                    "CF_ENGINE_FORCE_FIELD_MISMATCH",
                    "--amoeba-source-directory requires --force-field amoeba",
                )
            )
        return
    if args.amoeba_source_directory is None:
        parser.error(
            coded_refusal(
                "CF_ENGINE_FORCE_FIELD_MISMATCH",
                "--force-field amoeba requires --amoeba-source-directory",
            )
        )
    if args.polymer != "cellulose":
        parser.error(
            coded_refusal(
                "CF_POLARIZABLE_SCOPE",
                "experimental AMOEBA output currently supports native cellulose only",
            )
        )
    if args.shape not in {"slab", "fibril"} or args.chain_boundary != "finite":
        code = (
            "CF_CHAIN_BOUNDARY_SCOPE"
            if args.shape in {"slab", "fibril"}
            else "CF_POLARIZABLE_SCOPE"
        )
        parser.error(
            coded_refusal(
                code,
                "experimental AMOEBA output currently supports finite slabs and fibrils only",
            )
        )
    if args.allomorph == "I-alpha" and args.shape == "slab":
        parser.error(
            "AMOEBA I-alpha slabs are temporarily unsupported because the shared slab "
            "builder can create close contacts across the lateral periodic seam; the "
            "I-alpha 36-chain fibril remains supported"
        )
    if args.degree_polymerization is None:
        parser.error("experimental AMOEBA output requires --degree-polymerization")
    try:
        validate_amoeba_source_directory(args.amoeba_source_directory, args.degree_polymerization)
    except ValueError as error:
        parser.error(str(error))


def _validate_namd_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate NAMD and shared CHARMM Drude inputs before writing output."""
    if args.drude_construction_only and args.force_field != "charmm-drude":
        parser.error(
            coded_refusal(
                "CF_ENGINE_FORCE_FIELD_MISMATCH",
                "--drude-construction-only requires --force-field charmm-drude",
            )
        )
    requested = "namd" in args.md_engines
    if args.force_field == "charmm-drude":
        if args.charmm_parameter_file is not None:
            parser.error(
                coded_refusal(
                    "CF_ENGINE_FORCE_FIELD_MISMATCH",
                    "--charmm-parameter-file is not used by --force-field charmm-drude",
                )
            )
        if args.drude_toppar_directory is None:
            parser.error(
                coded_refusal(
                    "CF_ENGINE_FORCE_FIELD_MISMATCH",
                    "--force-field charmm-drude requires --drude-toppar-directory",
                )
            )
        if args.chain_boundary == "periodic" and not args.drude_construction_only:
            parser.error(
                coded_refusal(
                    "CF_CHAIN_BOUNDARY_SCOPE",
                    "periodic CHARMM Drude chains are construction-only: three lone pairs per "
                    "chain have a host across the periodic boundary; NAMD and OpenMM do not "
                    "image those hosts correctly; pass --drude-construction-only to write only "
                    "the PSF and coordinates",
                )
            )
    if args.charmm_parameter_file is not None and not requested:
        parser.error(
            coded_refusal(
                "CF_ENGINE_FORCE_FIELD_MISMATCH",
                "--charmm-parameter-file requires --md-engine namd",
            )
        )
    if not requested:
        return
    if args.force_field == "charmm-drude":
        return
    if args.charmm_parameter_file is None:
        parser.error(
            coded_refusal(
                "CF_ENGINE_FORCE_FIELD_MISMATCH",
                "--md-engine namd requires --charmm-parameter-file",
            )
        )
    try:
        validate_charmm_parameter_file(args.charmm_parameter_file)
    except ValueError as error:
        parser.error(str(error))


def _polymer_report_fields(
    args: argparse.Namespace, definition: AllomorphDefinition
) -> dict[str, object]:
    """Return polymer and crystal-source fields for non-cellulose reports."""
    fields: dict[str, object] = {
        "polymer": args.polymer,
        "residue_name": definition.residue_name,
        "crystallographic_source": {
            "definition": f"{definition.polymer}/{definition.name}",
            "space_group": definition.space_group,
            "citation": definition.citation,
            "doi": definition.doi,
            "temperature_k": definition.temperature_k,
        },
    }
    if args.allomorph == "alpha":
        fields["o6_conformation"] = args.o6_conformation or "major"
    if args.polymer == "mannan":
        fields["modelled_hydrogen_coordinates"] = {
            "atoms": ["HO2", "HO3", "HO6"],
            "source": "modelled; absent from the primary Table I coordinate set",
            "geometry": "0.96 A O-H and 109.5 degree C-O-H",
            "short_primary_contact": "O3...O5 = 2.385 A",
            "requires_restrained_relaxation_before_force_field_use": True,
        }
    return fields


def _write_coordinate_only_report(
    args: argparse.Namespace,
    crystal: BulkCrystal,
    coordinate_path: Path,
    definition: AllomorphDefinition,
    *,
    chemical_atom_count: int | None = None,
) -> Path:
    """Write a sibling build report for a coordinate-only construction."""
    requested_output = Path(args.output)
    report_path = requested_output.with_suffix(".build_report.json")
    report = {
        "cellulose_forge_version": __version__,
        "allomorph": crystal.allomorph,
        "shape": args.shape,
        "force_field": "none",
        "md_engines": list(args.md_engines),
        "chain_boundary": args.chain_boundary,
        "degree_polymerization": _crystal_degree_polymerization(crystal),
        "chain_count": len(set(crystal.chain_numbers)),
        "crystallographic_atom_count": crystal.atom_count,
        "written_atom_count": chemical_atom_count or crystal.atom_count,
        "requested_output": str(requested_output),
        "outputs": {"coordinates": coordinate_path.name},
        "geometry_annotations": list(crystal.annotations),
        "chirality_validation": _validate_polymer_chirality(crystal, args.polymer),
    }
    if chemical_atom_count is not None:
        report["chemical_atom_count"] = chemical_atom_count
        if crystal.allomorph == "II":
            report["generated_coordinates"] = {
                "terminal_caps": ["O1", "HO1", "HO4"],
                "modelled_hydroxyl_hydrogens": ["HO2", "HO3", "HO6"],
                "scope": "each anhydroglucose residue for hydroxyl hydrogens",
                "reason": "the cellulose II diffraction definition omits HO2, HO3, and HO6",
            }
    if args.polymer != "cellulose":
        report.update(_polymer_report_fields(args, definition))
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report_path


def _validate_longitudinal_padding(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Reject overlapping finite force-field boxes and warn below the safe baseline."""
    if args.shape not in {"slab", "fibril"} or args.chain_boundary != "finite":
        return
    padding = 0.0 if args.padding_longitudinal is None else args.padding_longitudinal
    if args.force_field != "none" and padding < _MINIMUM_FINITE_LONGITUDINAL_PADDING_ANGSTROM:
        parser.error(
            "finite force-field chains require at least 3 angstrom longitudinal "
            "padding; use --padding-longitudinal 12 or greater"
        )
    if padding < _RECOMMENDED_FINITE_LONGITUDINAL_PADDING_ANGSTROM:
        qualifier = "coordinate-only " if args.force_field == "none" else ""
        warnings.warn(
            f"{qualifier}finite chains have only {padding:g} angstrom longitudinal "
            "padding; use at least 12 angstrom before periodic simulation so chain "
            "ends do not interact with their own images",
            UserWarning,
            stacklevel=1,
        )


def _validate_written_periodic_topology(
    mapped: GlycamMappedSystem,
    molecule_topology_path: Path,
    system_topology_path: Path,
    parser: argparse.ArgumentParser,
) -> dict[str, float | int]:
    """Validate the bonds actually emitted in a GROMACS molecule topology."""
    try:
        return validate_periodic_gromacs_topology_bonds(
            mapped, molecule_topology_path, system_topology_path
        )
    except ValueError as error:
        parser.error(str(error))


def _write_openmm_output(  # noqa: PLR0913
    args: argparse.Namespace,
    mapped: GlycamMappedSystem,
    restraints: ChainRestraints | None,
    *,
    gromacs_topology: Path,
    gromacs_coordinates: Path,
    parser: argparse.ArgumentParser,
) -> tuple[OpenMMSystemFiles, dict[str, object]]:
    """Serialize and validate the OpenMM system for a force-field build."""
    try:
        return write_openmm_system(
            mapped,
            gromacs_topology,
            gromacs_coordinates,
            args.output,
            periodic_chains=args.chain_boundary == "periodic",
            dispersion_correction=dispersion_correction(args.force_field, args.shape),
            restraints=(
                None
                if restraints is None
                else heavy_atom_restraints(
                    mapped,
                    restraints.chain_ids,
                    restraints.force_constants,
                    atom_names=restraints.atom_names,
                    polymer=args.polymer,
                    naming="charmm" if args.force_field == "charmm36" else "glycam",
                )
            ),
            python_executable=args.openmm_python,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.error(str(error))


def _write_lammps_output(  # noqa: PLR0913
    args: argparse.Namespace,
    mapped: GlycamMappedSystem,
    restraints: ChainRestraints | None,
    *,
    gromacs_topology: Path,
    gromacs_coordinates: Path,
    parser: argparse.ArgumentParser,
) -> tuple[LammpsSystemFiles, dict[str, object]]:
    """Write an exact LAMMPS system through the validated force graph."""
    try:
        selected = (
            None
            if restraints is None
            else heavy_atom_restraints(
                mapped,
                restraints.chain_ids,
                restraints.force_constants,
                atom_names=restraints.atom_names,
                polymer=args.polymer,
                naming="charmm" if args.force_field == "charmm36" else "glycam",
            )
        )
        return write_lammps_system(
            mapped,
            gromacs_topology,
            gromacs_coordinates,
            args.output,
            force_field=args.force_field,
            dispersion_correction=dispersion_correction(args.force_field, args.shape),
            python_executable=args.openmm_python,
            polymer=args.polymer,
            restraint_atom_indices=(() if selected is None else selected.atom_indices),
            restraint_force=(None if selected is None else selected.force_constants_kj_mol_nm2),
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.error(str(error))


def _engine_outputs(
    coordinate_path: Path,
    engine_files: dict[str, str],
    openmm_files: OpenMMSystemFiles | None,
    lammps_files: LammpsSystemFiles | None = None,
) -> dict[str, str]:
    """Collect the written file names for the build report."""
    outputs = {"coordinates": coordinate_path.name, **engine_files}
    if openmm_files is not None:
        outputs.update(
            {
                "openmm_system": openmm_files.system.name,
                "openmm_validation_system": openmm_files.validation_system.name,
                "openmm_state": openmm_files.state.name,
                "openmm_topology": openmm_files.topology.name,
                "openmm_runner": openmm_files.runner.name,
            }
        )
    if lammps_files is not None:
        outputs.update(
            {
                "lammps_data": lammps_files.data.name,
                "lammps_input": lammps_files.input.name,
            }
        )
        if lammps_files.pair_table is not None:
            outputs["lammps_explicit_pair_table"] = lammps_files.pair_table.name
    return outputs


def _check_force_field_box(
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
) -> None:
    """Apply the same box and vacuum rules to every force-field build.

    The box rule uses the GROMACS/OpenMM real-space cutoff because both apply
    the minimum-image convention, plus CelluloseForge's conservative 0.5 A
    margin on each side (see ``PAIRLIST_BUFFER_ANGSTROM``).  LAMMPS itself
    replicates ghost atoms for every image, so its longer CHARMM36
    force-switch range needs no larger box; one rule applies to every build.
    """
    cutoff = GROMACS_CUTOFF_ANGSTROM[args.force_field]
    required = 2.0 * (cutoff + PAIRLIST_BUFFER_ANGSTROM)
    namd_requested = "namd" in args.md_engines
    if namd_requested:
        cutoff = 14.0
        required = 2.0 * cutoff
    box_heights = periodic_box_heights(crystal.basis_vectors)
    narrow_axis = min(range(len(box_heights)), key=box_heights.__getitem__)
    narrow_width = box_heights[narrow_axis]
    if narrow_width <= required:
        remedy = (
            "increase --cells"
            if args.shape in {"bulk", "unit-cell"}
            else (
                "increase --chains-per-layer, --layers, --degree-polymerization, "
                "the padding, or the vacuum as appropriate for the narrow direction"
            )
        )
        reason = (
            f"twice NAMD's {cutoff:g} angstrom pair-list distance"
            if namd_requested
            else (
                f"twice the {cutoff:g} angstrom nonbonded cutoff plus a "
                f"{PAIRLIST_BUFFER_ANGSTROM:g} angstrom pair-list buffer on each side"
            )
        )
        parser.error(
            f"the periodic box must exceed {required:g} angstrom ({reason}) "
            f"in every direction; direction {narrow_axis + 1} is {narrow_width:.3f} angstrom; "
            f"{remedy}"
        )
    if not is_vacuum_shape(args.shape):
        return
    # Slabs and fibrils are run without dispersion correction on the premise of
    # transverse vacuum.  The vacuum is the user's choice; warn only when
    # periodic images come within the longest generated interaction range.
    gaps = (
        [args.vacuum]
        if args.shape == "slab"
        else [
            args.vacuum if args.padding_x is None else args.padding_x,
            args.vacuum if args.padding_y is None else args.padding_y,
        ]
    )
    interaction_range = INTERACTION_RANGE_ANGSTROM[args.force_field]
    if min(gaps) < interaction_range:
        warnings.warn(
            f"the {args.shape} has less than {interaction_range:g} angstrom of transverse "
            "vacuum, so periodic images interact; dispersion correction is still "
            "disabled for this vacuum geometry (use --vacuum 20 or greater)",
            UserWarning,
            stacklevel=1,
        )


def _write_opls_engines(
    args: argparse.Namespace,
    build: OplsBuild,
    dispersion: bool,
    parser: argparse.ArgumentParser,
) -> tuple[dict[str, str], dict[str, object]]:
    """Write the requested GROMACS, OpenMM and LAMMPS files for an OPLS build."""
    outputs: dict[str, str] = {}
    engine_metadata: dict[str, object] = {}
    if "gromacs" in args.md_engines:
        outputs.update(write_opls_system(build, args.output))
        outputs.update(
            write_gromacs_run_inputs(
                args.output,
                force_field=args.force_field,
                periodic_chains=args.chain_boundary == "periodic",
                dispersion=dispersion,
            )
        )
    if "openmm" in args.md_engines:
        try:
            openmm_files, engine_metadata["openmm"] = write_opls_openmm(
                build,
                args.output,
                dispersion_correction=dispersion,
                python_executable=args.openmm_python,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        outputs.update(
            {
                "openmm_system": openmm_files.system.name,
                "openmm_state": openmm_files.state.name,
                "openmm_topology": openmm_files.topology.name,
                "openmm_runner": openmm_files.runner.name,
            }
        )
    if "lammps" in args.md_engines:
        try:
            lammps_files, engine_metadata["lammps"] = write_opls_lammps(
                build, args.output, dispersion_correction=dispersion
            )
        except ValueError as error:
            parser.error(str(error))
        outputs.update(
            {"lammps_data": lammps_files.data.name, "lammps_input": lammps_files.input.name}
        )
        if lammps_files.table is not None:
            outputs["lammps_sei_table"] = lammps_files.table.name
    return outputs, engine_metadata


def _write_opls_build(
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
    definition: AllomorphDefinition,
) -> None:
    """Write the experimental OPLS-AA or OPLS-AA-SEI GROMACS/OpenMM/LAMMPS workflow."""
    name = "OPLS-AA-SEI" if args.force_field == "opls-aa-sei" else "OPLS-AA"
    if args.polymer != "cellulose":
        if args.polymer == "chitin":
            parser.error(
                f"experimental {name} chitin output is unavailable because no "
                "published OPLS GlcNAc parameters have been adopted"
            )
        parser.error(f"experimental {name} support is limited to cellulose")
    if args.shape == "unit-cell":
        parser.error(f"experimental {name} supports slabs, fibrils, and periodic bulk crystals")
    if args.shape == "bulk" and args.chain_boundary != "periodic":
        parser.error(f"experimental {name} bulk crystals require periodic chains")
    if args.shape in {"slab", "fibril"} and args.chain_boundary not in {"finite", "periodic"}:
        parser.error(f"{name} {args.shape}s require --chain-boundary finite or periodic")
    if any(
        value is not None
        for value in (
            args.restrain_chains,
            args.restrain_layers,
            args.restraint_force,
            args.restrain_atom_names,
        )
    ):
        parser.error(f"{name} position restraints are not implemented")
    if args.output.suffix:
        parser.error(f"--output must be a directory for --force-field {args.force_field}")
    warnings.warn(
        f"{name} support is experimental: the topology is validated against the "
        "published parameters, but force-field accuracy for cellulose has not been assessed",
        UserWarning,
        stacklevel=1,
    )
    try:
        build = build_opls_system(crystal, args.force_field, args.chain_boundary)
    except ValueError as error:
        parser.error(str(error))
    dispersion = dispersion_correction(args.force_field, args.shape)
    outputs, engine_metadata = _write_opls_engines(args, build, dispersion, parser)
    crystal_coordinate_path = write_coordinates(crystal, args.output / "crystal_structure.pdb")
    coordinate_path = write_mapped_coordinates(build.mapped, crystal, args.output / "structure.pdb")
    report: dict[str, object] = {
        "software": "CelluloseForge",
        "version": __version__,
        "experimental": True,
        "polymer": "cellulose",
        "allomorph": crystal.allomorph,
        "shape": args.shape,
        "force_field": name,
        "chain_boundary": args.chain_boundary,
        "degree_polymerization": build.topology.degree_polymerization,
        "chain_count": build.mapped.chain_count,
        "atom_count": build.mapped.atom_count,
        "crystallographic_atom_count": crystal.atom_count,
        "force_field_atom_count": build.mapped.atom_count,
        "dispersion_correction": dispersion,
        "md_engines": list(args.md_engines),
        "outputs": {
            "coordinates": coordinate_path.name,
            "crystallographic_coordinates": crystal_coordinate_path.name,
            **outputs,
        },
        "parameters": topology_report(build.topology),
        "engine_validation": engine_metadata,
        "chirality_validation": _validate_polymer_chirality(crystal, args.polymer),
        "crystallographic_source": {
            "definition": definition.name,
            "citation": definition.citation,
            "doi": definition.doi,
        },
    }
    if crystal.allomorph == "II":
        report["generated_force_field_coordinates"] = {
            "atoms": ["HO2", "HO3", "HO6"],
            "scope": "each anhydroglucose residue",
            "method": (
                "tetrahedral C-O-H placement, class by class (HO3, HO2, HO6); "
                "intrachain O3-H...O5 first, otherwise the clash-free torsion with "
                "the best geometric hydrogen bond, otherwise the aligned reference torsion"
            ),
            "geometry": "0.96 A O-H and 108.5 degree C-O-H",
            "reason": "hydroxyl-hydrogen coordinates are absent from the diffraction dataset",
            "requires_minimization_or_restrained_relaxation": True,
        }
    write_opls_report(args.output / "build_report.json", report)
    print(f"Experimental {name} files written to {args.output}")


def _write_openff_build(
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
    definition: AllomorphDefinition,
) -> None:
    """Write the deliberately bounded experimental OpenFF Sage workflow."""
    if args.polymer not in {"cellulose", "chitin"}:
        parser.error("experimental OpenFF Sage support is limited to cellulose and chitin")
    if args.shape == "unit-cell":
        parser.error(
            "experimental OpenFF Sage supports finite and periodic slabs and "
            "fibrils, and periodic bulk crystals"
        )
    if args.polymer == "chitin" and args.shape == "fibril":
        parser.error("experimental OpenFF Sage chitin fibrils are not implemented")
    if args.shape == "bulk" and args.chain_boundary != "periodic":
        parser.error("experimental OpenFF Sage bulk crystals require periodic chains")
    if args.shape in {"slab", "fibril"} and args.chain_boundary not in {"finite", "periodic"}:
        parser.error(f"OpenFF Sage {args.shape}s require --chain-boundary finite or periodic")
    if args.shape not in {"slab", "fibril", "bulk"}:
        parser.error("this geometry is outside the validated OpenFF Sage scope")
    if any(
        value is not None
        for value in (
            args.restrain_chains,
            args.restrain_layers,
            args.restraint_force,
            args.restrain_atom_names,
        )
    ):
        parser.error("OpenFF Sage position restraints are not implemented")
    if args.output.suffix:
        parser.error("--output must be a directory for --force-field openff")
    warnings.warn(
        "OpenFF Sage support is experimental: model construction is validated, "
        f"but force-field accuracy for {args.polymer} has not been assessed",
        UserWarning,
        stacklevel=1,
    )
    try:
        build = build_sage_system(crystal, args.chain_boundary, args.polymer)
        dispersion = dispersion_correction("openff", args.shape)
        outputs = write_sage_outputs(
            build,
            args.output,
            args.md_engines,
            dispersion_correction=dispersion,
        )
    except (ImportError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    report: dict[str, object] = {
        "software": "CelluloseForge",
        "version": __version__,
        "experimental": True,
        "polymer": args.polymer,
        "residue_name": definition.residue_name,
        "allomorph": crystal.allomorph,
        "shape": args.shape,
        "force_field": {"file": SAGE_FORCE_FIELD, "version": "2.3.0"},
        "charge_method": build.charge_provenance,
        "chain_boundary": args.chain_boundary,
        "degree_polymerization": build.degree_polymerization,
        "chain_count": build.mapped.chain_count,
        "atom_count": build.mapped.atom_count,
        "stereochemistry": build.stereochemistry,
        "dispersion_correction": dispersion,
        "engines": list(args.md_engines),
        "outputs": outputs,
        "crystallographic_source": {
            "definition": definition.name,
            "citation": definition.citation,
            "doi": definition.doi,
        },
        "validation_scope": VALIDATION_SCOPE,
    }
    if args.shape == "fibril":
        report["fibril"] = {
            "model": args.fibril_model or "custom",
            "row_profile": list(args.fibril_profile) if args.fibril_profile else None,
        }
    if crystal.allomorph == "II":
        report["generated_force_field_coordinates"] = {
            "atoms": ["HO2", "HO3", "HO6"],
            "scope": "each anhydroglucose residue",
            "method": (
                "tetrahedral C-O-H placement, class by class (HO3, HO2, HO6); "
                "intrachain O3-H...O5 first, otherwise the clash-free torsion with "
                "the best geometric hydrogen bond, otherwise the aligned reference torsion"
            ),
            "geometry": "0.96 A O-H and 108.5 degree C-O-H",
            "reason": "hydroxyl-hydrogen coordinates are absent from the diffraction dataset",
            "requires_minimization_or_restrained_relaxation": True,
        }
    write_sage_report(args.output / "build_report.json", report)
    print(
        "Experimental OpenFF Sage files written; model construction validated, "
        f"force-field accuracy for {args.polymer} not assessed."
    )


def _write_charmm36_build(  # noqa: PLR0912, PLR0915
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
    definition: AllomorphDefinition,
) -> None:
    """Map cellulose or chitin to a native CHARMM36 topology."""
    residue = "BGLCNA" if args.polymer == "chitin" else "BGLC"
    if args.output.suffix:
        parser.error("--output must be a directory when --force-field charmm36 is selected")
    degree_polymerization = _crystal_degree_polymerization(crystal)
    force_field_directory = (
        args.charmm_force_field_directory
        if args.charmm_force_field_directory is not None
        else discover_charmm36_directory()
    )
    topology: PeriodicCharmm36Topology | FiniteCharmm36Topology
    periodic_bond_validation = None
    written_periodic_bond_validation = None
    if args.chain_boundary == "periodic":
        topology = (
            derive_periodic_charmm36_topology(
                args.charmm_template,
                degree_polymerization=degree_polymerization,
            )
            if args.charmm_template is not None
            else native_periodic_charmm36_topology(
                force_field_directory,
                degree_polymerization=degree_polymerization,
                residue=residue,
            )
        )
        mapped = map_periodic_charmm36(crystal, topology)
        try:
            periodic_bond_validation = validate_periodic_glycosidic_bonds(mapped)
        except ValueError as error:
            parser.error(str(error))
        interaction_counts = periodic_charmm36_interaction_counts(topology)
    else:
        if args.charmm_template is not None:
            parser.error("--charmm-template is only supported for periodic chains")
        topology = native_finite_charmm36_topology(
            force_field_directory,
            degree_polymerization=degree_polymerization,
            residue=residue,
        )
        mapped = map_finite_charmm36(crystal, topology)
        interaction_counts = finite_charmm36_interaction_counts(topology)
    periodic_image_contact = None
    if args.chain_boundary == "finite":
        try:
            periodic_image_contact = validate_finite_periodic_image_contact(mapped)
        except ValueError as error:
            parser.error(str(error))
    restraints = _resolve_restraints(args, crystal, parser)
    chain_mapping = None
    resolved_restraint_atoms = None
    if restraints is not None:
        try:
            resolved_restraint_atoms = resolve_mapped_restraint_atoms(
                mapped,
                restraints.chain_ids,
                requested_atom_names=restraints.atom_names,
                polymer=args.polymer,
                naming="charmm",
            )
        except ValueError as error:
            parser.error(str(error))
        mapped, chain_mapping = group_mapped_chains(
            mapped,
            restraints.chain_ids,
            free_molecule_type=topology.molecule_name,
            restrained_molecule_type=f"{topology.molecule_name}_RESTRAINED",
        )
    args.output.mkdir(parents=True, exist_ok=True)
    crystal_coordinate_path = write_coordinates(crystal, args.output / "crystal_structure.pdb")
    coordinate_path = write_mapped_coordinates(mapped, crystal, args.output / "structure.pdb")
    write_gromacs = "gromacs" in args.md_engines
    openmm_files: OpenMMSystemFiles | None = None
    openmm_metadata: dict[str, object] | None = None
    lammps_files: LammpsSystemFiles | None = None
    lammps_metadata: dict[str, object] | None = None
    namd_files: NamdSystemFiles | None = None
    namd_metadata: dict[str, object] | None = None
    with tempfile.TemporaryDirectory(prefix="cellulose_forge_charmm36_") as temporary:
        gromacs_directory = args.output if write_gromacs else Path(temporary)
        gro_path, itp_path, topology_path, force_field_path = write_charmm36_system(
            mapped,
            topology,
            force_field_directory,
            gromacs_directory,
            restrained_chain_count=len(restraints.chain_ids) if restraints else 0,
            restraint_force=restraints.force_constants if restraints else None,
            restraint_canonical_atom_names=restraints.atom_names if restraints else (),
            polymer=args.polymer,
        )
        gromacs_run_inputs = (
            write_gromacs_run_inputs(
                args.output,
                force_field="charmm36",
                periodic_chains=args.chain_boundary == "periodic",
                dispersion=dispersion_correction("charmm36", args.shape),
                restraint_define=f"POSRES_{args.polymer.upper()}" if restraints else None,
            )
            if write_gromacs
            else {}
        )
        if args.chain_boundary == "periodic":
            written_periodic_bond_validation = _validate_written_periodic_topology(
                mapped, itp_path, topology_path, parser
            )
        if "openmm" in args.md_engines:
            openmm_files, openmm_metadata = _write_openmm_output(
                args,
                mapped,
                restraints,
                gromacs_topology=topology_path,
                gromacs_coordinates=gro_path,
                parser=parser,
            )
        if "lammps" in args.md_engines:
            lammps_files, lammps_metadata = _write_lammps_output(
                args,
                mapped,
                restraints,
                gromacs_topology=topology_path,
                gromacs_coordinates=gro_path,
                parser=parser,
            )
        if "namd" in args.md_engines:
            assert args.charmm_parameter_file is not None
            _parameter_path, parameter_checksum = validate_charmm_parameter_file(
                args.charmm_parameter_file
            )
            try:
                namd_restraints = (
                    None
                    if restraints is None
                    else heavy_atom_restraints(
                        mapped,
                        restraints.chain_ids,
                        restraints.force_constants,
                        atom_names=restraints.atom_names,
                        polymer=args.polymer,
                        naming="charmm",
                    )
                )
                namd_files = write_namd_system(
                    mapped,
                    topology,
                    args.charmm_parameter_file,
                    gro_path,
                    args.output,
                    periodic_chains=args.chain_boundary == "periodic",
                    restraint_atom_indices=(
                        () if namd_restraints is None else namd_restraints.atom_indices
                    ),
                    restraint_force=(None if restraints is None else restraints.force_constants),
                )
                namd_metadata = {
                    "status": "written; NAMD interoperability and short-dynamics smoke validated",
                    "explicit_one_four_pair_count_per_chain": validate_namd_one_four_pairs(
                        topology
                    ),
                    "force_switch_angstrom": [10.0, 12.0],
                    "pme": True,
                    "parameter_sha256": parameter_checksum,
                    "position_restraints": restraints is not None,
                }
            except ValueError as error:
                parser.error(str(error))
    report = {
        "cellulose_forge_version": __version__,
        "allomorph": crystal.allomorph,
        "shape": args.shape,
        "force_field": "CHARMM36",
        "md_engines": list(args.md_engines),
        "status": "supported",
        "chain_boundary": args.chain_boundary,
        "degree_polymerization": topology.degree_polymerization,
        "chain_count": mapped.chain_count,
        "crystallographic_atom_count": crystal.atom_count,
        "force_field_atom_count": mapped.atom_count,
        "generated_chain_charge": topology.total_charge,
        "interaction_counts_per_chain": interaction_counts,
        "topology_source": (
            str(args.charmm_template)
            if args.charmm_template is not None
            else f"native {residue} residue with {args.chain_boundary} 14bb linkage"
        ),
        "reference_force_field": str(force_field_directory),
        "charmm36_release": CHARMM36_RELEASE,
        "outputs": _engine_outputs(
            coordinate_path,
            (
                {
                    "gromacs_coordinates": gro_path.name,
                    "gromacs_molecule_topology": itp_path.name,
                    "gromacs_topology": topology_path.name,
                    "gromacs_force_field": force_field_path.name,
                    **gromacs_run_inputs,
                }
                if write_gromacs
                else {}
            )
            | (
                {
                    "namd_psf": namd_files.psf.name,
                    "namd_coordinates": namd_files.pdb.name,
                    "namd_configuration": namd_files.configuration.name,
                    "namd_single_point_configuration": namd_files.single_point_configuration.name,
                    "namd_single_point_coordinates": namd_files.single_point_coordinates.name,
                    "single_point_shared_coordinates": namd_files.shared_coordinates.name,
                    "namd_parameters": namd_files.parameters.name,
                    "gromacs_single_point_mdp": namd_files.gromacs_single_point.name,
                    "single_point_runner": namd_files.single_point_runner.name,
                    "single_point_energy_adapter": namd_files.energy_adapter.name,
                    **(
                        {"namd_restraint_reference": namd_files.restraint_reference.name}
                        if namd_files.restraint_reference is not None
                        else {}
                    ),
                }
                if namd_files is not None
                else {}
            ),
            openmm_files,
            lammps_files,
        )
        | {"crystallographic_coordinates": crystal_coordinate_path.name},
        "geometry_annotations": list(crystal.annotations),
        "chirality_validation": _validate_polymer_chirality(crystal, args.polymer),
    }
    if args.polymer != "cellulose":
        report.update(_polymer_report_fields(args, definition))
        report["charmm36_residue"] = residue
        report["validation_scope"] = {
            "engines": ["gromacs", "openmm", "lammps"],
            "reference": "validation/chitin_charmm36_reference_dp6.json (psfgen, DP6)",
            "gromacs": "validation/chitin_charmm36_gromacs.json "
            "(alpha/beta bulk, periodic and finite (1 0 0) slabs)",
            "cross_engine": "validation/chitin_charmm36_engines.json "
            "(alpha/beta periodic and finite (1 0 0) slabs, term-by-term vs GROMACS)",
        }
    if openmm_metadata is not None:
        report["openmm_validation"] = openmm_metadata
    if lammps_metadata is not None:
        report["lammps_validation"] = lammps_metadata
    if namd_metadata is not None:
        report["namd_validation"] = namd_metadata
    if periodic_image_contact is not None:
        report["closest_longitudinal_periodic_image_contact"] = periodic_image_contact.as_dict()
    if periodic_bond_validation is not None:
        report["periodic_glycosidic_bond_validation"] = {
            "mapped_geometry": periodic_bond_validation,
            "written_topology": written_periodic_bond_validation,
        }
    if restraints is not None:
        assert resolved_restraint_atoms is not None
        report["position_restraints"] = {
            "define": f"POSRES_{args.polymer.upper()}",
            "selected_chain_ids": list(restraints.chain_ids),
            "selected_layer_ids": list(restraints.layer_ids),
            "layer_mapping": [
                {"layer_id": layer_id, "chain_ids": list(chain_ids)}
                for layer_id, chain_ids in restraints.layer_mapping
            ],
            "force_constants_kj_mol_nm2": list(restraints.force_constants),
            "selection_mode": restraints.selection_mode,
            "canonical_atom_names": list(restraints.atom_names),
            "resolved_atom_count": len(resolved_restraint_atoms.atom_indices),
            "atom_selection": (
                "all real heavy atoms in each selected chain"
                if not restraints.atom_names
                else "named real heavy atoms in each selected chain"
            ),
            "chain_mapping": chain_mapping,
        }
    if crystal.allomorph == "II":
        report["generated_force_field_coordinates"] = {
            "atoms": ["HO2", "HO3", "HO6"],
            "scope": "each anhydroglucose residue",
            "method": (
                "tetrahedral C-O-H placement, class by class (HO3, HO2, HO6); "
                "intrachain O3-H...O5 first, otherwise the clash-free torsion with "
                "the best geometric hydrogen bond, otherwise the aligned reference torsion"
            ),
            "geometry": "0.96 A O-H and 108.5 degree C-O-H",
            "reason": "hydroxyl-hydrogen coordinates are absent from the diffraction dataset",
            "requires_minimization_or_restrained_relaxation": True,
        }
    (args.output / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_drude_build(
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
    definition: AllomorphDefinition,
) -> None:
    """Write the experimental native CHARMM Drude NAMD/OpenMM bundle."""
    if args.output.suffix:
        parser.error("--output must be a directory for --force-field charmm-drude")
    if args.polymer != "cellulose":
        parser.error("experimental CHARMM Drude output currently supports cellulose only")
    restraints = _resolve_restraints(args, crystal, parser)
    if restraints is not None and args.drude_construction_only:
        parser.error("CHARMM Drude construction-only output cannot apply position restraints")
    requested_engines = tuple(args.md_engines)
    if restraints is not None:
        if not any(value > 0.0 for value in restraints.force_constants):
            parser.error("position restraints require at least one positive force constant")
        if "namd" in requested_engines:
            try:
                validate_namd_restraint_force(restraints.force_constants)
            except ValueError as error:
                parser.error(str(error))
    assert args.drude_toppar_directory is not None
    lj_correction = dispersion_correction("charmm-drude", args.shape)
    try:
        # Refuse a missing or unaudited stream directory before writing anything.
        validate_drude_toppar_directory(args.drude_toppar_directory)
    except ValueError as error:
        parser.error(str(error))
    write_runners = not args.drude_construction_only
    try:
        files = write_drude_namd_system(
            crystal,
            args.drude_toppar_directory,
            args.output,
            chain_boundary=args.chain_boundary,
            lj_correction=lj_correction,
            write_run_input=write_runners and "namd" in requested_engines,
            write_openmm_runner=write_runners and "openmm" in requested_engines,
            restraint_chain_ids=(() if restraints is None else restraints.chain_ids),
            restraint_atom_names=(() if restraints is None else restraints.atom_names),
            restraint_force=(None if restraints is None else restraints.force_constants),
        )
    except ValueError as error:
        parser.error(str(error))
    coordinate_path = write_coordinates(crystal, args.output / "structure.pdb")
    report = {
        "cellulose_forge_version": __version__,
        "allomorph": crystal.allomorph,
        "shape": args.shape,
        "force_field": "CHARMM Drude polarizable carbohydrate force field",
        "force_field_release": DRUDE_RELEASE,
        "status": (
            "experimental; native topology not yet compared with a CHARMM-generated "
            "reference; a finite I-beta slab passes short NAMD 3.0.3 and OpenMM 8.6.1 "
            "regressions, but production and independent energy validation remain pending"
        ),
        "md_engines": list(requested_engines),
        "chain_boundary": args.chain_boundary,
        "construction_only": args.drude_construction_only,
        "long_range_lj_correction": lj_correction,
        "long_range_lj_correction_note": (
            "project default (on for bulk crystals, off for slabs and fibrils); not yet "
            "checked against a CHARMM or NAMD reference"
        ),
        "topology_counts": files.counts,
        "known_limitations": _drude_limitations(args.chain_boundary),
        "degree_polymerization": _crystal_degree_polymerization(crystal),
        "chain_count": len(set(crystal.chain_numbers)),
        "crystallographic_atom_count": crystal.atom_count,
        "source_sha256": files.source_sha256,
        "topology_method": (
            "native CelluloseForge generator applying the official BGLC and 14bb "
            "definitions; no CHARMM, VMD or psfgen executable"
        ),
        "outputs": {
            "crystal_coordinates": coordinate_path.name,
            "namd_psf": files.psf.name,
            "namd_coordinates": files.pdb.name,
            "namd_binary_coordinates": files.binary_coordinates.name,
            "namd_configuration": (
                None if files.configuration is None else files.configuration.name
            ),
            "openmm_runner": (None if files.openmm_runner is None else files.openmm_runner.name),
            "namd_restraint_reference": (
                None if files.restraint_reference is None else files.restraint_reference.name
            ),
            "drude_main_stream": files.main_stream.name,
            "drude_carbohydrate_stream": files.carbohydrate_stream.name,
        },
        "geometry_annotations": list(crystal.annotations),
        "chirality_validation": _validate_polymer_chirality(crystal, args.polymer),
        "crystallographic_source": {
            "definition": f"{definition.polymer}/{definition.name}",
            "citation": definition.citation,
            "doi": definition.doi,
        },
    }
    if restraints is not None:
        report["position_restraints"] = {
            "selected_chain_ids": list(restraints.chain_ids),
            "selected_layer_ids": list(restraints.layer_ids),
            "layer_mapping": [
                {"layer_id": layer_id, "chain_ids": list(chain_ids)}
                for layer_id, chain_ids in restraints.layer_mapping
            ],
            "force_constants_kj_mol_nm2": list(restraints.force_constants),
            "selection_mode": restraints.selection_mode,
            "canonical_atom_names": list(restraints.atom_names),
            "resolved_atom_count": files.counts["position_restraint_atoms"],
            "atom_selection": (
                "all real heavy atoms in each selected chain"
                if not restraints.atom_names
                else "named real heavy atoms in each selected chain"
            ),
        }
    (args.output / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_amoeba_build(
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
    definition: AllomorphDefinition,
) -> None:
    """Write the experimental finite-cellulose AMOEBA/OpenMM bundle."""
    if args.output.suffix:
        parser.error("--output must be a directory for --force-field amoeba")
    restraints = _resolve_restraints(args, crystal, parser)
    if restraints is not None and not any(value > 0.0 for value in restraints.force_constants):
        parser.error("position restraints require at least one positive force constant")
    assert args.amoeba_source_directory is not None
    assert args.degree_polymerization is not None
    try:
        files = write_amoeba_system(
            crystal,
            args.amoeba_source_directory,
            args.output,
            args.degree_polymerization,
            restraint_chain_ids=(() if restraints is None else restraints.chain_ids),
            restraint_atom_names=(() if restraints is None else restraints.atom_names),
            restraint_force=(None if restraints is None else restraints.force_constants),
        )
    except ValueError as error:
        parser.error(str(error))
    report = {
        "cellulose_forge_version": __version__,
        "polymer": "cellulose",
        "allomorph": crystal.allomorph,
        "shape": args.shape,
        "force_field": "AMOEBA beta-(1->4)-D-glucose",
        "status": (
            "experimental construction milestone; parameter transfer to crystalline "
            "cellulose and force-field accuracy have not been validated"
        ),
        "source_repository": AMOEBA_SOURCE_REPOSITORY,
        "source_commit": AMOEBA_SOURCE_COMMIT,
        "source_sha256": files.source_sha256,
        "md_engines": list(args.md_engines),
        "chain_boundary": args.chain_boundary,
        "degree_polymerization": args.degree_polymerization,
        "chain_count": len(set(crystal.chain_numbers)),
        "crystallographic_atom_count": crystal.atom_count,
        "topology_method": (
            "atom types and connectivity copied from the audited same-DP published "
            "Tinker oligomer; coordinates replaced by CelluloseForge crystal coordinates"
        ),
        "known_limitations": [
            "only finite cellulose slabs and supported crystallographic fibrils with even "
            "DP 2 through 10 are supported",
            "the public source repository has no explicit licence file, so parameters are "
            "never bundled with CelluloseForge",
            "the OpenMM interpretation has not yet been compared with a reference Tinker run",
            "the published beta-(1->4)-D-glucose parameters are transferred without "
            "refitting to each crystal allomorph",
            "water, periodic chains, a cellulose III-I fibril and production validation "
            "are not implemented",
        ],
        "outputs": {
            "amoeba_coordinates": files.xyz.name,
            "amoeba_parameters": files.parameter.name,
            "openmm_runner": files.openmm_runner.name,
        },
        "geometry_annotations": list(crystal.annotations),
        "chirality_validation": _validate_polymer_chirality(crystal, args.polymer),
        "crystallographic_source": {
            "definition": f"{definition.polymer}/{definition.name}",
            "citation": definition.citation,
            "doi": definition.doi,
        },
    }
    if restraints is not None:
        report["position_restraints"] = {
            "selected_chain_ids": list(restraints.chain_ids),
            "selected_layer_ids": list(restraints.layer_ids),
            "layer_mapping": [
                {"layer_id": layer_id, "chain_ids": list(chain_ids)}
                for layer_id, chain_ids in restraints.layer_mapping
            ],
            "force_constants_kj_mol_nm2": list(restraints.force_constants),
            "selection_mode": restraints.selection_mode,
            "canonical_atom_names": list(restraints.atom_names),
            "resolved_atom_count": files.restraint_atom_count,
            "atom_selection": (
                "all real heavy atoms in each selected chain"
                if not restraints.atom_names
                else "named real heavy atoms in each selected chain"
            ),
        }
    (args.output / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _drude_limitations(chain_boundary: str) -> list[str]:
    """Return the unverified points recorded in every Drude build report."""
    limitations = [
        "the native topology has not been compared with a CHARMM-generated PSF",
        "a finite I-beta slab passes a short NAMD 3.0.3 minimization-and-dynamics "
        "regression and a 1 ps OpenMM 8.6.1 regression, but no cross-engine energy "
        "comparison has been performed",
        "the force field has not been validated for crystalline cellulose",
    ]
    if chain_boundary == "periodic":
        limitations.append(
            "each chain has three lone pairs on the linkage oxygen that closes the chain "
            "across the periodic boundary; NAMD 3.0.3 does not image those hosts correctly "
            "and stops before energy evaluation, while OpenMM virtual sites also ignore "
            "the periodic image, so no run input is written"
        )
    return limitations


def _write_glycam_build(  # noqa: PLR0912, PLR0915
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
) -> None:
    """Generate a GLYCAM reference, map coordinates, and write GROMACS files."""
    if args.output.suffix:
        parser.error("--output must be a directory when --force-field glycam is selected")
    chain_boundary = args.chain_boundary
    if args.shape in {"bulk", "unit-cell"}:
        if chain_boundary is None:
            parser.error(
                "--chain-boundary periodic is required for GLYCAM bulk and unit-cell builds"
            )
        if chain_boundary != "periodic":
            parser.error("GLYCAM bulk and unit-cell builds require --chain-boundary periodic")
    elif chain_boundary is None:
        parser.error("--chain-boundary finite|periodic is required with --force-field glycam")
    assert chain_boundary is not None
    degree_polymerization = _crystal_degree_polymerization(crystal)
    output_directory = args.output
    write_gromacs = "gromacs" in args.md_engines
    write_amber = "amber" in args.md_engines
    write_openmm = "openmm" in args.md_engines
    write_lammps = "lammps" in args.md_engines
    if write_amber and chain_boundary == "periodic":
        parser.error(
            "native Amber output currently supports finite chains only; Amber does not "
            "minimum-image bonded terms across the periodic chain boundary. Use "
            "--chain-boundary finite with longitudinal padding, or use GROMACS or "
            "OpenMM output for covalently periodic chains"
        )
    gro_path: Path | None = None
    topology_path: Path | None = None
    amber_topology_path: Path | None = None
    amber_coordinate_path: Path | None = None
    amber_metadata: dict[str, object] | None = None
    openmm_files: OpenMMSystemFiles | None = None
    openmm_metadata: dict[str, object] | None = None
    lammps_files: LammpsSystemFiles | None = None
    lammps_metadata: dict[str, object] | None = None

    with tempfile.TemporaryDirectory(prefix="cellulose_forge_glycam_") as temporary:
        files, reference_metadata = generate_glycam_gromacs_reference(
            degree_polymerization=degree_polymerization,
            chain_boundary=chain_boundary,
            directory=temporary,
            tleap_executable=args.tleap_executable,
            parmed_python=args.parmed_python,
            polymer=args.polymer,
        )
        if chain_boundary == "periodic":
            mapped = map_crystal_to_periodic_glycam(crystal, files.pdb)
        else:
            mapped = map_crystal_to_finite_glycam(crystal, files.pdb)
        periodic_image_contact = None
        periodic_bond_validation = None
        written_periodic_bond_validation = None
        if chain_boundary == "periodic":
            try:
                periodic_bond_validation = validate_periodic_glycosidic_bonds(mapped)
            except ValueError as error:
                parser.error(str(error))
        if chain_boundary == "finite":
            try:
                periodic_image_contact = validate_finite_periodic_image_contact(mapped)
            except ValueError as error:
                parser.error(str(error))
        restraints = _resolve_restraints(args, crystal, parser)
        chain_mapping = None
        resolved_restraint_atoms = None
        if restraints is not None:
            try:
                resolved_restraint_atoms = resolve_mapped_restraint_atoms(
                    mapped,
                    restraints.chain_ids,
                    requested_atom_names=restraints.atom_names,
                    polymer=args.polymer,
                    naming="glycam",
                )
            except ValueError as error:
                parser.error(str(error))
            molecule_name = f"{args.polymer.upper()}_CHAIN"
            mapped, chain_mapping = group_mapped_chains(
                mapped,
                restraints.chain_ids,
                free_molecule_type=molecule_name,
                restrained_molecule_type=f"{molecule_name}_RESTRAINED",
            )
        output_directory.mkdir(parents=True, exist_ok=True)
        crystal_coordinate_path = write_coordinates(
            crystal, output_directory / "crystal_structure.pdb"
        )
        coordinate_path = write_mapped_coordinates(
            mapped, crystal, output_directory / "structure.pdb"
        )
        if write_gromacs or write_openmm or write_lammps:
            gromacs_directory = output_directory if write_gromacs else Path(temporary) / "gromacs"
            written_gro, written_topology = write_glycam_gromacs_system(
                mapped,
                files.gromacs_topology,
                gromacs_directory,
                restrained_chain_count=len(restraints.chain_ids) if restraints else 0,
                restraint_force=restraints.force_constants if restraints else None,
                restraint_define=f"POSRES_{args.polymer.upper()}",
                restraint_atom_names=restraints.atom_names if restraints else (),
                polymer=args.polymer,
            )
            if write_gromacs:
                gro_path, topology_path = written_gro, written_topology
            if write_openmm:
                openmm_files, openmm_metadata = _write_openmm_output(
                    args,
                    mapped,
                    restraints,
                    gromacs_topology=written_topology,
                    gromacs_coordinates=written_gro,
                    parser=parser,
                )
            if write_lammps:
                lammps_files, lammps_metadata = _write_lammps_output(
                    args,
                    mapped,
                    restraints,
                    gromacs_topology=written_topology,
                    gromacs_coordinates=written_gro,
                    parser=parser,
                )
        if write_amber:
            amber_topology_path, amber_coordinate_path, amber_metadata = write_glycam_amber_system(
                mapped,
                files.prmtop,
                files.inpcrd,
                output_directory,
                python_executable=args.parmed_python,
            )
        if chain_boundary == "periodic" and topology_path is not None:
            written_periodic_bond_validation = _validate_written_periodic_topology(
                mapped, topology_path, topology_path, parser
            )

    engine_files: dict[str, str] = {}
    dispersion = dispersion_correction("glycam", args.shape)
    if gro_path is not None and topology_path is not None:
        engine_files.update(
            {
                "gromacs_coordinates": gro_path.name,
                "gromacs_topology": topology_path.name,
                **write_gromacs_run_inputs(
                    output_directory,
                    force_field="glycam",
                    periodic_chains=chain_boundary == "periodic",
                    dispersion=dispersion,
                    restraint_define=(f"POSRES_{args.polymer.upper()}" if restraints else None),
                ),
            }
        )
    if amber_topology_path is not None and amber_coordinate_path is not None:
        engine_files.update(
            {
                "amber_topology": amber_topology_path.name,
                "amber_coordinates": amber_coordinate_path.name,
                **write_amber_run_inputs(output_directory, dispersion=dispersion),
            }
        )
    outputs = _engine_outputs(coordinate_path, engine_files, openmm_files, lammps_files)
    outputs["crystallographic_coordinates"] = crystal_coordinate_path.name
    report = {
        "cellulose_forge_version": __version__,
        "polymer": args.polymer,
        "allomorph": crystal.allomorph,
        "shape": args.shape,
        "force_field": "GLYCAM",
        "force_field_release": GLYCAM_LEAPRC,
        "chain_boundary": chain_boundary,
        "degree_polymerization": degree_polymerization,
        "chain_count": mapped.chain_count,
        "crystallographic_atom_count": crystal.atom_count,
        "force_field_atom_count": mapped.atom_count,
        "md_engines": list(args.md_engines),
        "outputs": outputs,
        "geometry_annotations": list(crystal.annotations),
        "chirality_validation": _validate_polymer_chirality(crystal, args.polymer),
        "reference_generation": reference_metadata,
    }
    if amber_metadata is not None:
        report["amber_validation"] = amber_metadata
    if openmm_metadata is not None:
        report["openmm_validation"] = openmm_metadata
    if lammps_metadata is not None:
        report["lammps_validation"] = lammps_metadata
    if periodic_image_contact is not None:
        report["closest_longitudinal_periodic_image_contact"] = periodic_image_contact.as_dict()
    if periodic_bond_validation is not None:
        report["periodic_glycosidic_bond_validation"] = {
            "mapped_geometry": periodic_bond_validation,
            "written_topology": written_periodic_bond_validation,
        }
    if restraints is not None:
        assert resolved_restraint_atoms is not None
        report["position_restraints"] = {
            "define": f"POSRES_{args.polymer.upper()}",
            "selected_chain_ids": list(restraints.chain_ids),
            "selected_layer_ids": list(restraints.layer_ids),
            "layer_mapping": [
                {"layer_id": layer_id, "chain_ids": list(chain_ids)}
                for layer_id, chain_ids in restraints.layer_mapping
            ],
            "force_constants_kj_mol_nm2": list(restraints.force_constants),
            "selection_mode": restraints.selection_mode,
            "canonical_atom_names": list(restraints.atom_names),
            "resolved_atom_count": len(resolved_restraint_atoms.atom_indices),
            "atom_selection": (
                "all real heavy atoms in each selected chain"
                if not restraints.atom_names
                else "named real heavy atoms in each selected chain"
            ),
            "chain_mapping": chain_mapping,
        }
    if crystal.allomorph == "II":
        report["generated_force_field_coordinates"] = {
            "atoms": ["HO2", "HO3", "HO6"],
            "scope": "each anhydroglucose residue",
            "method": (
                "tetrahedral C-O-H placement, class by class (HO3, HO2, HO6); "
                "intrachain O3-H...O5 first, otherwise the clash-free torsion with "
                "the best geometric hydrogen bond, otherwise the C1/C3/C5-aligned "
                "GLYCAM reference torsion"
            ),
            "geometry": "0.96 A O-H and 108.5 degree C-O-H",
            "reason": "hydroxyl-hydrogen coordinates are absent from the diffraction dataset",
            "requires_minimization_or_restrained_relaxation": True,
        }
    (output_directory / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _crystal_degree_polymerization(crystal: BulkCrystal) -> int:
    """Return the common residue count for every generated cellulose chain."""
    degrees = {
        chain_number: len(
            {
                residue_number
                for atom_chain, residue_number in zip(
                    crystal.chain_numbers,
                    crystal.residue_numbers,
                    strict=True,
                )
                if atom_chain == chain_number
            }
        )
        for chain_number in dict.fromkeys(crystal.chain_numbers)
    }
    if not degrees or len(set(degrees.values())) != 1:
        msg = "output requires equal, nonempty cellulose chain lengths"
        raise ValueError(msg)
    return next(iter(degrees.values()))


def _resolve_restraints(
    args: argparse.Namespace,
    crystal: BulkCrystal,
    parser: argparse.ArgumentParser,
) -> ChainRestraints | None:
    """Resolve CLI restraint selectors, reporting validation as CLI errors."""
    try:
        return resolve_chain_restraints(
            crystal,
            chain_ids=args.restrain_chains,
            layer_ids=args.restrain_layers,
            force_constants=args.restraint_force,
            atom_names=args.restrain_atom_names,
            polymer=args.polymer,
        )
    except ValueError as error:
        parser.error(str(error))


def _build_fibril(
    args: argparse.Namespace,
    definition: AllomorphDefinition,
    parser: argparse.ArgumentParser,
) -> BulkCrystal:
    """Validate named-fibril options and build its crystallographic geometry."""
    if args.cells is not None or args.face is not None:
        parser.error("--cells and --face are not valid with --shape fibril")
    if any(
        value is not None
        for value in (
            args.layers,
            args.chains_per_layer,
            args.slab_width,
            args.slab_thickness,
            args.slab_length,
        )
    ):
        parser.error("slab sizing options are not valid with --shape fibril")
    if args.fibril_model is not None and args.fibril_profile is not None:
        parser.error("--fibril-model and --fibril-profile are mutually exclusive")
    if args.fibril_model is None and args.fibril_profile is None:
        parser.error("--fibril-model or --fibril-profile is required for fibrils")
    if args.degree_polymerization is None:
        parser.error("--degree-polymerization N is required for fibrils")
    if args.chain_boundary is None:
        parser.error("--chain-boundary finite|periodic is required for fibrils")
    if args.chain_boundary == "periodic" and args.padding_longitudinal not in {None, 0}:
        parser.error("--padding-longitudinal must be zero with --chain-boundary periodic")
    if args.fibril_model == "36-chain":
        try:
            return build_36_chain_fibril(
                definition,
                degree_polymerization=args.degree_polymerization,
                vacuum=args.vacuum,
                padding_x=args.padding_x,
                padding_y=args.padding_y,
                padding_z=args.padding_longitudinal,
                chain_boundary=args.chain_boundary,
            )
        except ValueError as error:
            parser.error(str(error))
    model_name = args.fibril_model or "custom"
    row_counts = (
        I_BETA_FIBRIL_PROFILES[model_name] if args.fibril_model is not None else args.fibril_profile
    )
    assert row_counts is not None
    try:
        return build_i_beta_profile_fibril(
            definition,
            row_counts=row_counts,
            model_name=model_name,
            degree_polymerization=args.degree_polymerization,
            vacuum=args.vacuum,
            padding_x=args.padding_x,
            padding_y=args.padding_y,
            padding_z=args.padding_longitudinal,
            chain_boundary=args.chain_boundary,
        )
    except ValueError as error:
        parser.error(str(error))


def _build_slab(
    args: argparse.Namespace,
    definition: AllomorphDefinition,
    parser: argparse.ArgumentParser,
) -> BulkCrystal:
    """Resolve independent discrete or physical sizing for each slab axis."""
    if args.cells is not None:
        parser.error("--cells is not valid with --shape slab")
    if args.face is None:
        parser.error("--face H K L is required for slabs")
    if args.chain_boundary is None:
        parser.error("--chain-boundary finite|periodic is required for slabs")
    if args.chain_boundary == "periodic" and args.padding_longitudinal not in {None, 0}:
        parser.error("--padding-longitudinal must be zero with --chain-boundary periodic")
    padding_z = 0.0 if args.padding_longitudinal is None else args.padding_longitudinal
    axis_options = (
        ("--chains-per-layer", args.chains_per_layer, "--slab-width", args.slab_width),
        ("--layers", args.layers, "--slab-thickness", args.slab_thickness),
        (
            "--degree-polymerization",
            args.degree_polymerization,
            "--slab-length",
            args.slab_length,
        ),
    )
    for count_name, count, size_name, size in axis_options:
        if count is not None and size is not None:
            parser.error(f"{count_name} and {size_name} are mutually exclusive")
        if count is None and size is None:
            parser.error(f"supply one of {count_name} or {size_name}")
    try:
        return build_slab_with_sizing(
            definition,
            MillerIndex(*args.face),
            layers=args.layers,
            chains_per_layer=args.chains_per_layer,
            degree_polymerization=args.degree_polymerization,
            width=args.slab_width,
            thickness=args.slab_thickness,
            length=args.slab_length,
            vacuum=args.vacuum,
            padding_z=padding_z,
            chain_boundary=args.chain_boundary,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
