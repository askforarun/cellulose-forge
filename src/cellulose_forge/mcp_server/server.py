"""MCP SDK glue and the ``cellulose-forge-mcp`` stdio entry point.

The MCP dependencies install with CelluloseForge. The server uses the SDK's
low-level ``Server`` with hand-written compact schemas so the tool list stays
small; all behaviour lives in :mod:`cellulose_forge.mcp_server.core`.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cellulose_forge import __version__
from cellulose_forge.limitations import agent_instructions
from cellulose_forge.mcp_server import schemas
from cellulose_forge.mcp_server.core import CelluloseForgeMCP, ServerConfig, ToolResponse

WORKSPACE_ENVIRONMENT_VARIABLE = "CELLULOSE_FORGE_MCP_WORKSPACE"
_INSTALL_HINT = "the MCP server dependencies are missing; reinstall cellulose-forge"


def _require_sdk() -> tuple[Any, Any, Any]:
    try:
        import anyio  # noqa: PLC0415
        import filelock  # noqa: F401, PLC0415 - workspace lock
        import mcp_types  # noqa: PLC0415
        from mcp.server.lowlevel import Server  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover - damaged or incomplete installation
        raise SystemExit(_INSTALL_HINT) from error
    return anyio, mcp_types, Server


def tool_definitions() -> list[dict[str, Any]]:
    """The exact name/description/inputSchema triples the server advertises."""
    return [
        {"name": name, "description": description, "inputSchema": schema}
        for name, description, schema in schemas.TOOLS
    ]


def _annotations(name: str) -> dict[str, bool]:
    read_only = name != "build"
    return {"readOnlyHint": read_only, "openWorldHint": False}


def _to_result(types: Any, response: ToolResponse) -> Any:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=response.text)],
        structured_content=response.structured,
        is_error=response.is_error,
    )


def create_server(core: CelluloseForgeMCP) -> Any:
    """Create the low-level MCP server bound to one configured core."""
    anyio, types, server_class = _require_sdk()
    tools = [
        types.Tool(
            name=definition["name"],
            description=definition["description"],
            input_schema=definition["inputSchema"],
            annotations=types.ToolAnnotations(**_annotations_snake(definition["name"])),
        )
        for definition in tool_definitions()
    ]

    async def list_tools(_context: Any, _params: Any) -> Any:
        return types.ListToolsResult(tools=tools)

    async def call_tool(_context: Any, params: Any) -> Any:
        response = await anyio.to_thread.run_sync(core.call, params.name, params.arguments)
        return _to_result(types, response)

    return server_class(
        "cellulose-forge",
        version=__version__,
        instructions=agent_instructions(),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def _annotations_snake(name: str) -> dict[str, bool]:
    hints = _annotations(name)
    return {"read_only_hint": hints["readOnlyHint"], "open_world_hint": hints["openWorldHint"]}


def build_parser() -> argparse.ArgumentParser:
    """Launch-time options; MCP clients cannot change any of them."""
    parser = argparse.ArgumentParser(
        prog="cellulose-forge-mcp",
        description="Token-efficient MCP server for the validated CelluloseForge builders.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=os.environ.get(WORKSPACE_ENVIRONMENT_VARIABLE),
        help=f"directory holding every build (or set {WORKSPACE_ENVIRONMENT_VARIABLE})",
    )
    parser.add_argument("--charmm-parameter-file", type=Path, help="par_all36_carb.prm for NAMD")
    parser.add_argument("--charmm-force-field-directory", type=Path)
    parser.add_argument("--drude-toppar-directory", type=Path)
    parser.add_argument("--amoeba-source-directory", type=Path)
    parser.add_argument("--tleap-executable", default="tleap")
    parser.add_argument("--parmed-python")
    parser.add_argument("--openmm-python")
    parser.add_argument("--lammps-executable", default="lmp")
    parser.add_argument("--namd-executable", default="namd3")
    parser.add_argument("--build-timeout", type=float, default=3600.0, help="seconds per build")
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=30.0,
        help="seconds to wait for the shared workspace lock before refusing (default 30)",
    )
    parser.add_argument(
        "--release-reservation",
        metavar="OUTPUT",
        help="recover one crashed build reservation, then exit (stop its original server first)",
    )
    return parser


def config_from_arguments(argv: Sequence[str] | None = None) -> ServerConfig:
    """Parse launch options; a workspace is mandatory."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workspace is None or not str(args.workspace):
        parser.error(f"--workspace or {WORKSPACE_ENVIRONMENT_VARIABLE} is required")
    return ServerConfig(
        workspace=Path(args.workspace),
        charmm_parameter_file=args.charmm_parameter_file,
        charmm_force_field_directory=args.charmm_force_field_directory,
        drude_toppar_directory=args.drude_toppar_directory,
        amoeba_source_directory=args.amoeba_source_directory,
        tleap_executable=args.tleap_executable,
        parmed_python=args.parmed_python,
        openmm_python=args.openmm_python,
        lammps_executable=args.lammps_executable,
        namd_executable=args.namd_executable,
        build_timeout_seconds=args.build_timeout,
        lock_timeout_seconds=args.lock_timeout,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the stdio MCP server."""
    arguments = list(argv) if argv is not None else sys.argv[1:]
    config = config_from_arguments(arguments)
    administrative = build_parser().parse_args(arguments)
    if administrative.release_reservation:
        CelluloseForgeMCP(config).release_reservation(administrative.release_reservation)
        print(f"released reservation for {administrative.release_reservation}")
        return 0
    anyio, _types, _server_class = _require_sdk()
    from mcp.server.stdio import stdio_server  # noqa: PLC0415

    server = create_server(CelluloseForgeMCP(config))

    async def serve() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(serve)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
