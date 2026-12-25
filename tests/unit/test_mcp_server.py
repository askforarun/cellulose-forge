"""Protocol-level tests for the standard CelluloseForge MCP server."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")

import anyio
from mcp import Client, StdioServerParameters

from cellulose_forge.mcp_server.core import CelluloseForgeMCP, ServerConfig
from cellulose_forge.mcp_server.server import create_server

TOOL_LIST_BUDGET = 1500


def _received_tokens(value: Any) -> int:
    return math.ceil(len(json.dumps(value, separators=(",", ":"))) / 4)


def _tool_list(tools: Any) -> list[dict[str, Any]]:
    return [tool.model_dump(by_alias=True, exclude_none=True) for tool in tools.tools]


def test_tool_list_as_received_by_a_client_is_within_budget(tmp_path: Path) -> None:
    server = create_server(CelluloseForgeMCP(ServerConfig(workspace=tmp_path)))

    async def scenario() -> list[dict[str, Any]]:
        async with Client(server) as client:
            return _tool_list(await client.list_tools())

    tools = anyio.run(scenario)

    assert [tool["name"] for tool in tools] == [
        "build",
        "list_capabilities",
        "check_build",
        "doctor",
        "explain_provenance",
    ]
    assert all("outputSchema" not in tool for tool in tools)
    assert tools[0]["annotations"] == {"readOnlyHint": False, "openWorldHint": False}
    assert all(tool["annotations"]["readOnlyHint"] for tool in tools[1:])
    assert _received_tokens(tools) <= TOOL_LIST_BUDGET


def test_calls_return_structured_content_and_one_text_line(tmp_path: Path) -> None:
    core = CelluloseForgeMCP(ServerConfig(workspace=tmp_path))
    server = create_server(core)

    async def scenario() -> list[Any]:
        async with Client(server) as client:
            return [
                await client.call_tool(
                    "build", {"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2]}
                ),
                await client.call_tool("build", {"allomorph": "I-beta", "shape": "slab"}),
                await client.call_tool("list_capabilities", {"polymer": "mannan"}),
                await client.call_tool("no_such_tool", {}),
            ]

    built, refused, capabilities, unknown = anyio.run(scenario)

    assert built.is_error is False
    assert built.structured_content["status"] == "ok"
    assert built.structured_content["atoms"] == 672
    assert len(built.content) == 1
    assert "\n" not in built.content[0].text
    assert refused.is_error is True
    assert refused.structured_content["status"] == "refused"
    assert "Traceback" not in refused.content[0].text
    assert capabilities.structured_content["rows"] == [
        {
            "polymer": "mannan",
            "force_field": "none",
            "shapes": ["unit-cell", "bulk", "crystal"],
            "engines": [],
        }
    ]
    assert unknown.is_error is True
    assert unknown.structured_content == {
        "status": "refused",
        "message": "unknown tool 'no_such_tool'",
    }


def test_protocol_preserves_all_stable_cli_refusal_codes(tmp_path: Path) -> None:
    config = ServerConfig(
        workspace=tmp_path,
        drude_toppar_directory=tmp_path / "drude",
        amoeba_source_directory=tmp_path / "amoeba",
    )
    server = create_server(CelluloseForgeMCP(config))

    async def scenario() -> list[Any]:
        async with Client(server) as client:
            return [
                await client.call_tool(
                    "build",
                    {
                        "polymer": "cellulose",
                        "allomorph": "I-beta",
                        "shape": "slab",
                        "chain_boundary": "periodic",
                        "force_field": "amoeba",
                        "engines": ["openmm"],
                    },
                ),
                await client.call_tool(
                    "build",
                    {
                        "polymer": "cellulose",
                        "allomorph": "I-beta",
                        "shape": "slab",
                        "chain_boundary": "finite",
                        "force_field": "charmm-drude",
                        "engines": ["gromacs"],
                    },
                ),
                await client.call_tool(
                    "build",
                    {
                        "polymer": "chitin",
                        "allomorph": "alpha",
                        "shape": "slab",
                        "chain_boundary": "finite",
                        "force_field": "amoeba",
                        "engines": ["openmm"],
                    },
                ),
            ]

    results = anyio.run(scenario)

    assert [result.structured_content["code"] for result in results] == [
        "CF_CHAIN_BOUNDARY_SCOPE",
        "CF_ENGINE_FORCE_FIELD_MISMATCH",
        "CF_POLARIZABLE_SCOPE",
    ]
    assert all(result.is_error for result in results)


def test_stdio_entry_point_serves_tools(tmp_path: Path) -> None:
    environment = {**os.environ, "CELLULOSE_FORGE_MCP_WORKSPACE": str(tmp_path)}
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "cellulose_forge.mcp_server.server"],
        env=environment,
    )

    async def scenario() -> tuple[list[str], Any]:
        async with Client(parameters) as client:
            tools = await client.list_tools()
            doctor = await client.call_tool("doctor", {"force_field": "none"})
            return [tool.name for tool in tools.tools], doctor

    names, doctor = anyio.run(scenario)

    assert names == ["build", "list_capabilities", "check_build", "doctor", "explain_provenance"]
    assert doctor.structured_content == {"status": "ok", "checked": 3}


def test_server_instructions_state_the_general_limitations(tmp_path: Path) -> None:
    server = create_server(CelluloseForgeMCP(ServerConfig(workspace=tmp_path)))

    async def scenario() -> Any:
        async with Client(server) as client:
            limits = await client.call_tool("list_capabilities", {"limits": True})
            return client.server_info, client.instructions, limits

    _info, instructions, limits = anyio.run(scenario)

    assert instructions is not None
    assert "does not currently add solvent" in instructions
    assert "limits=true" in instructions
    assert "tell the user which limits apply" in instructions
    assert _received_tokens(instructions) <= 300
    assert limits.is_error is False
    assert limits.structured_content["limits"][0]["code"] == "polymer_only"
