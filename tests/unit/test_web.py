from __future__ import annotations

import asyncio
import hashlib
import io
import socket
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from cellulose_forge import cli
from cellulose_forge.assistant import AssistantProposal
from cellulose_forge.jobs import BuildJobs
from cellulose_forge.limitations import LIMITATIONS, limitations_for
from cellulose_forge.mcp_server.core import ServerConfig, ToolError, capability_rows
from cellulose_forge.web.app import (
    CSRF_HEADER,
    HERO_IMAGE_ASSET,
    MAX_REQUEST_BODY_BYTES,
    WebSecurity,
    _declared_length_error,
    _read_json_object,
    _secure_equal,
    create_app,
    run_gui,
)

PORT = 8765
HOST = f"127.0.0.1:{PORT}"
ORIGIN = f"http://{HOST}"


def security() -> WebSecurity:
    return WebSecurity(
        port=PORT,
        bootstrap_token="bootstrap-secret",
        session_token="session-secret",
        csrf_token="csrf-secret",
        cookie_name="cf_gui_test_cookie",
    )


def test_server_config_anchors_a_relative_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    config = ServerConfig(workspace=Path("gui-builds"))

    assert config.workspace == tmp_path / "gui-builds"
    assert not config.workspace.exists()


def client(tmp_path: Path, session: WebSecurity | None = None) -> TestClient:
    configured = session or security()
    app = create_app(ServerConfig(workspace=tmp_path / "workspace"), port=PORT, security=configured)
    return TestClient(app, base_url=ORIGIN)


def bootstrap(web: TestClient) -> None:
    response = web.get(
        "/bootstrap?token=bootstrap-secret",
        headers={"Host": HOST, "Sec-Fetch-Site": "none"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/"
    assert "bootstrap-secret" not in response.text


def mutation_headers() -> dict[str, str]:
    return {
        "Host": HOST,
        "Sec-Fetch-Site": "same-origin",
        "Origin": ORIGIN,
        CSRF_HEADER: "csrf-secret",
        "Content-Type": "application/json",
    }


def proposal(request: dict[str, Any], questions: tuple[str, ...] = ()) -> Any:
    def respond(_prompt: str, **kwargs: Any) -> AssistantProposal:
        return AssistantProposal(request, (), questions, str(kwargs["model"]))

    return respond


def test_health_requires_exact_host_and_fetch_metadata(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        response = web.get("/api/v1/health", headers={"Host": HOST, "Sec-Fetch-Site": "none"})
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert "default-src 'self'" in response.headers["content-security-policy"]

        missing_fetch = web.get("/api/v1/health", headers={"Host": HOST})
        assert missing_fetch.status_code == 403

        wrong_port = web.get(
            "/api/v1/health",
            headers={"Host": "127.0.0.1:9000", "Sec-Fetch-Site": "none"},
        )
        assert wrong_port.status_code == 400

        rebinding = web.get(
            "/api/v1/health",
            headers={"Host": "attacker.example", "Sec-Fetch-Site": "none"},
        )
        assert rebinding.status_code == 400


def test_bootstrap_is_single_use_and_establishes_session(tmp_path: Path) -> None:  # noqa: PLR0915
    session = security()
    with client(tmp_path, session) as web:
        bootstrap(web)
        assert web.cookies.get(session.cookie_name) == session.session_token

        index = web.get("/", headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"})
        assert index.status_code == 200
        assert "Secure local session" in index.text
        assert "Skip to workspace" in index.text
        assert "Configure your crystal" in index.text
        assert "PLEASE CITE" in index.text
        assert "doi:10.26434/chemrxiv.15011884/v1" in index.text
        assert "doi:10.5281/zenodo.24011453" in index.text
        assert "checks the combination before generating files" in index.text
        assert "Describe the structure you want in plain language" in index.text
        assert "Guarded by CelluloseForge's schema" in index.text
        assert "Guarded by the installed core" not in index.text
        assert "Scientific builder" not in index.text
        assert "Local by design" not in index.text
        assert "Know before you build" not in index.text
        assert "Evidence and boundaries" not in index.text
        assert "Supported coordinate and force-field systems" not in index.text
        assert 'id="structure-viewer"' in index.text
        assert 'src="/static/vendor/ngl.js"' in index.text
        assert 'src="/static/assets/celluloseforge-force-fields-banner.png"' in index.text
        assert "CelluloseForge overview of crystal geometries" in index.text
        assert "Download PDB for PyMOL/VMD" in index.text
        assert "Position restraints (optional)" in index.text
        assert "For slabs and fibrils" in index.text
        assert "Bounded build log" not in index.text
        assert ">Build log<" in index.text
        assert 'id="assistant-form"' in index.text
        assert "It cannot start a build" in index.text
        assert 'id="build-form"' in index.text
        assert 'id="review-panel"' in index.text
        assert 'id="build-confirmation"' in index.text
        assert 'id="build-results"' in index.text
        assert 'id="download-job"' in index.text
        assert 'target="_blank"' in index.text
        assert "Check request" in index.text
        assert session.bootstrap_token not in index.text

        javascript = web.get(
            "/static/app.js", headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"}
        )
        assert javascript.status_code == 200
        assert "innerHTML" not in javascript.text
        assert "textContent" in javascript.text
        assert "reviewedRequest" in javascript.text
        assert "useWorker: false" in javascript.text
        assert "new NGL.Stage" in javascript.text
        assert "Unit cell (smallest crystal repeat)" in javascript.text
        assert "Bulk crystal (replicated periodic)" in javascript.text
        assert "Surface slab (exposed crystal face)" in javascript.text
        assert "shape !== 'crystal'" not in javascript.text

        stylesheet = web.get(
            "/static/app.css", headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"}
        )
        assert ".empty-preview[hidden] { display: none; }" in stylesheet.text
        assert "pointer-events: none" in stylesheet.text

        ngl = web.get(
            "/static/vendor/ngl.js",
            headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"},
        )
        assert ngl.status_code == 200
        assert ngl.headers["content-type"].startswith("text/javascript")
        assert hashlib.sha256(ngl.content).hexdigest() == (
            "899faaef030db03b9d57d9d70f049adde0e7eb4bac28881f7e28eb0127204511"
        )
        assert b"sourceMappingURL" not in ngl.content

        hero_image = web.get(
            "/static/assets/celluloseforge-force-fields-banner.png",
            headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"},
        )
        assert hero_image.status_code == 200
        assert hero_image.headers["content-type"].startswith("image/png")
        assert hero_image.content == HERO_IMAGE_ASSET.read_bytes()
        assert "'none', 'charmm36', 'glycam', 'openff', 'opls-aa', 'opls-aa-sei'" in javascript.text
        assert "setTimeout(refreshBuild, 750)" in javascript.text
        assert "setTimeout(refreshBuild, 2000)" in javascript.text
        assert "/api/v1/builds/${activeBuildId}/download" in javascript.text
        assert "/api/v1/builds/${buildId}/structure" in javascript.text
        assert "parsePDB" not in javascript.text
        assert "'/api/v1/assistant/turn'" in javascript.text
        assert "payload.status === 'proposal'" in javascript.text
        assert "cells: 'e.g. 2 2 2'" in javascript.text
        assert "face: 'e.g. 1 1 0'" in javascript.text
        assert "request-limitations" not in javascript.text
        assert "load('/api/v1/limitations'" not in javascript.text
        assert "empty = 'None'" in javascript.text
        assert "document.getElementById('build-form').reset()" in javascript.text

        reused = web.get(
            "/bootstrap?token=bootstrap-secret",
            headers={"Host": HOST, "Sec-Fetch-Site": "none"},
            follow_redirects=False,
        )
        assert reused.status_code == 410
        assert "already used" in reused.text


def test_ngl_asset_requires_the_launch_session(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        response = web.get(
            "/static/vendor/ngl.js",
            headers={"Host": HOST, "Sec-Fetch-Site": "none"},
        )

    assert response.status_code == 401


def test_hero_image_requires_the_launch_session(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        response = web.get(
            "/static/assets/celluloseforge-force-fields-banner.png",
            headers={"Host": HOST, "Sec-Fetch-Site": "none"},
        )

    assert response.status_code == 401


def test_capabilities_and_limits_come_from_core(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        unauthenticated = web.get(
            "/api/v1/capabilities",
            headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"},
        )
        assert unauthenticated.status_code == 401

        bootstrap(web)
        capabilities = web.get(
            "/api/v1/capabilities",
            headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"},
        )
        assert capabilities.status_code == 200
        assert capabilities.json()["status"] == "ok"
        assert capabilities.json()["form_model"]["version"] == 1
        assert capabilities.json()["request_schema"]["required"] == ["allomorph", "shape"]
        assert capabilities.json()["resource_limits"] == capabilities.json()["form_model"]["limits"]
        payload = capabilities.json()
        # Display names come from the core for every identifier the rows use.
        assert {row["force_field"] for row in payload["rows"]} <= set(
            payload["labels"]["force_fields"]
        )
        assert {engine for row in payload["rows"] for engine in row["engines"]} <= set(
            payload["labels"]["engines"]
        )
        assert payload["labels"]["force_fields"]["openff"] == "OpenFF Sage"

        limits = web.get(
            "/api/v1/limitations",
            headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"},
        )
        assert limits.status_code == 200
        assert limits.json()["status"] == "ok"
        codes = [item["code"] for item in limits.json()["limits"]]
        assert codes == [limit.code for limit in limitations_for(audience="web")]
        assert len(codes) == len(LIMITATIONS) - 1
        # The chat-only entry is not shown, and nothing addresses an AI agent.
        assert "assistant_explicit_approval" not in codes
        assert "agent" not in limits.text.lower()
        assert "tool argument" not in limits.text
        assert not (tmp_path / "workspace").exists()


def test_request_preflight_uses_shared_schema_requirements_and_limits(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        headers = {
            "Host": HOST,
            "Sec-Fetch-Site": "same-origin",
            "Origin": ORIGIN,
            CSRF_HEADER: "csrf-secret",
        }
        incomplete = web.post(
            "/api/v1/requests/validate",
            headers=headers,
            json={"allomorph": "I-beta", "shape": "slab", "face": [1, 1, 0]},
        )
        assert incomplete.status_code == 200
        assert incomplete.json()["status"] == "incomplete"
        assert "slab.width" in {item["key"] for item in incomplete.json()["requirements"]}

        refused = web.post(
            "/api/v1/requests/validate",
            headers=headers,
            json={"allomorph": "I-beta", "shape": "bulk", "cells": [1001, 1, 1]},
        )
        assert refused.status_code == 422
        assert refused.json()["code"] == "CF_REQUEST_LIMIT"

        server_owned = web.post(
            "/api/v1/requests/validate",
            headers=headers,
            json={"allomorph": "I-beta", "shape": "bulk", "output": "chosen-by-client"},
        )
        assert server_owned.status_code == 422
        assert "unknown argument" in server_owned.json()["message"]
        assert not (tmp_path / "workspace").exists()


@pytest.mark.parametrize(
    "request_payload",
    [
        {
            "polymer": "cellulose",
            "allomorph": "I-beta",
            "shape": "slab",
            "face": [1, 1, 0],
            "chains_per_layer": 4,
            "layers": 4,
            "degree_polymerization": 4,
            "chain_boundary": "finite",
            "vacuum": 30,
            "padding_longitudinal": 12,
            "force_field": "charmm36",
            "engines": ["gromacs"],
            "restrain_layers": [1, 2],
            "restrain_atom_names": ["C1", "C2", "C3", "C4", "C5", "O5"],
            "restraint_force": [1000.0, 1000.0, 1000.0],
        },
        {
            "polymer": "cellulose",
            "allomorph": "I-beta",
            "shape": "fibril",
            "fibril_model": "18-chain",
            "degree_polymerization": 4,
            "chain_boundary": "finite",
            "vacuum": 30,
            "padding_longitudinal": 12,
            "force_field": "charmm36",
            "engines": ["gromacs"],
            "restrain_chains": [1, 2],
            "restrain_atom_names": ["C1", "C2", "C3", "C4", "C5", "O5"],
            "restraint_force": [1000.0, 500.0, 0.0],
        },
    ],
)
def test_preflight_preserves_meaningful_slab_and_fibril_restraints(
    tmp_path: Path, request_payload: dict[str, Any]
) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate", headers=mutation_headers(), json=request_payload
        )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    for field in (
        "restrain_layers",
        "restrain_chains",
        "restrain_atom_names",
        "restraint_force",
    ):
        if field in request_payload:
            assert response.json()["request"][field] == request_payload[field]


def test_preflight_refuses_restraints_without_a_force_field(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            json={
                "polymer": "cellulose",
                "allomorph": "I-beta",
                "shape": "fibril",
                "fibril_model": "18-chain",
                "degree_polymerization": 4,
                "chain_boundary": "finite",
                "restrain_chains": [1, 2],
                "restraint_force": [1000.0, 1000.0, 1000.0],
            },
        )

    assert response.status_code == 200
    assert response.json()["status"] == "incomplete"
    assert "restraints.force_field" in {item["key"] for item in response.json()["requirements"]}


@pytest.mark.parametrize(
    ("request_payload", "code"),
    [
        (
            {
                "polymer": "mannan",
                "allomorph": "I",
                "shape": "bulk",
                "cells": [2, 2, 2],
                "force_field": "glycam",
                "chain_boundary": "periodic",
            },
            "CF_REQUEST_SCOPE",
        ),
        (
            {"polymer": "cellulose", "allomorph": "alpha", "shape": "unit-cell"},
            "CF_REQUEST_SCOPE",
        ),
        (
            {
                "allomorph": "I-beta",
                "shape": "bulk",
                "cells": [2, 2, 2],
                "chain_boundary": "finite",
            },
            "CF_CHAIN_BOUNDARY_SCOPE",
        ),
        (
            {
                "allomorph": "I-beta",
                "shape": "slab",
                "face": [1, 1, 0],
                "chains_per_layer": 2,
                "layers": 2,
                "degree_polymerization": 4,
                "chain_boundary": "periodic",
                "force_field": "charmm-drude",
                "engines": ["openmm"],
            },
            "CF_CHAIN_BOUNDARY_SCOPE",
        ),
        (
            {
                "allomorph": "I-beta",
                "shape": "bulk",
                "cells": [3, 3, 3],
                "chain_boundary": "periodic",
                "force_field": "glycam",
                "engines": ["namd"],
            },
            "CF_ENGINE_FORCE_FIELD_MISMATCH",
        ),
        (
            {
                "allomorph": "I-beta",
                "shape": "slab",
                "face": [1, 1, 0],
                "chains_per_layer": 2,
                "layers": 2,
                "degree_polymerization": 4,
                "chain_boundary": "finite",
                "cells": [2, 2, 2],
            },
            "CF_REQUEST_SCOPE",
        ),
    ],
)
def test_preflight_refuses_declared_builder_scope_errors(
    tmp_path: Path, request_payload: dict[str, Any], code: str
) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate", headers=mutation_headers(), json=request_payload
        )
        assert response.status_code == 422
        assert response.json()["code"] == code
        assert not (tmp_path / "workspace").exists()


def test_preflight_normalizes_defaults_and_caps_request_bodies(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        accepted = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            json={"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2]},
        )
        assert accepted.status_code == 200
        assert accepted.json()["request"]["polymer"] == "cellulose"
        assert accepted.json()["request"]["force_field"] == "none"
        assert accepted.json()["request"]["engines"] == []
        assert accepted.json()["cli"]["arguments"][:2] == ["cellulose-forge", "build"]
        assert accepted.json()["cli"]["display"]
        assert "<output-directory>" in accepted.json()["cli"]["display"]

        too_large = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            content=b'{"padding":"' + b"x" * (64 * 1024) + b'"}',
        )
        assert too_large.status_code == 413
        assert too_large.json()["code"] == "CF_REQUEST_LIMIT"


def test_body_reader_caps_streams_without_content_length() -> None:
    class HeaderlessRequest:
        async def stream(self) -> Any:
            yield b"{" + b"x" * MAX_REQUEST_BODY_BYTES

    with pytest.raises(ToolError) as stopped:
        asyncio.run(_read_json_object(HeaderlessRequest()))
    assert getattr(stopped.value, "code", None) == "CF_REQUEST_LIMIT"


@pytest.mark.parametrize(
    ("declared", "status"),
    [("-5", 400), ("abc", 400), ("1e3", 400), (str(64 * 1024 + 1), 413), ("9" * 5000, 413)],
)
def test_malformed_or_oversized_content_length_is_refused_before_reading(
    tmp_path: Path, declared: str, status: int
) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate",
            headers={**mutation_headers(), "Content-Length": declared},
            content=b"{}",
        )
        assert response.status_code == status
        assert response.json()["status"] == "refused"


def test_an_all_zero_content_length_never_needs_integer_conversion() -> None:
    assert _declared_length_error("0" * 10_000) is None


def test_build_reservation_is_offloaded_from_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def run_off_thread(function: Any, *arguments: Any) -> Any:
        calls.append(function.__name__)
        return function(*arguments)

    def create_build(_self: BuildJobs, request: dict[str, Any]) -> dict[str, Any]:
        return {"status": "ok", "build_id": "gui_" + "1" * 24, "request": request}

    monkeypatch.setattr("cellulose_forge.web.app.asyncio.to_thread", run_off_thread)
    monkeypatch.setattr(BuildJobs, "create_build", create_build)
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/builds",
            headers=mutation_headers(),
            json={"allomorph": "I-beta", "shape": "unit-cell"},
        )

    assert response.status_code == 200
    assert calls == ["create_build"]


def test_preflight_refuses_a_repeated_json_key(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            content=b'{"allomorph": "I-beta", "shape": "unit-cell", "allomorph": "II"}',
        )
        assert response.status_code == 422
        assert "more than once" in response.json()["message"]


def test_preflight_refuses_values_the_builder_would_silently_ignore(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            json={"allomorph": "I-beta", "shape": "bulk", "cells": [2, 2, 2], "vacuum": 10},
        )
        assert response.status_code == 422
        assert response.json()["code"] == "CF_REQUEST_SCOPE"
        assert "vacuum" in response.json()["message"]


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_preflight_refuses_non_finite_json_at_the_boundary(tmp_path: Path, literal: str) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            content=(f'{{"allomorph":"I-beta","shape":"bulk","cells":[2,2,2],"vacuum":{literal}}}'),
        )
        assert response.status_code == 422
        assert response.json()["code"] == "CF_REQUEST_LIMIT"


def test_preflight_treats_huge_json_integer_as_a_limit(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            content=(b'{"allomorph":"I-beta","shape":"bulk","cells":[' + b"9" * 5000 + b",2,2]}"),
        )
        assert response.status_code == 422
        assert response.json()["code"] == "CF_REQUEST_LIMIT"


@pytest.mark.parametrize(
    ("request_payload", "arguments"),
    [
        (
            {"polymer": "cellulose", "allomorph": "alpha", "shape": "unit-cell"},
            ["--polymer", "cellulose", "--allomorph", "alpha", "--shape", "unit-cell"],
        ),
        (
            {
                "allomorph": "I-beta",
                "shape": "bulk",
                "cells": [2, 2, 2],
                "chain_boundary": "finite",
            },
            [
                "--allomorph",
                "I-beta",
                "--shape",
                "bulk",
                "--cells",
                "2",
                "2",
                "2",
                "--chain-boundary",
                "finite",
            ],
        ),
        (
            {
                "allomorph": "I-beta",
                "shape": "bulk",
                "cells": [3, 3, 3],
                "chain_boundary": "periodic",
                "force_field": "glycam",
                "engines": ["namd"],
            },
            [
                "--allomorph",
                "I-beta",
                "--shape",
                "bulk",
                "--cells",
                "3",
                "3",
                "3",
                "--chain-boundary",
                "periodic",
                "--force-field",
                "glycam",
                "--md-engine",
                "namd",
            ],
        ),
    ],
)
def test_web_preflight_and_cli_refuse_the_same_representative_matrix(
    tmp_path: Path,
    request_payload: dict[str, Any],
    arguments: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["build", *arguments, "--output", str(tmp_path / "cli-output")])
    assert stopped.value.code == 2
    capsys.readouterr()

    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/requests/validate",
            headers=mutation_headers(),
            json=request_payload,
        )
        assert response.status_code == 422


def test_docs_are_disabled_and_non_ascii_secrets_refuse_cleanly(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        for path in ("/openapi.json", "/redoc"):
            response = web.get(path, headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"})
            assert response.status_code == 401
        assert not _secure_equal("é", "session-secret")


def test_cookie_from_another_instance_fails_on_get(tmp_path: Path) -> None:
    first = security()
    second = WebSecurity(
        port=PORT,
        bootstrap_token="other-bootstrap",
        session_token="other-session",
        csrf_token="other-csrf",
        cookie_name="cf_gui_other_cookie",
    )
    with client(tmp_path / "first", first) as first_client:
        bootstrap(first_client)
        old_cookie = first_client.cookies.get(first.cookie_name)
    with client(tmp_path / "second", second) as second_client:
        second_client.cookies.set(first.cookie_name, old_cookie)
        response = second_client.get(
            "/api/v1/capabilities",
            headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"},
        )
        assert response.status_code == 401


def test_mutations_require_exact_origin_csrf_and_json(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        base_headers = {"Host": HOST, "Sec-Fetch-Site": "same-origin"}

        missing_origin = web.post("/api/v1/builds", headers=base_headers, json={})
        assert missing_origin.status_code == 403
        assert "Origin" in missing_origin.text

        missing_csrf = web.post(
            "/api/v1/builds", headers={**base_headers, "Origin": ORIGIN}, json={}
        )
        assert missing_csrf.status_code == 403
        assert "CSRF" in missing_csrf.text

        wrong_type = web.post(
            "/api/v1/builds",
            headers={**base_headers, "Origin": ORIGIN, CSRF_HEADER: "csrf-secret"},
            content="not json",
        )
        assert wrong_type.status_code == 415

        # The build route exists; an empty request is refused by the shared
        # validator, not by a missing endpoint.
        empty_request = web.post(
            "/api/v1/builds",
            headers={**base_headers, "Origin": ORIGIN, CSRF_HEADER: "csrf-secret"},
            json={},
        )
        assert empty_request.status_code == 422
        assert "missing required argument" in empty_request.json()["message"]


def test_security_port_must_match_application(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="security port"):
        create_app(ServerConfig(workspace=tmp_path), port=PORT + 1, security=security())


@pytest.mark.parametrize("port", [0, 65536])
def test_invalid_port_is_refused(tmp_path: Path, port: int) -> None:
    with pytest.raises(ValueError, match="GUI port"):
        create_app(ServerConfig(workspace=tmp_path), port=port)


def test_gui_cli_passes_server_owned_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_gui(
        config: ServerConfig,
        *,
        port: int,
        open_browser: bool,
        assistant_model: str,
        ollama_url: str,
    ) -> int:
        captured.update(
            config=config,
            port=port,
            open_browser=open_browser,
            assistant_model=assistant_model,
            ollama_url=ollama_url,
        )
        return 0

    monkeypatch.setattr("cellulose_forge.web.run_gui", fake_run_gui)
    assert (
        cli.main(
            [
                "gui",
                "--workspace",
                str(tmp_path),
                "--port",
                "9123",
                "--no-open",
            ]
        )
        == 0
    )
    assert captured["config"].workspace == tmp_path
    assert captured["port"] == 9123
    assert captured["open_browser"] is False
    assert captured["assistant_model"] == "qwen3:8b"
    assert captured["ollama_url"] == "http://127.0.0.1:11434"


def test_gui_cli_explains_missing_optional_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cellulose_forge.web", None)
    with pytest.raises(SystemExit, match=r"cellulose-forge\[web\]"):
        cli.main(["gui", "--no-open"])


def test_gui_cli_refuses_zero_port_without_traceback() -> None:
    with pytest.raises(SystemExit, match="GUI port"):
        cli.main(["gui", "--port", "0", "--no-open"])


def test_gui_binds_before_announcing_or_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class OccupiedSocket:
        def bind(self, _address: object) -> None:
            raise OSError("address already in use")

        def close(self) -> None:
            return None

    opened: list[str] = []
    monkeypatch.setattr(socket, "socket", lambda *_args: OccupiedSocket())
    monkeypatch.setattr("webbrowser.open", opened.append)
    with pytest.raises(RuntimeError, match="cannot bind"):
        run_gui(ServerConfig(workspace=tmp_path), port=9123, open_browser=True)
    assert opened == []


def test_page_uses_core_display_names(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        script = web.get(
            "/static/app.js", headers={"Host": HOST, "Sec-Fetch-Site": "same-origin"}
        ).text

    # Display names are served by the core, not kept as a table in the page.
    assert "OpenFF Sage" not in script
    assert "CHARMM Drude" not in script
    assert "experimental" not in script.lower()
    # Shape and chain-boundary choices are intersections of the live
    # capability rows and shared form model, not the unrestricted schema enum.
    assert "row.polymer === polymer" in script
    assert "modelValues.filter((value) => rowValues.includes(value))" in script
    assert "renderShapeFields(); updateChainBoundaries();" in script


def test_capability_rows_need_no_workspace_or_server_object() -> None:
    rows = capability_rows({"all": True}).structured["rows"]

    assert rows


def build_client(tmp_path: Path, builder: Any = None) -> tuple[TestClient, BuildJobs]:
    """A bootstrapped client whose build endpoints share one job service."""
    workspace = tmp_path / "workspace"
    jobs = BuildJobs(ServerConfig(workspace=workspace), command=builder)
    app = create_app(ServerConfig(workspace=workspace), port=PORT, security=security(), jobs=jobs)
    return TestClient(app, base_url=ORIGIN), jobs


def read_headers() -> dict[str, str]:
    return {"Host": HOST, "Sec-Fetch-Site": "same-origin"}


def test_build_endpoints_create_inspect_and_download_one_build(tmp_path: Path) -> None:
    web, jobs = build_client(tmp_path)
    try:
        with web:
            bootstrap(web)
            created = web.post(
                "/api/v1/builds",
                headers=mutation_headers(),
                json={"allomorph": "I-beta", "shape": "unit-cell"},
            )
            assert created.status_code == 200
            build_id = created.json()["build_id"]
            assert created.json()["state"] in {"queued", "running"}
            assert jobs.wait_for_build(build_id, timeout=600)["state"] == "completed"

            status = web.get(f"/api/v1/builds/{build_id}", headers=read_headers())
            assert status.status_code == 200
            assert status.json()["state"] == "completed"
            assert status.json()["download_available"] is True
            assert str(tmp_path) not in status.text

            for route in ("log", "report", "manifest"):
                response = web.get(f"/api/v1/builds/{build_id}/{route}", headers=read_headers())
                assert response.status_code == 200, route
                assert str(tmp_path) not in response.text

            structure = web.get(f"/api/v1/builds/{build_id}/structure", headers=read_headers())
            assert structure.status_code == 200
            assert structure.headers["content-type"].startswith("chemical/x-pdb")
            assert "inline" in structure.headers["content-disposition"]
            assert b"HETATM" in structure.content or b"ATOM  " in structure.content

            download = web.get(f"/api/v1/builds/{build_id}/download", headers=read_headers())
            assert download.status_code == 200
            assert download.headers["content-type"] == "application/zip"
            assert "attachment" in download.headers["content-disposition"]
            assert build_id in download.headers["content-disposition"]
            assert zipfile.ZipFile(io.BytesIO(download.content)).namelist() == [
                "build_report.json",
                "manifest.json",
                "structure.pdb",
            ]

            deleted = web.delete(f"/api/v1/builds/{build_id}", headers=mutation_headers())
            assert deleted.status_code == 200
            assert deleted.json()["state"] == "deleted"
            assert web.get(f"/api/v1/builds/{build_id}", headers=read_headers()).status_code == 404
    finally:
        jobs.shutdown(wait=False)


def test_build_endpoints_return_stable_codes_without_local_detail(tmp_path: Path) -> None:
    web, jobs = build_client(tmp_path)
    try:
        with web:
            bootstrap(web)
            unknown = web.get("/api/v1/builds/gui_not_a_build", headers=read_headers())
            assert unknown.status_code == 404
            assert unknown.json()["code"] == "CF_GUI_UNKNOWN_BUILD"

            force_field = web.post(
                "/api/v1/builds",
                headers=mutation_headers(),
                json={
                    "allomorph": "I-beta",
                    "shape": "slab",
                    "face": [1, 1, 0],
                    "chains_per_layer": 4,
                    "layers": 2,
                    "degree_polymerization": 4,
                    "chain_boundary": "finite",
                    "padding_longitudinal": 12,
                    "force_field": "charmm-drude",
                    "engines": ["openmm"],
                },
            )
            assert force_field.status_code == 422
            assert force_field.json()["code"] == "CF_GUI_COORDINATE_ONLY"
            assert force_field.json()["fix"]

            # The body ceiling applies to approvals exactly as it does to the
            # request check, and is judged before any build is reserved.
            too_large = web.post(
                "/api/v1/builds",
                headers=mutation_headers(),
                content=b'{"padding":"' + b"x" * MAX_REQUEST_BODY_BYTES + b'"}',
            )
            assert too_large.status_code == 413
            assert too_large.json()["code"] == "CF_REQUEST_LIMIT"
            assert not (tmp_path / "workspace").exists()
    finally:
        jobs.shutdown(wait=False)


ASSISTANT_SLAB = {
    "polymer": "cellulose",
    "allomorph": "I-beta",
    "shape": "slab",
    "face": [1, 1, 0],
    "chains_per_layer": 4,
    "layers": 4,
    "degree_polymerization": 12,
    "chain_boundary": "finite",
    "padding_longitudinal": 12,
    "force_field": "none",
}


def test_assistant_proposal_populates_the_shared_review_without_building(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    app = create_app(
        ServerConfig(workspace=workspace),
        port=PORT,
        security=security(),
        assistant_proposer=proposal(ASSISTANT_SLAB),
    )
    with TestClient(app, base_url=ORIGIN) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/assistant/turn",
            headers=mutation_headers(),
            json={"message": "Build a finite cellulose I-beta 110 slab"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "proposal"
    assert payload["request"] == payload["review"]["request"]
    assert payload["review"]["status"] == "ok"
    assert payload["message"].endswith("Nothing has been built.")
    assert not workspace.exists()


def test_assistant_questions_preserve_state_without_contacting_the_builder(tmp_path: Path) -> None:
    partial = {"polymer": "cellulose", "shape": "slab"}
    app = create_app(
        ServerConfig(workspace=tmp_path / "workspace"),
        port=PORT,
        security=security(),
        assistant_proposer=proposal(partial, ("Which cellulose allomorph?",)),
    )
    with TestClient(app, base_url=ORIGIN) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/assistant/turn",
            headers=mutation_headers(),
            json={"message": "Build a cellulose slab"},
        )
        shown = web.post(
            "/api/v1/assistant/turn", headers=mutation_headers(), json={"message": "/show"}
        )

    assert response.json()["status"] == "questions"
    assert response.json()["questions"] == ["Which cellulose allomorph?"]
    assert shown.json()["request"]["shape"] == "slab"
    assert not (tmp_path / "workspace").exists()


def test_assistant_proposal_cannot_bypass_shared_scope_refusals(tmp_path: Path) -> None:
    invalid = {
        "polymer": "mannan",
        "allomorph": "I",
        "shape": "bulk",
        "cells": [2, 2, 2],
        "chain_boundary": "periodic",
        "force_field": "glycam",
        "engines": ["gromacs"],
    }
    app = create_app(
        ServerConfig(workspace=tmp_path / "workspace"),
        port=PORT,
        security=security(),
        assistant_proposer=proposal(invalid),
    )
    with TestClient(app, base_url=ORIGIN) as web:
        bootstrap(web)
        response = web.post(
            "/api/v1/assistant/turn",
            headers=mutation_headers(),
            json={"message": "Build it"},
        )
        shown = web.post(
            "/api/v1/assistant/turn", headers=mutation_headers(), json={"message": "/show"}
        )

    assert response.status_code == 422
    assert response.json()["status"] == "refused"
    assert shown.json()["request"] == {}
    assert not (tmp_path / "workspace").exists()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": 7},
        {"message": "hello", "output": "/tmp/escape"},
        {"message": "hello", "overwrite": True},
    ],
)
def test_assistant_endpoint_accepts_only_a_message(tmp_path: Path, body: dict[str, Any]) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        response = web.post("/api/v1/assistant/turn", headers=mutation_headers(), json=body)

    assert response.status_code == 422
    assert "only one string field" in response.json()["message"]


def test_cancelling_a_running_build_is_wired_and_deleting_it_is_refused(tmp_path: Path) -> None:
    waiting = "import sys, time\ntime.sleep(300)\n"
    builder = lambda _request, output: [sys.executable, "-c", waiting, str(output)]  # noqa: E731
    web, jobs = build_client(tmp_path, builder)
    try:
        with web:
            bootstrap(web)
            created = web.post(
                "/api/v1/builds",
                headers=mutation_headers(),
                json={"allomorph": "I-beta", "shape": "unit-cell"},
            )
            build_id = created.json()["build_id"]

            busy = web.delete(f"/api/v1/builds/{build_id}", headers=mutation_headers())
            assert busy.status_code == 409
            assert busy.json()["code"] == "CF_GUI_BUILD_STATE"

            cancelled = web.post(
                f"/api/v1/builds/{build_id}/cancel", headers=mutation_headers(), json={}
            )
            assert cancelled.status_code == 200
            assert cancelled.json()["state"] == "cancelled"
            assert (
                web.delete(f"/api/v1/builds/{build_id}", headers=mutation_headers()).status_code
                == 200
            )
    finally:
        jobs.shutdown(wait=False)


def test_web_wording_lives_in_the_limitations_registry() -> None:
    launch = next(limit for limit in LIMITATIONS if limit.code == "launch_configuration")

    assert "agent" in launch.summary.lower()
    assert "agent" not in launch.summary_for("web").lower()
    assert launch.summary_for("mcp") == launch.summary
    assert all(
        limit.summary_for("web") == limit.summary
        for limit in LIMITATIONS
        if limit.web_summary is None
    )


def test_the_review_placeholder_is_hidden_once_a_request_is_reviewed(tmp_path: Path) -> None:
    """A class that sets ``display`` needs its own rule to honour ``hidden``."""
    with client(tmp_path) as web:
        bootstrap(web)
        headers = {"Host": HOST, "Sec-Fetch-Site": "same-origin"}
        css = web.get("/static/app.css", headers=headers).text

    assert ".review-empty[hidden] { display: none; }" in css
    assert ".empty-preview[hidden] { display: none; }" in css


def test_form_lists_refuse_fractions_and_keep_names_whole(tmp_path: Path) -> None:
    with client(tmp_path) as web:
        bootstrap(web)
        headers = {"Host": HOST, "Sec-Fetch-Site": "same-origin"}
        script = web.get("/static/app.js", headers=headers).text

    # An integer list is never truncated, and only numeric lists split on "x".
    assert "parseInt" not in script
    assert "Number.isInteger(item)" in script
    assert "numeric ? /[\\s,x]+/ : /[\\s,]+/" in script
