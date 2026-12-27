"""Loopback-only FastAPI application for the CelluloseForge GUI."""

# Embedded HTML, CSS and JavaScript retain readable browser-oriented lines.
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import socket
import threading
import webbrowser
from dataclasses import dataclass, field
from typing import Any, NamedTuple
from urllib.parse import urlencode

from cellulose_forge import __version__
from cellulose_forge.jobs import BuildJobs, BuildStateError, UnknownBuildError
from cellulose_forge.limitations import limitations_for
from cellulose_forge.mcp_server.core import (
    ServerConfig,
    ToolError,
    capability_rows,
)
from cellulose_forge.polymer_profiles import ENGINE_DISPLAY_NAMES, FORCE_FIELD_DISPLAY_NAMES
from cellulose_forge.request_model import RESOURCE_LIMITS, form_model
from cellulose_forge.service import review_build_request, web_build_schema

DEFAULT_GUI_PORT = 8765
MAX_PORT = 65535
MAX_REQUEST_BODY_BYTES = 64 * 1024
SESSION_COOKIE_PREFIX = "cf_gui_"
CSRF_HEADER = "X-CelluloseForge-CSRF"
FETCH_SITES = frozenset({"none", "same-origin"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class RequestBodyTooLargeError(ToolError):
    """The request body exceeds :data:`MAX_REQUEST_BODY_BYTES` (HTTP 413)."""

    def __init__(self) -> None:
        super().__init__(
            "refused",
            f"request body must be at most {MAX_REQUEST_BODY_BYTES} bytes",
            code="CF_REQUEST_LIMIT",
        )


def _reject_json_constant(value: str) -> None:
    raise ToolError(
        "refused",
        f"JSON numeric constant {value} is not finite",
        "use a finite JSON number",
        "CF_REQUEST_LIMIT",
    )


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Refuse a repeated key instead of silently keeping its last value."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ToolError(
                "refused", f"JSON key {key!r} is given more than once", "give each key once"
            )
        result[key] = value
    return result


def _declared_length_error(content_length: str | None) -> ToolError | None:
    """Judge a Content-Length header before any of the body is read."""
    if content_length is None:
        return None
    if not content_length.isascii() or not content_length.isdigit():
        return ToolError("refused", "Content-Length must be a non-negative integer")
    # Compare digit counts first so an enormous header is never converted.
    significant = content_length.lstrip("0")
    if not significant:
        return None
    if len(significant) > len(str(MAX_REQUEST_BODY_BYTES)) or (
        int(significant) > MAX_REQUEST_BODY_BYTES
    ):
        return RequestBodyTooLargeError()
    return None


async def _read_json_object(request: Any) -> dict[str, Any]:
    """Read one bounded JSON object without trusting Content-Length."""
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > MAX_REQUEST_BODY_BYTES:
            raise RequestBodyTooLargeError
    try:
        value = json.loads(
            content,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_json_object,
        )
    except json.JSONDecodeError as error:
        raise ValueError("request body must be valid JSON") from error
    except ValueError as error:
        raise ToolError(
            "refused",
            "a JSON integer is too large to process safely",
            "use a smaller finite integer",
            "CF_REQUEST_LIMIT",
        ) from error
    if not isinstance(value, dict):
        raise ToolError("refused", "request body must be a JSON object")
    return value


def _secure_equal(left: str, right: str) -> bool:
    """Compare untrusted text without raising for non-ASCII input."""
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


class WebRuntime(NamedTuple):
    """The optional web dependencies, imported only when the GUI is used."""

    fastapi: Any
    request: Any
    html: Any
    json: Any
    redirect: Any
    file: Any
    uvicorn: Any


def _require_web() -> WebRuntime:
    try:
        import uvicorn  # noqa: PLC0415
        from fastapi import FastAPI, Request  # noqa: PLC0415
        from fastapi.responses import (  # noqa: PLC0415
            FileResponse,
            HTMLResponse,
            JSONResponse,
            RedirectResponse,
        )
    except ImportError as error:  # pragma: no cover - exercised in a clean install test
        raise ImportError(
            "the local GUI dependencies are missing; install cellulose-forge[web]"
        ) from error
    return WebRuntime(
        FastAPI, Request, HTMLResponse, JSONResponse, RedirectResponse, FileResponse, uvicorn
    )


# How a stable refusal becomes an HTTP status. Everything else is a 422 so a
# browser can show the code and fix without guessing from the status alone.
def _error_status(error: ToolError) -> int:
    if isinstance(error, RequestBodyTooLargeError):
        return 413
    if isinstance(error, UnknownBuildError):
        return 404
    if isinstance(error, BuildStateError):
        return 409
    return 422 if error.status == "refused" else 500


def _error_payload(error: ToolError) -> dict[str, Any]:
    """The shared error envelope: a stable code, a message and a fix.

    The message and fix come from the shared validators and the job service,
    which redact local paths; no traceback, command line or environment value
    is ever placed here.
    """
    return {
        "status": error.status,
        "message": error.message,
        "fix": error.fix,
        "code": error.code,
    }


@dataclass
class WebSecurity:
    """Per-launch browser capability secrets and exact loopback origins."""

    port: int
    bootstrap_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    session_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    csrf_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    cookie_name: str = field(default_factory=lambda: SESSION_COOKIE_PREFIX + secrets.token_hex(12))
    bootstrapped: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def hosts(self) -> frozenset[str]:
        return frozenset({f"127.0.0.1:{self.port}", f"localhost:{self.port}"})

    @property
    def origins(self) -> frozenset[str]:
        return frozenset({f"http://{host}" for host in self.hosts})

    @property
    def bootstrap_url(self) -> str:
        query = urlencode({"token": self.bootstrap_token})
        return f"http://127.0.0.1:{self.port}/bootstrap?{query}"


def _security_headers(response: Any) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; base-uri 'none'; connect-src 'self'; "
        "font-src 'self'; frame-ancestors 'none'; img-src 'self' data:; "
        "object-src 'none'; script-src 'self'; style-src 'self'"
    )


def _page(csrf_token: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="cellulose-forge-csrf" content="{csrf_token}">
  <title>CelluloseForge</title>
  <link rel="stylesheet" href="/static/app.css">
</head>
<body>
  <a class="skip-link" href="#workspace">Skip to workspace</a>
  <header class="topbar">
    <a class="brand" href="/" aria-label="CelluloseForge home">
      <span class="brand-mark" aria-hidden="true">CF</span>
      <span><strong>CelluloseForge</strong><small>Scientific builder</small></span>
    </a>
    <div class="session-state" role="status">
      <span class="status-dot" aria-hidden="true"></span>Secure local session
    </div>
  </header>
  <div class="app-shell">
    <aside class="workflow" aria-label="Build workflow">
      <p class="rail-label">Workflow</p>
      <ol>
        <li class="active" aria-current="step"><span>1</span><div><strong>Describe</strong>
          <small>Choose the system</small></div></li>
        <li><span>2</span><div><strong>Review</strong><small>Check the request</small></div></li>
        <li><span>3</span><div><strong>Build</strong><small>Generate locally</small></div></li>
        <li><span>4</span><div><strong>Inspect</strong><small>View and download</small></div></li>
      </ol>
      <div class="local-note"><strong>Local by design</strong>
        <p>Your structures and reports stay on this computer.</p></div>
    </aside>
    <main id="workspace">
      <section class="metrics" aria-label="Installed capability summary">
        <div><strong id="polymer-count">—</strong><span>Polymers</span></div>
        <div><strong id="allomorph-count">—</strong><span>Allomorphs</span></div>
        <div><strong id="force-field-count">—</strong><span>Force fields</span></div>
        <div><strong id="engine-count">—</strong><span>MD engines</span></div>
      </section>
      <section class="hero" aria-labelledby="page-title">
        <div class="hero-copy">
          <p class="eyebrow">INSTALLED CAPABILITIES</p>
          <h1 id="page-title">Configure a scientific build.</h1>
          <p class="lede">Configure cellulose, chitin and mannan systems through one
          capability-aware scientific workspace.</p>
          <div class="release-note"><span>Local build</span>
            Coordinate-only, CHARMM36 and GLYCAM systems can be built after review.</div>
        </div>
        <figure class="structure-preview">
          <div class="preview-toolbar"><span>Structure preview</span><span id="viewer-count">No atoms</span></div>
          <div id="viewer-wrap" class="viewer-wrap">
            <canvas id="structure-canvas" aria-label="Interactive molecular structure viewer"></canvas>
            <div id="empty-preview" class="empty-preview">
              <strong>3D</strong><span>Complete a build to inspect its structure</span>
            </div>
          </div>
          <figcaption id="viewer-caption">Drag to rotate · scroll to zoom · double-click to reset</figcaption>
        </figure>
      </section>
      <section class="builder-grid" aria-label="Request configuration and review">
        <form id="build-form" class="panel request-panel" novalidate>
          <div class="panel-heading"><div><p class="section-kicker">STEP 1 · DESCRIBE</p>
            <h2>Define the structure</h2></div>
            <span class="core-source">Fields from the installed core</span></div>
          <p class="panel-intro">Choose a supported system. Fields update when the shape,
            force field or polymer changes; hidden values are removed.</p>
          <div class="form-grid form-grid-base">
            <label>Polymer<select id="field-polymer" data-field="polymer"></select></label>
            <label>Allomorph<select id="field-allomorph" data-field="allomorph"></select></label>
            <label>Shape<select id="field-shape" data-field="shape"></select></label>
            <label>Force field<select id="field-force-field" data-field="force_field"></select></label>
          </div>
          <fieldset class="engine-fieldset"><legend>Output engines</legend>
            <p class="field-help">Coordinate-only requests need no engine.</p>
            <div id="engine-fields" class="check-grid"></div>
          </fieldset>
          <div id="shape-fields" class="form-grid"></div>
          <details class="advanced-fields">
            <summary>Position restraints</summary>
            <p class="field-help">Optional selectors use chain/layer numbers or canonical atom names.</p>
            <div id="restraint-fields" class="form-grid"></div>
          </details>
          <div class="form-actions">
            <button id="check-request" class="primary-action" type="submit">Check request</button>
            <button id="reset-request" class="secondary-action" type="reset">Clear form</button>
          </div>
        </form>
        <section id="review-panel" class="panel review-panel" aria-labelledby="review-heading">
          <div class="panel-heading"><div><p class="section-kicker">STEP 2 · REVIEW</p>
            <h2 id="review-heading">Review the request</h2></div>
            <span id="review-badge" class="review-badge">Not checked</span></div>
          <div id="review-empty" class="review-empty">
            <strong>Ready when you are</strong>
            <p>Complete the form and choose <em>Check request</em>. Nothing is built.</p>
          </div>
          <div id="review-result" hidden>
            <div id="review-message" class="review-message" role="status" aria-live="polite"></div>
            <section aria-labelledby="requirements-heading"><h3 id="requirements-heading">Required next</h3>
              <ul id="review-requirements" class="review-list"></ul></section>
            <section aria-labelledby="normalized-heading"><h3 id="normalized-heading">Normalized request</h3>
              <dl id="normalized-request" class="normalized-grid"></dl></section>
            <section aria-labelledby="request-limits-heading"><h3 id="request-limits-heading">Evidence and boundaries</h3>
              <ul id="request-limitations" class="review-list"></ul></section>
            <section id="cli-section" aria-labelledby="cli-heading" hidden>
              <div class="review-section-heading"><h3 id="cli-heading">Equivalent CLI command</h3>
                <button id="copy-command" class="text-action" type="button">Copy</button></div>
              <pre id="cli-command" tabindex="0"></pre>
              <dl id="cli-placeholders" class="placeholder-list"></dl>
            </section>
            <button id="build-next" class="primary-action" type="button" disabled>
              Build coordinate structure
            </button>
            <div id="build-confirmation" class="build-confirmation" hidden>
              <h3>Confirm local build</h3>
              <p>CelluloseForge will create a new isolated job in the configured local
                workspace. Existing builds are never overwritten.</p>
              <div class="confirmation-actions">
                <button id="confirm-build" class="primary-action" type="button">Confirm build</button>
                <button id="cancel-confirmation" class="secondary-action" type="button">Go back</button>
              </div>
            </div>
          </div>
        </section>
      </section>
      <section id="build-results" class="panel results-panel" aria-labelledby="results-heading" hidden>
        <div class="panel-heading"><div><p class="section-kicker">STEPS 3-4 · BUILD AND INSPECT</p>
          <h2 id="results-heading">Local build</h2></div>
          <span id="job-badge" class="review-badge">Queued</span></div>
        <p id="job-message" class="panel-intro" role="status" aria-live="polite"></p>
        <dl id="job-summary" class="job-summary"></dl>
        <div class="job-actions">
          <button id="cancel-job" class="secondary-action" type="button" hidden>Cancel build</button>
          <a id="download-job" class="primary-action link-action" href="#" target="_blank"
            rel="noopener" hidden>Download verified ZIP</a>
          <button id="delete-job" class="danger-action" type="button" hidden>Delete local build</button>
        </div>
        <div class="result-grid">
          <section aria-labelledby="files-heading"><h3 id="files-heading">Verified files</h3>
            <div class="table-wrap"><table><thead><tr><th>File</th><th>Size</th><th>SHA-256</th></tr></thead>
              <tbody id="job-files"></tbody></table></div></section>
          <section aria-labelledby="log-heading"><div class="review-section-heading">
            <h3 id="log-heading">Bounded build log</h3>
            <button id="refresh-job" class="text-action" type="button">Refresh</button></div>
            <pre id="job-log" class="job-log" tabindex="0">Waiting for the builder…</pre></section>
        </div>
        <details id="report-details" hidden><summary>Sanitized build report</summary>
          <pre id="job-report" class="json-result" tabindex="0"></pre></details>
        <details id="manifest-details" hidden><summary>Reproducibility manifest</summary>
          <pre id="job-manifest" class="json-result" tabindex="0"></pre></details>
      </section>
      <section class="panel" aria-labelledby="capabilities-heading">
        <div class="panel-heading">
          <div><p class="section-kicker">LIVE FROM THE CORE</p>
            <h2 id="capabilities-heading">Supported workflows</h2></div>
          <label class="filter">Polymer
            <select id="polymer-filter"><option value="all">All polymers</option></select>
          </label>
        </div>
        <p class="panel-intro">Only combinations reported by the installed core are shown.
        This page keeps no separate compatibility table.</p>
        <p id="capability-status" class="result-status" role="status" aria-live="polite"></p>
        <div id="capabilities" class="capability-grid">
          <div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div>
        </div>
      </section>
      <section class="panel limitations-panel" aria-labelledby="limitations-heading">
        <div class="panel-heading"><div><p class="section-kicker">SCIENTIFIC BOUNDARIES</p>
          <h2 id="limitations-heading">Know before you build</h2></div></div>
        <div id="limitations" class="limitations-list" role="status" aria-live="polite">
          <div class="skeleton short"></div>
        </div>
      </section>
    </main>
  </div>
  <script src="/static/app.js" defer></script>
</body>
</html>"""


_CSS = """
:root { color-scheme: dark; font-family: Inter, ui-sans-serif, -apple-system,
  BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 16px;
  --ink: #f4f7fb; --muted: #96a4b8; --panel: #111927; --panel-2: #151f30;
  --line: #28364b; --accent: #63e6be; --accent-2: #6ea8fe; --canvas: #080d16; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--canvas); color: var(--ink); min-height: 100vh; }
button, select, input { font: inherit; }
.skip-link { position: fixed; left: 1rem; top: -5rem; z-index: 20; background: var(--accent);
  color: #04130e; padding: .75rem 1rem; border-radius: .5rem; font-weight: 800; }
.skip-link:focus { top: 1rem; }
.topbar { height: 72px; border-bottom: 1px solid var(--line); display: flex;
  align-items: center; justify-content: space-between; padding: 0 1.5rem; position: sticky;
  top: 0; z-index: 10; background: rgba(8, 13, 22, .96); backdrop-filter: blur(16px); }
.brand { color: inherit; display: flex; gap: .75rem; align-items: center; text-decoration: none; }
.brand-mark { width: 38px; height: 38px; border: 1px solid #3c516d; border-radius: 11px;
  display: grid; place-items: center; color: var(--accent); font-size: .78rem; font-weight: 900; }
.brand strong, .brand small { display: block; }
.brand small { color: var(--muted); font-size: .72rem; margin-top: .1rem; }
.session-state { border: 1px solid var(--line); background: #0d1521; border-radius: 99px;
  padding: .55rem .8rem; color: #bdc8d8; font-size: .8rem; display: flex;
  align-items: center; gap: .5rem; }
.status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
  box-shadow: 0 0 0 4px rgba(99, 230, 190, .1); }
.app-shell { display: grid; grid-template-columns: 240px minmax(0, 1fr);
  min-height: calc(100vh - 72px); }
.workflow { border-right: 1px solid var(--line); padding: 2rem 1.25rem; background: #0a101a;
  position: sticky; top: 72px; align-self: start; height: calc(100vh - 72px); }
.rail-label, .section-kicker, .eyebrow { color: #9aa9bd; font-size: .72rem;
  font-weight: 850; letter-spacing: .13em; margin: 0 0 1rem; }
.workflow ol { list-style: none; margin: 0; padding: 0; }
.workflow li { position: relative; display: flex; gap: .8rem; min-height: 72px; color: #687991; }
.workflow li:not(:last-child)::after { content: ""; position: absolute; left: 14px;
  top: 34px; height: 32px; border-left: 1px solid #2c3b50; }
.workflow li > span { width: 29px; height: 29px; border: 1px solid #34455d;
  border-radius: 50%; display: grid; place-items: center; flex: 0 0 auto;
  font-size: .75rem; font-weight: 800; }
.workflow li strong, .workflow li small { display: block; }
.workflow li strong { font-size: .9rem; margin-top: .15rem; }
.workflow li small { font-size: .72rem; margin-top: .25rem; }
.workflow li.active { color: var(--ink); }
.workflow li.active > span { background: var(--accent); color: #06130f;
  border-color: var(--accent); }
.local-note { margin-top: 2rem; border: 1px solid #254639; background: #0c1a16;
  border-radius: 14px; padding: 1rem; color: #b9e8d8; }
.local-note strong { font-size: .82rem; }
.local-note p { color: #7eaa9a; font-size: .76rem; line-height: 1.5; margin: .4rem 0 0; }
main { width: min(1280px, calc(100% - 3rem)); margin: 0 auto; padding: 3rem 0 6rem; }
.hero { display: grid; grid-template-columns: 1.15fr .85fr; gap: 2rem; align-items: stretch; }
.hero-copy { padding: 2rem 0; }
.eyebrow { color: var(--accent); margin-bottom: 1.25rem; }
h1 { font-size: clamp(2.75rem, 5.7vw, 5.6rem); line-height: .94;
  letter-spacing: -.055em; margin: 0; max-width: 900px; }
h1 span { color: #8190a6; }
.lede { color: #aab6c8; font-size: clamp(1rem, 1.6vw, 1.25rem); line-height: 1.6;
  max-width: 670px; margin: 1.5rem 0; }
.release-note { display: inline-flex; gap: .7rem; align-items: center; color: #9daabe;
  font-size: .82rem; border-top: 1px solid var(--line); padding-top: 1rem; }
.release-note span { background: #1c3043; color: #91caff; border-radius: 99px;
  padding: .3rem .55rem; font-weight: 750; text-transform: uppercase;
  letter-spacing: .07em; font-size: .66rem; }
.structure-preview { min-height: 380px; border: 1px solid #30425b; background: #0c1421;
  border-radius: 24px; overflow: hidden; display: flex; flex-direction: column;
  position: relative; margin: 0; }
.preview-toolbar { display: flex; justify-content: space-between; padding: 1rem 1.1rem;
  border-bottom: 1px solid #223249; color: #9eacc0; font-size: .75rem; }
.preview-toolbar span:last-child { color: #9aa9bd; }
.viewer-wrap { flex: 1; min-height: 290px; position: relative; overflow: hidden;
  background: radial-gradient(circle at 50% 45%, #17263a 0, #0b1320 72%); touch-action: none; }
#structure-canvas { width: 100%; height: 100%; min-height: 290px; display: block; cursor: grab; }
#structure-canvas:active { cursor: grabbing; }
.empty-preview { position: absolute; inset: 0; display: grid; place-content: center;
  text-align: center; gap: .6rem; color: #9aa9bd; background-image:
  linear-gradient(rgba(110,168,254,.05) 1px, transparent 1px),
  linear-gradient(90deg, rgba(110,168,254,.05) 1px, transparent 1px);
  background-size: 28px 28px; }
.empty-preview strong { font-size: 2rem; color: #6ea8fe; }
.empty-preview span { font-size: .8rem; }
.structure-preview figcaption { color: #9aa9bd; font-size: .75rem; padding: .9rem 1.1rem;
  margin: 0; border-top: 1px solid #223249; }
.metrics { margin: 2.25rem 0; display: grid; grid-template-columns: repeat(4, 1fr);
  border: 1px solid var(--line); border-radius: 16px; overflow: hidden; background: #0d1521; }
.metrics div { padding: 1.1rem 1.25rem; border-right: 1px solid var(--line); }
.metrics div:last-child { border-right: 0; }
.metrics strong, .metrics span { display: block; }
.metrics strong { color: var(--accent); font-size: 1.55rem; letter-spacing: -.03em; }
.metrics span { color: #75869e; font-size: .75rem; margin-top: .2rem; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 22px;
  padding: 1.5rem; margin: 1.25rem 0; box-shadow: 0 30px 80px rgba(0, 0, 0, .16); }
.panel-heading { display: flex; justify-content: space-between; gap: 1rem; align-items: end; }
.section-kicker { margin-bottom: .35rem; color: #71839b; }
h2 { margin: 0; font-size: clamp(1.4rem, 2.2vw, 2rem); letter-spacing: -.025em; }
.panel-intro { color: #8f9db1; line-height: 1.55; max-width: 760px; font-size: .9rem; }
.builder-grid { display: grid; grid-template-columns: minmax(0, 1.12fr) minmax(360px, .88fr);
  gap: 1.25rem; align-items: start; }
.builder-grid .panel { margin-top: 0; }
.review-panel { position: sticky; top: 96px; }
.core-source, .review-badge { color: #9aa9bd; border: 1px solid #35465d; border-radius: 999px;
  padding: .36rem .62rem; font-size: .68rem; font-weight: 750; white-space: nowrap; }
.review-badge.ok { color: #73e6be; border-color: #2f8066; background: #102b25; }
.review-badge.incomplete { color: #f5c96b; border-color: #80692f; background: #2c2616; }
.review-badge.refused { color: #ff9ca7; border-color: #87404a; background: #321a20; }
.form-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .9rem;
  margin-top: 1rem; }
.form-grid-base { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.form-grid label, .engine-fieldset legend { color: #b7c1d0; font-size: .76rem; font-weight: 750; }
.form-grid input, .form-grid select, .form-grid textarea, .form-grid-base select {
  display: block; width: 100%; margin-top: .38rem; box-sizing: border-box; color: var(--ink);
  background: #0c1420; border: 1px solid #35465d; border-radius: 10px; padding: .68rem .75rem; }
.form-grid input:focus, .form-grid select:focus, .form-grid textarea:focus,
.form-grid-base select:focus { outline: 3px solid rgba(99,230,190,.22); border-color: var(--accent); }
.field-help { color: #8392a7; font-size: .74rem; line-height: 1.45; margin: .4rem 0; }
.engine-fieldset { border: 0; border-top: 1px solid var(--line); padding: 1rem 0 0; margin: 1.2rem 0 0; }
.check-grid { display: flex; flex-wrap: wrap; gap: .5rem; }
.check-option { display: inline-flex; align-items: center; gap: .45rem; color: #b7c1d0;
  border: 1px solid #35465d; background: #101a28; border-radius: 9px; padding: .52rem .68rem;
  font-size: .76rem; }
.check-option input { accent-color: var(--accent); }
.advanced-fields { border-top: 1px solid var(--line); margin-top: 1.2rem; padding-top: 1rem; }
.advanced-fields summary { cursor: pointer; color: #b7c1d0; font-weight: 750; }
.form-actions { display: flex; gap: .7rem; margin-top: 1.3rem; }
button { font: inherit; }
.primary-action, .secondary-action, .text-action, .danger-action { border-radius: 10px; padding: .7rem .95rem;
  cursor: pointer; font-weight: 800; }
.primary-action { border: 1px solid #70e8c1; color: #071510; background: var(--accent); }
.secondary-action { border: 1px solid #3b4d65; color: #b8c4d4; background: #131e2d; }
.text-action { border: 0; color: #91caff; background: transparent; padding: .3rem; }
.danger-action { border: 1px solid #87404a; color: #ffc1c8; background: #321a20; }
.primary-action:disabled { cursor: not-allowed; opacity: .5; }
.link-action { display: inline-block; text-decoration: none; }
.review-empty { min-height: 220px; display: grid; place-content: center; text-align: center;
  color: #8291a6; }
.review-empty strong { color: #d5ddea; font-size: 1.05rem; }
.review-empty p { max-width: 330px; line-height: 1.5; }
.review-message { border-left: 3px solid #547495; padding: .75rem .9rem; background: #111d2c;
  color: #c3cddb; line-height: 1.5; border-radius: 0 8px 8px 0; }
.review-message.error { border-color: #ff7b89; color: #ffc1c8; }
.review-panel h3 { font-size: .78rem; color: #9aa9bd; text-transform: uppercase;
  letter-spacing: .08em; margin: 1.2rem 0 .55rem; }
.review-list { margin: 0; padding-left: 1.1rem; color: #bdc7d5; font-size: .8rem; line-height: 1.5; }
.normalized-grid { display: grid; grid-template-columns: minmax(110px,.7fr) 1.3fr; margin: 0;
  border: 1px solid #29394f; border-radius: 10px; overflow: hidden; }
.normalized-grid dt, .normalized-grid dd { margin: 0; padding: .48rem .65rem; border-bottom: 1px solid #26364c;
  font-size: .73rem; overflow-wrap: anywhere; }
.normalized-grid dt { color: #8fa0b6; background: #101a28; }
.normalized-grid dd { color: #d1d9e4; }
.normalized-grid :nth-last-child(-n+2) { border-bottom: 0; }
.review-section-heading { display: flex; justify-content: space-between; align-items: center; }
.review-panel pre { white-space: pre-wrap; overflow-wrap: anywhere; color: #d9f7ed; background: #08120f;
  border: 1px solid #24473c; border-radius: 10px; padding: .8rem; font-size: .72rem; line-height: 1.5; }
.placeholder-list { margin: .5rem 0 1rem; }
.placeholder-list dt { color: #91caff; font-family: ui-monospace, monospace; font-size: .7rem; }
.placeholder-list dd { color: #8f9db1; margin: .15rem 0 .6rem; font-size: .72rem; line-height: 1.4; }
.build-confirmation { margin-top: 1rem; border: 1px solid #38725f; background: #0d201a;
  border-radius: 12px; padding: 1rem; }
.build-confirmation h3 { color: #b9f2df; margin-top: 0; }
.build-confirmation p { color: #9ab9ad; font-size: .8rem; line-height: 1.5; }
.confirmation-actions, .job-actions { display: flex; flex-wrap: wrap; gap: .65rem; margin-top: 1rem; }
.results-panel { scroll-margin-top: 90px; }
.job-summary { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .65rem;
  margin: 1rem 0; }
.job-summary div { border: 1px solid #29394f; background: #0e1724; border-radius: 10px;
  padding: .75rem; }
.job-summary dt { color: #8fa0b6; font-size: .68rem; text-transform: uppercase;
  letter-spacing: .07em; }
.job-summary dd { color: #d8e0eb; margin: .3rem 0 0; font-size: .82rem; overflow-wrap: anywhere; }
.result-grid { display: grid; grid-template-columns: 1.05fr .95fr; gap: 1rem; margin-top: 1.2rem; }
.result-grid h3, .results-panel details summary { color: #b9c5d5; font-size: .82rem; }
.table-wrap { overflow-x: auto; border: 1px solid #29394f; border-radius: 10px; }
table { border-collapse: collapse; width: 100%; min-width: 520px; }
th, td { padding: .62rem .7rem; border-bottom: 1px solid #26364c; text-align: left;
  font-size: .72rem; }
th { color: #91a1b7; background: #101a28; } td { color: #d1d9e4; }
td code { color: #9dc8ff; font-size: .66rem; }
.job-log, .json-result { min-height: 180px; max-height: 360px; overflow: auto; white-space: pre-wrap;
  overflow-wrap: anywhere; color: #cfe8df; background: #08120f; border: 1px solid #24473c;
  border-radius: 10px; padding: .8rem; font-size: .72rem; line-height: 1.5; }
.results-panel details { margin-top: 1rem; border-top: 1px solid var(--line); padding-top: .8rem; }
.results-panel details summary { cursor: pointer; font-weight: 750; }
.filter { color: #8f9db1; font-size: .75rem; font-weight: 700; }
.filter select { display: block; min-width: 180px; margin-top: .4rem; color: var(--ink);
  background: #0c1420; border: 1px solid #35465d; border-radius: 10px;
  padding: .62rem 2.1rem .62rem .75rem; }
.filter select:focus { outline: 3px solid rgba(99, 230, 190, .25); border-color: var(--accent); }
.capability-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: .8rem; margin-top: 1.25rem; }
.capability-card { background: var(--panel-2); border: 1px solid #29394f;
  border-radius: 15px; padding: 1rem; min-height: 150px; }
.capability-card header { display: flex; justify-content: space-between; gap: .5rem;
  align-items: start; }
.capability-card h3 { margin: 0; font-size: 1rem; }
.polymer-tag { color: #83b8ff; background: #172a42; padding: .25rem .45rem;
  border-radius: 6px; font-size: .66rem; text-transform: uppercase; letter-spacing: .07em; }
.capability-card dl { margin: 1rem 0 0; display: grid; gap: .65rem; }
.capability-card dt { color: #9aa9bd; font-size: .68rem; text-transform: uppercase;
  letter-spacing: .08em; }
.capability-card dd { margin: .25rem 0 0; color: #b7c1d0; font-size: .78rem; line-height: 1.45; }
.capability-limits { margin: .9rem 0 0; padding: .75rem 0 0 1rem;
  border-top: 1px solid #29394f; color: #9ba9bc; font-size: .74rem; line-height: 1.45; }
.capability-limits a { color: #91caff; text-decoration-thickness: 1px; }
.result-status { min-height: 1.2rem; color: #b7c1d0; font-size: .8rem; }
.limitations-list { display: grid; gap: .7rem; margin-top: 1.25rem; }
.limit { display: grid; grid-template-columns: 36px 1fr; gap: .8rem; padding: 1rem;
  border: 1px solid #29394f; background: #121c2b; border-radius: 14px; }
.limit-icon { width: 32px; height: 32px; border-radius: 9px; background: #2c2616;
  color: #f5c96b; display: grid; place-items: center; font-weight: 850; }
.limit code { color: #f5c96b; background: transparent; font-size: .72rem; }
.limit p { color: #9ba9bc; margin: .35rem 0 0; line-height: 1.5; font-size: .84rem; }
.skeleton { min-height: 150px; border-radius: 15px; background: #182334;
  animation: pulse 1.5s infinite alternate; }
.skeleton.short { min-height: 72px; }
.error { color: #ff8c98; font-weight: 700; }
@keyframes pulse { to { opacity: .45; } }
@media (prefers-reduced-motion: reduce) { .skeleton { animation: none; } }
@media (max-width: 980px) {
  .app-shell { grid-template-columns: 1fr; } .workflow { display: none; }
  .hero { grid-template-columns: 1fr; } .structure-preview { min-height: 330px; }
  .capability-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .builder-grid, .result-grid { grid-template-columns: 1fr; } .review-panel { position: static; }
  .job-summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 620px) {
  .topbar { padding: 0 1rem; } .session-state { font-size: 0; padding: .7rem; }
  main { width: min(100% - 1.25rem, 1280px); padding-top: 1.5rem; }
  .hero-copy { padding-top: .5rem; } h1 { font-size: 2.7rem; }
  .metrics { grid-template-columns: repeat(2, 1fr); }
  .metrics div:nth-child(2) { border-right: 0; }
  .metrics div:nth-child(-n+2) { border-bottom: 1px solid var(--line); }
  .capability-grid { grid-template-columns: 1fr; }
  .panel-heading { align-items: stretch; flex-direction: column; }
  .filter select { width: 100%; } .panel { padding: 1rem; border-radius: 16px; }
  .form-grid, .form-grid-base { grid-template-columns: 1fr; }
  .job-summary { grid-template-columns: 1fr; }
}
"""

_JS = r"""
const node = (tag, className, text) => {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
};
const list = (values, empty = 'Coordinate only') => values?.length ? values.join(' · ') : empty;
let forceFieldLabels = {};
let engineLabels = {};
const engineList = (row) => {
  return (row.engines || []).map((engine) => engineLabels[engine] || engine);
};
let capabilityRows = [];
let capabilityAllomorphs = {};
let requestSchema = {properties: {}};
let requestFormModel = {shapes: {}};
let reviewedRequest = null;
let activeBuildId = null;
let buildPollTimer = null;
const fieldLabels = {
  cells: 'Unit-cell repeats (a b c)', face: 'Surface face (h k l)', layers: 'Layers',
  chains_per_layer: 'Chains per layer', degree_polymerization: 'Degree of polymerization',
  fibril_model: 'Fibril model', fibril_profile: 'Fibril row profile',
  chain_boundary: 'Chain boundary', slab_width: 'Slab width (Å)',
  slab_thickness: 'Slab thickness (Å)', slab_length: 'Slab length (Å)', vacuum: 'Vacuum (Å)',
  padding_x: 'Transverse padding x (Å)', padding_y: 'Transverse padding y (Å)',
  padding_longitudinal: 'Longitudinal padding (Å)', o6_conformation: 'O6 conformation',
  restrain_chains: 'Restrained chain IDs', restrain_layers: 'Restrained layer IDs',
  restrain_atom_names: 'Restrained atom names', restraint_force: 'Force x y z (kJ/mol/nm²)'
};
const restraintFields = ['restrain_chains', 'restrain_layers', 'restrain_atom_names',
  'restraint_force'];
const csrfToken = () => document.querySelector('meta[name="cellulose-forge-csrf"]').content;
const mutationHeaders = () => ({
  'Content-Type': 'application/json', 'X-CelluloseForge-CSRF': csrfToken()
});
const setWorkflowStep = (active) => {
  document.querySelectorAll('.workflow li').forEach((item, index) => {
    item.classList.toggle('active', index === active);
    if (index === active) item.setAttribute('aria-current', 'step');
    else item.removeAttribute('aria-current');
  });
};
const formatBytes = (bytes) => {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
};
const viewer = {atoms: [], rx: -.35, ry: .55, zoom: 1, dragging: false, x: 0, y: 0};
const atomColours = {C: '#8fa1b7', O: '#f06767', N: '#5f8ff5', H: '#e8edf4', S: '#e5c14d', P: '#e6924f'};
const parsePDB = (text) => {
  const atoms = [];
  text.split(/\r?\n/).forEach((line) => {
    if (!line.startsWith('ATOM  ') && !line.startsWith('HETATM')) return;
    const x = Number(line.slice(30, 38)); const y = Number(line.slice(38, 46));
    const z = Number(line.slice(46, 54));
    if (![x, y, z].every(Number.isFinite)) return;
    const named = line.slice(76, 78).trim() || line.slice(12, 16).trim().replace(/^[0-9]+/, '');
    atoms.push({x, y, z, element: (named[0] || 'C').toUpperCase()});
  });
  if (!atoms.length) throw new Error('The coordinate file contains no readable PDB atoms.');
  const centre = atoms.reduce((sum, atom) => [sum[0] + atom.x, sum[1] + atom.y, sum[2] + atom.z], [0, 0, 0])
    .map((value) => value / atoms.length);
  atoms.forEach((atom) => { atom.x -= centre[0]; atom.y -= centre[1]; atom.z -= centre[2]; });
  return atoms;
};
const drawStructure = () => {
  const canvas = document.getElementById('structure-canvas');
  const bounds = canvas.getBoundingClientRect();
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.floor(bounds.width * ratio));
  canvas.height = Math.max(1, Math.floor(bounds.height * ratio));
  const context = canvas.getContext('2d'); context.scale(ratio, ratio);
  context.clearRect(0, 0, bounds.width, bounds.height);
  if (!viewer.atoms.length) return;
  const cx = Math.cos(viewer.rx); const sx = Math.sin(viewer.rx);
  const cy = Math.cos(viewer.ry); const sy = Math.sin(viewer.ry);
  const rotated = viewer.atoms.map((atom) => {
    const x1 = atom.x * cy + atom.z * sy; const z1 = -atom.x * sy + atom.z * cy;
    return {x: x1, y: atom.y * cx - z1 * sx, z: atom.y * sx + z1 * cx, element: atom.element};
  });
  const extent = Math.max(1, ...rotated.flatMap((atom) => [Math.abs(atom.x), Math.abs(atom.y)]));
  const scale = .43 * Math.min(bounds.width, bounds.height) / extent * viewer.zoom;
  const stride = Math.max(1, Math.ceil(rotated.length / 12000));
  rotated.filter((_atom, index) => index % stride === 0).sort((a, b) => a.z - b.z).forEach((atom) => {
    const depth = Math.max(.65, Math.min(1.35, 1 + atom.z / (extent * 8)));
    context.beginPath(); context.arc(bounds.width / 2 + atom.x * scale,
      bounds.height / 2 - atom.y * scale, Math.max(1.2, 2.6 * depth), 0, Math.PI * 2);
    context.fillStyle = atomColours[atom.element] || '#b58ae8'; context.globalAlpha = .9;
    context.fill();
  });
  context.globalAlpha = 1;
};
const resetViewer = () => { viewer.rx = -.35; viewer.ry = .55; viewer.zoom = 1; drawStructure(); };
const loadStructure = async (buildId) => {
  const response = await fetch(`/api/v1/builds/${buildId}/structure`);
  if (!response.ok) throw new Error('No browser-viewable PDB is available for this build.');
  viewer.atoms = parsePDB(await response.text()); resetViewer();
  document.getElementById('empty-preview').hidden = true;
  document.getElementById('viewer-count').textContent = `${viewer.atoms.length.toLocaleString()} atoms`;
  document.getElementById('viewer-caption').textContent = 'Drag to rotate · scroll to zoom · double-click to reset';
};
const canvas = document.getElementById('structure-canvas');
canvas.addEventListener('pointerdown', (event) => {
  viewer.dragging = true; viewer.x = event.clientX; viewer.y = event.clientY;
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener('pointermove', (event) => {
  if (!viewer.dragging) return;
  viewer.ry += (event.clientX - viewer.x) * .01; viewer.rx += (event.clientY - viewer.y) * .01;
  viewer.x = event.clientX; viewer.y = event.clientY; drawStructure();
});
canvas.addEventListener('pointerup', () => { viewer.dragging = false; });
canvas.addEventListener('wheel', (event) => {
  event.preventDefault(); viewer.zoom = Math.max(.25, Math.min(6, viewer.zoom * Math.exp(-event.deltaY * .001)));
  drawStructure();
}, {passive: false});
canvas.addEventListener('dblclick', resetViewer);
window.addEventListener('resize', drawStructure);
const renderCapabilities = (polymer = 'all') => {
  const target = document.getElementById('capabilities');
  target.replaceChildren();
  const rows = capabilityRows.filter((row) => polymer === 'all' || row.polymer === polymer);
  rows.forEach((row) => {
    const card = node('article', 'capability-card');
    const header = node('header');
    header.append(node('h3', '', forceFieldLabels[row.force_field] || row.force_field));
    header.append(node('span', 'polymer-tag', row.polymer));
    card.append(header);
    const details = node('dl');
    [['Shapes', list(row.shapes)], ['Engines', list(engineList(row))]].forEach(([term, value]) => {
      const group = node('div');
      group.append(node('dt', '', term), node('dd', '', value));
      details.append(group);
    });
    if (row.chain_boundaries) {
      const group = node('div');
      group.append(node('dt', '', 'Chain scope'), node('dd', '', list(row.chain_boundaries)));
      details.append(group);
    }
    card.append(details);
    if (row.limitations?.length) {
      const boundaries = node('ul', 'capability-limits');
      row.limitations.forEach((item) => {
        const entry = node('li');
        const link = node('a', '', item.code);
        link.href = `#limit-${item.code}`;
        link.title = item.summary;
        entry.append(link);
        boundaries.append(entry);
      });
      card.append(boundaries);
    }
    target.append(card);
  });
  document.getElementById('capability-status').textContent = `${rows.length} workflows shown`;
};
const receiveCapabilities = (payload) => {
  capabilityRows = payload.rows || [];
  capabilityAllomorphs = payload.allomorphs || {};
  forceFieldLabels = payload.labels?.force_fields || {};
  engineLabels = payload.labels?.engines || {};
  requestSchema = payload.request_schema || {properties: {}};
  requestFormModel = payload.form_model || {shapes: {}};
  renderCapabilities();
  const polymers = Object.keys(capabilityAllomorphs).length;
  const allomorphs = Object.values(capabilityAllomorphs).flat().length;
  const forceFields = new Set(capabilityRows.filter((row) => row.force_field !== 'none')
    .map((row) => row.force_field)).size;
  const engines = new Set(capabilityRows.flatMap((row) => row.engines || [])).size;
  document.getElementById('polymer-count').textContent = String(polymers);
  document.getElementById('allomorph-count').textContent = String(allomorphs);
  document.getElementById('force-field-count').textContent = String(forceFields);
  document.getElementById('engine-count').textContent = String(engines);
  const filter = document.getElementById('polymer-filter');
  Object.keys(capabilityAllomorphs).forEach((name) => filter.append(node('option', '', name)));
  initializeForm();
};

const setOptions = (select, values, labels = {}, blank = true) => {
  const previous = select.value;
  select.replaceChildren();
  if (blank) {
    const option = node('option', '', 'Choose…');
    option.value = '';
    select.append(option);
  }
  values.forEach((value) => {
    const option = node('option', '', labels[value] || value);
    option.value = value;
    select.append(option);
  });
  if (values.includes(previous)) select.value = previous;
};

const makeField = (name) => {
  const specification = requestSchema.properties?.[name] || {};
  const label = node('label', '', fieldLabels[name] || name.replaceAll('_', ' '));
  let control;
  if (specification.enum) {
    control = node('select');
    setOptions(control, specification.enum);
  } else {
    control = node('input');
    control.type = specification.type === 'integer' || specification.type === 'number'
      ? 'number' : 'text';
    if (control.type === 'number') {
      control.step = specification.type === 'integer' ? '1' : 'any';
      if (specification.minimum !== undefined) control.min = String(specification.minimum);
    }
    if (specification.type === 'array') {
      control.type = 'text';
      control.placeholder = name === 'restrain_atom_names' ? 'C1, C2, O5' : 'e.g. 1 1 0';
      control.dataset.list = specification.items?.type || 'string';
    }
  }
  control.dataset.field = name;
  control.id = `field-${name.replaceAll('_', '-')}`;
  label.htmlFor = control.id;
  label.append(control);
  return label;
};

const updateAllomorphs = () => {
  const polymer = document.getElementById('field-polymer').value;
  setOptions(document.getElementById('field-allomorph'), capabilityAllomorphs[polymer] || []);
};

const updateShapes = () => {
  const polymer = document.getElementById('field-polymer').value;
  const values = [...new Set(capabilityRows
    .filter((row) => row.polymer === polymer)
    .flatMap((row) => row.shapes || []))];
  setOptions(document.getElementById('field-shape'), values);
};

const matchingRows = () => {
  const polymer = document.getElementById('field-polymer').value;
  const shape = document.getElementById('field-shape').value;
  return capabilityRows.filter((row) => row.polymer === polymer && (!shape || row.shapes.includes(shape)));
};

const updateForceFields = () => {
  const select = document.getElementById('field-force-field');
  const values = [...new Set(matchingRows().map((row) => row.force_field))];
  setOptions(select, values, forceFieldLabels, false);
  if (!select.value && values.includes('none')) select.value = 'none';
  updateEngines();
  updateChainBoundaries();
};

const updateEngines = () => {
  const target = document.getElementById('engine-fields');
  const selected = new Set([...target.querySelectorAll('input:checked')].map((item) => item.value));
  target.replaceChildren();
  const forceField = document.getElementById('field-force-field').value;
  const row = matchingRows().find((item) => item.force_field === forceField);
  (row?.engines || []).forEach((engine) => {
    const label = node('label', 'check-option');
    const input = node('input');
    input.type = 'checkbox';
    input.name = 'engines';
    input.value = engine;
    input.checked = selected.has(engine);
    label.append(input, document.createTextNode(engineLabels[engine] || engine));
    target.append(label);
  });
  if (!target.children.length) target.append(node('span', 'field-help', 'Coordinate-only output'));
};

const updateChainBoundaries = () => {
  const select = document.getElementById('field-chain-boundary');
  if (!select) return;
  const shape = document.getElementById('field-shape').value;
  const forceField = document.getElementById('field-force-field').value;
  const modelValues = requestFormModel.shapes?.[shape]?.chain_boundaries || [];
  const row = matchingRows().find((item) => item.force_field === forceField);
  const rowValues = row?.chain_boundaries || modelValues;
  const values = modelValues.filter((value) => rowValues.includes(value));
  setOptions(select, values, {}, values.length !== 1);
  if (values.length === 1) select.value = values[0];
};

const renderShapeFields = () => {
  const shape = document.getElementById('field-shape').value;
  const target = document.getElementById('shape-fields');
  target.replaceChildren();
  (requestFormModel.shapes?.[shape]?.fields || []).forEach((name) => target.append(makeField(name)));
  const polymer = document.getElementById('field-polymer').value;
  const allomorph = document.getElementById('field-allomorph').value;
  if (polymer === 'chitin' && allomorph === 'alpha') target.append(makeField('o6_conformation'));
};

const initializeForm = () => {
  const polymers = Object.keys(capabilityAllomorphs);
  setOptions(document.getElementById('field-polymer'), polymers, {}, false);
  document.getElementById('field-polymer').value = polymers.includes('cellulose') ? 'cellulose' : polymers[0];
  updateAllomorphs();
  updateShapes();
  renderShapeFields();
  updateForceFields();
  const restraints = document.getElementById('restraint-fields');
  restraints.replaceChildren();
  restraintFields.forEach((name) => restraints.append(makeField(name)));
};

const parseList = (value, type) => {
  const parts = value.trim().split(/[\s,x]+/).filter(Boolean);
  if (type === 'integer' || type === 'number') {
    const numbers = parts.map(type === 'integer' ? (item) => Number.parseInt(item, 10) : Number);
    if (numbers.some((item) => !Number.isFinite(item))) throw new Error('Numeric values must be finite.');
    return numbers;
  }
  return parts;
};

const collectRequest = () => {
  const request = {};
  document.querySelectorAll('[data-field]').forEach((control) => {
    if (!control.value) return;
    let value = control.value;
    if (control.dataset.list) value = parseList(value, control.dataset.list);
    else if (control.type === 'number') {
      value = Number(value);
      if (!Number.isFinite(value)) throw new Error(`${fieldLabels[control.dataset.field]} must be finite.`);
    }
    request[control.dataset.field] = value;
  });
  const engines = [...document.querySelectorAll('#engine-fields input:checked')]
    .map((control) => control.value);
  if (engines.length) request.engines = engines;
  return request;
};

const appendDefinition = (target, name, value) => {
  target.append(node('dt', '', name.replaceAll('_', ' ')),
    node('dd', '', Array.isArray(value) ? value.join(' · ') : String(value)));
};

const renderReview = (payload, responseOk = true) => {
  setWorkflowStep(1);
  document.getElementById('review-empty').hidden = true;
  const result = document.getElementById('review-result');
  result.hidden = false;
  const badge = document.getElementById('review-badge');
  const status = responseOk ? payload.status : 'refused';
  badge.className = `review-badge ${status}`;
  badge.textContent = status === 'ok' ? 'Ready' : status === 'incomplete' ? 'Needs input' : 'Refused';
  const message = document.getElementById('review-message');
  message.className = `review-message${responseOk ? '' : ' error'}`;
  message.textContent = responseOk
    ? (status === 'ok' ? 'The request is complete and accepted by deterministic preflight.'
      : 'The request is safe to continue editing, but required values are missing.')
    : `${payload.code ? `${payload.code}: ` : ''}${payload.message || 'Request refused.'}${payload.fix ? ` ${payload.fix}` : ''}`;
  const requirements = document.getElementById('review-requirements');
  requirements.replaceChildren();
  (payload.requirements || []).forEach((item) => requirements.append(node('li', '', item.question)));
  requirements.parentElement.hidden = !(payload.requirements || []).length;
  const normalized = document.getElementById('normalized-request');
  normalized.replaceChildren();
  Object.entries(payload.request || {}).forEach(([name, value]) => appendDefinition(normalized, name, value));
  normalized.parentElement.hidden = !payload.request;
  const limits = document.getElementById('request-limitations');
  limits.replaceChildren();
  (payload.limitations || []).forEach((item) => {
    const entry = node('li');
    const link = node('a', '', item.code);
    link.href = `#limit-${item.code}`;
    entry.append(link, document.createTextNode(` — ${item.summary}`));
    limits.append(entry);
  });
  limits.parentElement.hidden = !(payload.limitations || []).length;
  const cli = document.getElementById('cli-section');
  cli.hidden = !payload.cli;
  if (payload.cli) {
    document.getElementById('cli-command').textContent = payload.cli.display;
    const placeholders = document.getElementById('cli-placeholders');
    placeholders.replaceChildren();
    payload.cli.placeholders.forEach((item) => appendDefinition(placeholders, item.token, item.note));
  }
  const guiForceFields = new Set([
    'none', 'charmm36', 'glycam', 'openff', 'opls-aa', 'opls-aa-sei'
  ]);
  const forceField = payload.request?.force_field || 'none';
  const guiBuildable = guiForceFields.has(forceField);
  reviewedRequest = status === 'ok' ? payload.request : null;
  const build = document.getElementById('build-next');
  build.dataset.ready = String(status === 'ok' && guiBuildable);
  build.disabled = !(status === 'ok' && guiBuildable);
  build.textContent = guiBuildable
    ? (forceField === 'none' ? 'Build coordinate structure' : `Build ${forceField.toUpperCase()} system`)
    : 'This workflow is available through the command line';
  document.getElementById('build-confirmation').hidden = true;
};

const checkRequest = async (event) => {
  event.preventDefault();
  const button = document.getElementById('check-request');
  button.disabled = true;
  button.textContent = 'Checking…';
  try {
    const response = await fetch('/api/v1/requests/validate', {
      method: 'POST', headers: mutationHeaders(), body: JSON.stringify(collectRequest())
    });
    const payload = await response.json();
    renderReview(payload, response.ok);
  } catch (error) {
    renderReview({message: String(error)}, false);
  } finally {
    button.disabled = false;
    button.textContent = 'Check request';
  }
};

const requestJSON = async (path, options = {}) => {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) {
    const detail = `${payload.code ? `${payload.code}: ` : ''}${payload.message || response.statusText}`;
    throw new Error(payload.fix ? `${detail} ${payload.fix}` : detail);
  }
  return payload;
};

const appendSummary = (target, term, value) => {
  const group = node('div');
  group.append(node('dt', '', term), node('dd', '', value ?? '—'));
  target.append(group);
};

const renderJobFiles = (files) => {
  const target = document.getElementById('job-files');
  target.replaceChildren();
  (files || []).forEach((file) => {
    const row = node('tr');
    row.append(node('td', '', file.name), node('td', '', formatBytes(file.bytes)));
    const checksum = node('td');
    checksum.append(node('code', '', file.sha256));
    row.append(checksum);
    target.append(row);
  });
  if (!(files || []).length) {
    const row = node('tr');
    const empty = node('td', '', 'Verified files will appear after a successful build.');
    empty.colSpan = 3;
    row.append(empty); target.append(row);
  }
};

const loadJobDetails = async (buildId) => {
  const [report, manifest] = await Promise.all([
    requestJSON(`/api/v1/builds/${buildId}/report`),
    requestJSON(`/api/v1/builds/${buildId}/manifest`)
  ]);
  document.getElementById('job-report').textContent = JSON.stringify(report.report, null, 2);
  document.getElementById('report-details').hidden = false;
  document.getElementById('job-manifest').textContent = JSON.stringify(manifest, null, 2);
  document.getElementById('manifest-details').hidden = false;
};

const refreshBuild = async () => {
  if (!activeBuildId) return;
  try {
    const payload = await requestJSON(`/api/v1/builds/${activeBuildId}`);
    const state = payload.state;
    setWorkflowStep(state === 'completed' ? 3 : 2);
    const badge = document.getElementById('job-badge');
    badge.className = `review-badge ${state === 'completed' ? 'ok'
      : state === 'queued' || state === 'running' ? 'incomplete' : 'refused'}`;
    badge.textContent = state[0].toUpperCase() + state.slice(1);
    document.getElementById('job-message').textContent = payload.message
      || (state === 'completed' ? 'Build completed and artifacts were verified.'
        : state === 'running' ? 'CelluloseForge is constructing the requested structure.'
          : state === 'queued' ? 'The build is waiting for the local worker.'
            : 'The build did not complete.');
    const summary = document.getElementById('job-summary');
    summary.replaceChildren();
    appendSummary(summary, 'Build ID', payload.build_id);
    appendSummary(summary, 'State', state);
    appendSummary(summary, 'Atoms', payload.atoms);
    appendSummary(summary, 'Completed', payload.completed_at);
    renderJobFiles(payload.files);
    const log = await requestJSON(`/api/v1/builds/${activeBuildId}/log`);
    document.getElementById('job-log').textContent = log.log || 'No builder output yet.';
    const active = state === 'queued' || state === 'running';
    document.getElementById('cancel-job').hidden = !active;
    const download = document.getElementById('download-job');
    download.hidden = !payload.download_available;
    download.href = payload.download_available
      ? `/api/v1/builds/${activeBuildId}/download` : '#';
    document.getElementById('delete-job').hidden = active;
    if (state === 'completed') {
      await loadJobDetails(activeBuildId);
      try {
        await loadStructure(activeBuildId);
      } catch (error) {
        document.getElementById('viewer-caption').textContent = String(error);
      }
    }
    if (active) {
      clearTimeout(buildPollTimer);
      buildPollTimer = setTimeout(refreshBuild, 750);
    } else {
      clearTimeout(buildPollTimer);
      buildPollTimer = null;
    }
  } catch (error) {
    clearTimeout(buildPollTimer);
    document.getElementById('job-message').textContent = `${String(error)} Retrying automatically…`;
    buildPollTimer = activeBuildId ? setTimeout(refreshBuild, 2000) : null;
  }
};

const startBuild = async () => {
  if (!reviewedRequest) return;
  const button = document.getElementById('confirm-build');
  button.disabled = true;
  button.textContent = 'Starting…';
  try {
    const payload = await requestJSON('/api/v1/builds', {
      method: 'POST', headers: mutationHeaders(), body: JSON.stringify(reviewedRequest)
    });
    activeBuildId = payload.build_id;
    document.getElementById('build-confirmation').hidden = true;
    document.getElementById('build-results').hidden = false;
    document.getElementById('report-details').hidden = true;
    document.getElementById('manifest-details').hidden = true;
    document.getElementById('job-message').textContent = payload.reused
      ? 'An identical local build already exists; opening it.'
      : 'The approved request was reserved safely.';
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    document.getElementById('build-results').scrollIntoView({
      behavior: reducedMotion ? 'auto' : 'smooth', block: 'start'
    });
    await refreshBuild();
  } catch (error) {
    document.getElementById('review-message').className = 'review-message error';
    document.getElementById('review-message').textContent = String(error);
  } finally {
    button.disabled = false;
    button.textContent = 'Confirm build';
  }
};

const cancelBuild = async () => {
  if (!activeBuildId) return;
  await requestJSON(`/api/v1/builds/${activeBuildId}/cancel`, {
    method: 'POST', headers: mutationHeaders(), body: '{}'
  });
  await refreshBuild();
};

const deleteBuild = async () => {
  if (!activeBuildId) return;
  const buildId = activeBuildId;
  await requestJSON(`/api/v1/builds/${buildId}`, {
    method: 'DELETE', headers: mutationHeaders(), body: '{}'
  });
  activeBuildId = null;
  clearTimeout(buildPollTimer);
  buildPollTimer = null;
  document.getElementById('build-results').hidden = true;
  setWorkflowStep(1);
  document.getElementById('review-message').textContent = 'The local build was deleted. The reviewed request can be built again.';
};
const receiveLimitations = (payload) => {
  const target = document.getElementById('limitations');
  target.replaceChildren();
  (payload.limits || []).forEach((item) => {
    const entry = node('article', 'limit');
    entry.id = `limit-${item.code}`;
    entry.append(node('span', 'limit-icon', '!'));
    const copy = node('div');
    copy.append(node('code', '', item.code), node('p', '', item.summary));
    entry.append(copy);
    target.append(entry);
  });
};
const load = async (path, id) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  const payload = await response.json();
  if (id === 'capabilities') receiveCapabilities(payload);
  else receiveLimitations(payload);
};
Promise.all([
  load('/api/v1/capabilities', 'capabilities'),
  load('/api/v1/limitations', 'limitations')
]).catch((error) => {
  const target = document.getElementById('capabilities');
  target.textContent = String(error);
  target.classList.add('error');
});
document.getElementById('polymer-filter').addEventListener('change', (event) => {
  renderCapabilities(event.target.value);
});
document.getElementById('field-polymer').addEventListener('change', () => {
  updateAllomorphs(); updateShapes(); renderShapeFields(); updateForceFields();
});
document.getElementById('field-allomorph').addEventListener('change', () => {
  renderShapeFields(); updateChainBoundaries();
});
document.getElementById('field-shape').addEventListener('change', () => {
  renderShapeFields(); updateForceFields();
});
document.getElementById('field-force-field').addEventListener('change', () => {
  updateEngines(); updateChainBoundaries();
});
document.getElementById('build-form').addEventListener('submit', checkRequest);
document.getElementById('build-form').addEventListener('input', () => {
  if (!reviewedRequest) return;
  reviewedRequest = null;
  const build = document.getElementById('build-next');
  build.disabled = true;
  build.textContent = 'Check request again before building';
  document.getElementById('build-confirmation').hidden = true;
});
document.getElementById('build-form').addEventListener('reset', () => {
  setTimeout(() => {
    initializeForm();
    reviewedRequest = null;
    setWorkflowStep(0);
    document.getElementById('review-empty').hidden = false;
    document.getElementById('review-result').hidden = true;
    document.getElementById('build-confirmation').hidden = true;
    const badge = document.getElementById('review-badge');
    badge.className = 'review-badge'; badge.textContent = 'Not checked';
  }, 0);
});
document.getElementById('build-next').addEventListener('click', () => {
  if (!reviewedRequest) return;
  document.getElementById('build-confirmation').hidden = false;
  document.getElementById('confirm-build').focus();
});
document.getElementById('cancel-confirmation').addEventListener('click', () => {
  document.getElementById('build-confirmation').hidden = true;
  document.getElementById('build-next').focus();
});
document.getElementById('confirm-build').addEventListener('click', startBuild);
document.getElementById('refresh-job').addEventListener('click', refreshBuild);
document.getElementById('cancel-job').addEventListener('click', async () => {
  try { await cancelBuild(); }
  catch (error) { document.getElementById('job-message').textContent = String(error); }
});
document.getElementById('delete-job').addEventListener('click', async () => {
  try { await deleteBuild(); }
  catch (error) { document.getElementById('job-message').textContent = String(error); }
});
document.getElementById('copy-command').addEventListener('click', async () => {
  const command = document.getElementById('cli-command').textContent;
  const button = document.getElementById('copy-command');
  try {
    await navigator.clipboard.writeText(command);
    button.textContent = 'Copied';
  } catch (_error) {
    button.textContent = 'Copy unavailable';
  }
  setTimeout(() => { button.textContent = 'Copy'; }, 1500);
});
"""


def create_app(  # noqa: PLR0915
    config: ServerConfig,
    *,
    port: int = DEFAULT_GUI_PORT,
    security: WebSecurity | None = None,
    jobs: BuildJobs | None = None,
) -> Any:
    """Create the authenticated, loopback-only web application.

    The build endpoints are thin: every lifecycle rule, refusal code and path
    check belongs to :class:`~cellulose_forge.jobs.BuildJobs`, so this layer
    only maps HTTP methods onto it and renders the shared error envelope.
    """
    runtime = _require_web()
    html_response, json_response, redirect_response = runtime.html, runtime.json, runtime.redirect
    if not 1 <= port <= MAX_PORT:
        raise ValueError("GUI port must be from 1 through 65535")
    session = security or WebSecurity(port=port)
    if session.port != port:
        raise ValueError("security port must match the application port")
    app = runtime.fastapi(
        title="CelluloseForge local GUI",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.server_config = config
    # Constructing the job service recovers interrupted builds but creates
    # nothing: a launch that is only browsed leaves no workspace behind.
    app.state.jobs = jobs if jobs is not None else BuildJobs(config)
    app.state.security = session

    @app.middleware("http")  # type: ignore[untyped-decorator]
    async def protect(request: Any, call_next: Any) -> Any:  # noqa: PLR0911
        host = request.headers.get("host", "")
        if host not in session.hosts:
            response = json_response(
                {"status": "refused", "message": "invalid Host"}, status_code=400
            )
            _security_headers(response)
            return response
        fetch_site = request.headers.get("sec-fetch-site")
        if fetch_site not in FETCH_SITES:
            response = json_response(
                {
                    "status": "refused",
                    "message": (
                        "open this local link directly or paste it into the browser address bar"
                    ),
                },
                status_code=403,
            )
            _security_headers(response)
            return response
        path = request.url.path
        public = path in {"/api/v1/health", "/bootstrap"}
        if not public:
            supplied = request.cookies.get(session.cookie_name, "")
            if not _secure_equal(supplied, session.session_token):
                response = json_response(
                    {"status": "refused", "message": "local GUI session is required"},
                    status_code=401,
                )
                _security_headers(response)
                return response
        if request.method not in SAFE_METHODS:
            length_error = _declared_length_error(request.headers.get("content-length"))
            if length_error is not None:
                response = json_response(
                    {
                        "status": length_error.status,
                        "message": length_error.message,
                        "code": length_error.code,
                    },
                    status_code=413 if isinstance(length_error, RequestBodyTooLargeError) else 400,
                )
                _security_headers(response)
                return response
            if request.headers.get("origin") != f"http://{host}":
                response = json_response(
                    {"status": "refused", "message": "exact local Origin is required"},
                    status_code=403,
                )
                _security_headers(response)
                return response
            csrf = request.headers.get(CSRF_HEADER, "")
            if not _secure_equal(csrf, session.csrf_token):
                response = json_response(
                    {"status": "refused", "message": "valid CSRF token is required"},
                    status_code=403,
                )
                _security_headers(response)
                return response
            content_type = request.headers.get("content-type", "").split(";", 1)[0].strip()
            if content_type != "application/json":
                response = json_response(
                    {"status": "refused", "message": "application/json is required"},
                    status_code=415,
                )
                _security_headers(response)
                return response
        response = await call_next(request)
        _security_headers(response)
        return response

    @app.get("/bootstrap", response_class=redirect_response)  # type: ignore[untyped-decorator]
    async def bootstrap(token: str = "") -> Any:
        with session.lock:
            valid = not session.bootstrapped and _secure_equal(token, session.bootstrap_token)
            if not valid:
                return json_response(
                    {
                        "status": "refused",
                        "message": "bootstrap link is invalid or already used; relaunch the GUI",
                    },
                    status_code=410,
                )
            session.bootstrapped = True
        response = redirect_response(url="/", status_code=303)
        response.set_cookie(
            session.cookie_name,
            session.session_token,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return response

    @app.get("/", response_class=html_response)  # type: ignore[untyped-decorator]
    async def index() -> Any:
        return html_response(_page(session.csrf_token))

    @app.get("/static/app.css")  # type: ignore[untyped-decorator]
    async def stylesheet() -> Any:
        return html_response(_CSS, media_type="text/css")

    @app.get("/static/app.js")  # type: ignore[untyped-decorator]
    async def javascript() -> Any:
        return html_response(_JS, media_type="text/javascript")

    @app.get("/api/v1/health")  # type: ignore[untyped-decorator]
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "schema_version": 1}

    @app.get("/api/v1/capabilities")  # type: ignore[untyped-decorator]
    async def capabilities() -> dict[str, Any]:
        # Capability listing reads the declared profiles only; no workspace is created.
        payload = dict(capability_rows({"all": True}).structured)
        payload["labels"] = {
            "force_fields": dict(FORCE_FIELD_DISPLAY_NAMES),
            "engines": dict(ENGINE_DISPLAY_NAMES),
        }
        payload["form_model"] = form_model()
        payload["request_schema"] = web_build_schema()
        payload["resource_limits"] = dict(RESOURCE_LIMITS)
        for row in payload.get("rows", []):
            row["limitations"] = [
                {"code": limit.code, "summary": limit.summary_for("web")}
                for limit in limitations_for(
                    force_field=row["force_field"],
                    polymer=row["polymer"],
                    audience="web",
                )
                if limit.force_fields or limit.polymers
            ]
        return payload

    @app.get("/api/v1/limitations")  # type: ignore[untyped-decorator]
    async def limitations() -> dict[str, Any]:
        # The registry holds the wording for each audience; nothing is rewritten here.
        rows = [
            {"code": limit.code, "summary": limit.summary_for("web")}
            for limit in limitations_for(audience="web")
        ]
        return {"status": "ok", "limits": rows}

    def refused(error: ToolError) -> Any:
        return json_response(_error_payload(error), status_code=_error_status(error))

    async def read_body(request: Any) -> dict[str, Any]:
        return await _read_json_object(request)

    async def validate_request(request: Any) -> Any:
        try:
            body = await read_body(request)
            return review_build_request(body)
        except ValueError as error:
            return json_response(
                {"status": "refused", "message": str(error)},
                status_code=400,
            )
        except ToolError as error:
            return refused(error)

    validate_request.__annotations__["request"] = runtime.request
    app.post("/api/v1/requests/validate")(validate_request)

    async def create_build(request: Any) -> Any:
        """Approve one reviewed request and start its isolated build."""
        try:
            body = await read_body(request)
            # Reservation takes a native file lock and creates the isolated
            # directory. Keep that blocking work off the event-loop thread so
            # health checks and status polling remain responsive under lock
            # contention or simultaneous approvals.
            return await asyncio.to_thread(app.state.jobs.create_build, body)
        except ValueError as error:
            return json_response({"status": "refused", "message": str(error)}, status_code=400)
        except ToolError as error:
            return refused(error)

    create_build.__annotations__["request"] = runtime.request
    app.post("/api/v1/builds")(create_build)

    # The job service blocks on a short registry transaction and on checksums,
    # so these handlers are synchronous: Starlette runs them in its thread pool
    # instead of stalling the loop that is still serving status polls.
    @app.get("/api/v1/builds/{build_id}")  # type: ignore[untyped-decorator]
    def build_status(build_id: str) -> Any:
        try:
            return app.state.jobs.build_status(build_id)
        except ToolError as error:
            return refused(error)

    @app.get("/api/v1/builds/{build_id}/log")  # type: ignore[untyped-decorator]
    def build_log(build_id: str) -> Any:
        try:
            return app.state.jobs.build_log(build_id)
        except ToolError as error:
            return refused(error)

    @app.get("/api/v1/builds/{build_id}/report")  # type: ignore[untyped-decorator]
    def build_report(build_id: str) -> Any:
        try:
            return app.state.jobs.build_report(build_id)
        except ToolError as error:
            return refused(error)

    @app.get("/api/v1/builds/{build_id}/manifest")  # type: ignore[untyped-decorator]
    def build_manifest(build_id: str) -> Any:
        try:
            return app.state.jobs.build_manifest(build_id)
        except ToolError as error:
            return refused(error)

    @app.get("/api/v1/builds/{build_id}/download")  # type: ignore[untyped-decorator]
    def build_download(build_id: str) -> Any:
        try:
            download = app.state.jobs.build_download(build_id)
        except ToolError as error:
            return refused(error)
        # The filename is built from the server-generated build ID, so the
        # header can never carry a client-chosen or local path fragment.
        return runtime.file(
            path=download.path,
            media_type=download.media_type,
            filename=download.filename,
            headers={"Content-Disposition": f'attachment; filename="{download.filename}"'},
        )

    @app.get("/api/v1/builds/{build_id}/structure")  # type: ignore[untyped-decorator]
    def build_structure(build_id: str) -> Any:
        """Serve one checksum-verified PDB to the same-origin local viewer."""
        try:
            structure = app.state.jobs.build_structure(build_id)
        except ToolError as error:
            return refused(error)
        return runtime.file(
            path=structure.path,
            media_type=structure.media_type,
            filename=structure.filename,
            headers={"Content-Disposition": f'inline; filename="{structure.filename}"'},
        )

    @app.post("/api/v1/builds/{build_id}/cancel")  # type: ignore[untyped-decorator]
    def cancel_build(build_id: str) -> Any:
        try:
            return app.state.jobs.cancel_build(build_id)
        except ToolError as error:
            return refused(error)

    @app.delete("/api/v1/builds/{build_id}")  # type: ignore[untyped-decorator]
    def delete_build(build_id: str) -> Any:
        try:
            return app.state.jobs.delete_build(build_id)
        except ToolError as error:
            return refused(error)

    return app


def run_gui(
    config: ServerConfig,
    *,
    port: int = DEFAULT_GUI_PORT,
    open_browser: bool = True,
) -> int:
    """Start the loopback-only GUI server."""
    uvicorn = _require_web().uvicorn
    if not 1 <= port <= MAX_PORT:
        raise ValueError("GUI port must be from 1 through 65535")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", port))
        listener.listen(2048)
    except OSError as error:
        listener.close()
        raise RuntimeError(f"cannot bind the local GUI to 127.0.0.1:{port}: {error}") from error
    security = WebSecurity(port=port)
    app = create_app(config, port=port, security=security)
    server = uvicorn.Server(uvicorn.Config(app, access_log=False))
    print(f"CelluloseForge GUI: {security.bootstrap_url}")
    if open_browser:
        threading.Timer(0.75, webbrowser.open, args=(security.bootstrap_url,)).start()
    try:
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            # A terminal Ctrl-C is the normal way to stop the local server.
            pass
    finally:
        # A build that is still running is left to finish or be reclaimed as
        # interrupted on the next launch; nothing new is accepted.
        app.state.jobs.shutdown(wait=False)
        listener.close()
    return 0
