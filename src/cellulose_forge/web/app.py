"""Loopback-only FastAPI application for the CelluloseForge GUI."""

# Embedded HTML, CSS and JavaScript retain readable browser-oriented lines.
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import copy
import hmac
import json
import secrets
import socket
import threading
import webbrowser
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlencode

from cellulose_forge import __version__
from cellulose_forge.assistant import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    AssistantClarificationError,
    AssistantError,
    AssistantProposal,
    AssistantScopeError,
    ChatSession,
    propose_with_ollama,
)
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
NGL_ASSET = Path(__file__).with_name("vendor") / "ngl.js"
HERO_IMAGE_NAME = "celluloseforge-force-fields-banner.png"
HERO_IMAGE_ASSET = Path(__file__).with_name("assets") / HERO_IMAGE_NAME
if not HERO_IMAGE_ASSET.is_file():
    # The wheel places the existing documentation image beside the web package.
    # A source checkout serves the same tracked file directly from docs/assets.
    HERO_IMAGE_ASSET = Path(__file__).resolve().parents[3] / "docs" / "assets" / HERO_IMAGE_NAME
SESSION_COOKIE_PREFIX = "cf_gui_"
CSRF_HEADER = "X-CelluloseForge-CSRF"
FETCH_SITES = frozenset({"none", "same-origin"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

AssistantProposer = Callable[..., AssistantProposal]


class WebAssistant:
    """One launch-local guarded conversation that can only propose requests."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        proposer: AssistantProposer = propose_with_ollama,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.proposer = proposer
        self.session = ChatSession(turns=[])
        self.lock = threading.Lock()

    @staticmethod
    def _mark_questions(session: ChatSession, questions: tuple[str, ...]) -> None:
        session.awaiting_dry_confirmation = any("Hydration" in item for item in questions)
        session.awaiting_polarizable_boundary = any("chain_boundary" in item for item in questions)
        session.awaiting_restraint_selector = any(
            "chain IDs or layer IDs" in item for item in questions
        )
        session.awaiting_restraint_force = any(
            "restraint force" in item.lower() for item in questions
        )

    def _limits(self, fields: Mapping[str, Any]) -> list[dict[str, str]]:
        force_field = str(fields.get("force_field", "none"))
        engines = frozenset(str(item) for item in fields.get("engines", []))
        return [
            {"code": limit.code, "summary": limit.summary_for("web")}
            for limit in limitations_for(
                force_field=force_field,
                polymer=(str(fields["polymer"]) if "polymer" in fields else None),
                shape=(str(fields["shape"]) if "shape" in fields else None),
                audience="web",
            )
            if not limit.engines or bool(limit.engines & engines)
        ]

    def turn(self, message: str) -> dict[str, Any]:  # noqa: PLR0911
        """Interpret one turn without reserving, writing or building anything."""
        text = message.strip()
        if not text:
            raise AssistantClarificationError("What system would you like to build?")
        lowered = text.lower()
        with self.lock:
            if lowered == "/reset":
                self.session.reset()
                return {"status": "reset", "message": "Request cleared.", "request": {}}
            if lowered == "/show":
                return {
                    "status": "summary",
                    "message": self.session.summary(),
                    "request": dict(self.session.fields),
                }
            if lowered == "/limits":
                return {
                    "status": "limits",
                    "message": "Current scientific boundaries",
                    "request": dict(self.session.fields),
                    "limitations": self._limits(self.session.fields),
                }
            if text.startswith("/"):
                raise AssistantClarificationError(
                    f"Unknown command: {text}. Use /show, /limits or /reset."
                )
            if lowered.rstrip("!.") in {"hi", "hello", "hey"}:
                return {
                    "status": "message",
                    "message": (
                        "Hello! Describe the cellulose, chitin or mannan system you want to build."
                    ),
                    "request": dict(self.session.fields),
                }
            candidate = copy.deepcopy(self.session)
            notices = candidate.add(text)
            proposal = self.proposer(
                candidate.prompt,
                model=self.model,
                base_url=self.base_url,
                allow_remote=False,
                explicit_fields=candidate.fields,
                dry_only_confirmed=candidate.dry_only_confirmed,
                require_buildable=True,
            )
            if proposal.questions:
                self._mark_questions(candidate, proposal.questions)
                self.session = candidate
                return {
                    "status": "questions",
                    "message": "I need a little more information.",
                    "questions": list(proposal.questions),
                    "notices": list(notices),
                    "request": dict(proposal.request),
                    "model": proposal.model,
                }
            review = review_build_request(proposal.request)
            if review["status"] != "ok":
                questions = tuple(str(item["question"]) for item in review.get("requirements", []))
                self._mark_questions(candidate, questions)
                self.session = candidate
                return {
                    "status": "questions",
                    "message": "I need a little more information.",
                    "questions": list(questions),
                    "notices": list(notices),
                    "request": dict(review.get("request", proposal.request)),
                    "model": proposal.model,
                }
            self.session = candidate
            return {
                "status": "proposal",
                "message": "The request is ready for your review. Nothing has been built.",
                "questions": [],
                "notices": list(notices),
                "request": dict(review["request"]),
                "limitations": self._limits(review["request"]),
                "review": review,
                "model": proposal.model,
            }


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
      <strong>CelluloseForge</strong>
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
          <h1 id="page-title">Configure your crystal</h1>
          <p class="lede">Choose cellulose, chitin or mannan; select its crystal form
          and geometry; then choose a force field and simulation engine. CelluloseForge
          checks the combination before generating files.</p>
          <figure class="hero-illustration">
            <img src="/static/assets/celluloseforge-force-fields-banner.png"
              alt="CelluloseForge overview of crystal geometries, force fields and molecular-dynamics engines"
              width="1672" height="941">
          </figure>
        </div>
        <figure class="structure-preview">
          <div class="preview-toolbar"><span>Structure preview</span><span id="viewer-count">No atoms</span></div>
          <div id="viewer-wrap" class="viewer-wrap">
            <div id="structure-viewer" role="img" aria-label="Interactive molecular structure viewer"></div>
            <div id="empty-preview" class="empty-preview">
              <strong>3D</strong><span>Complete a build to inspect its structure</span>
            </div>
          </div>
          <figcaption class="viewer-footer"><span id="viewer-caption">Drag to rotate · scroll to zoom · double-click to reset</span>
            <span class="viewer-actions"><button id="reset-viewer" class="text-action" type="button" hidden>Reset view</button>
            <a id="download-structure" href="#" download hidden>Download PDB for PyMOL/VMD</a></span></figcaption>
        </figure>
      </section>
      <section class="panel assistant-panel" aria-labelledby="assistant-heading">
        <div class="panel-heading"><div><p class="section-kicker">OPTIONAL LOCAL AI</p>
          <h2 id="assistant-heading">Describe the build in your own words</h2></div>
          <span class="core-source">Guarded by CelluloseForge's schema</span></div>
        <p class="panel-intro">Describe the structure you want in plain language. The local
          AI helps complete the build options, while CelluloseForge checks every choice.
          It cannot start a build; you must review and confirm it.</p>
        <div id="assistant-conversation" class="assistant-conversation" role="log"
          aria-live="polite" aria-label="Assistant conversation">
          <div class="assistant-message"><strong>CelluloseForge</strong>
            <p>Tell me what cellulose, chitin or mannan system you want to build.</p></div>
        </div>
        <form id="assistant-form" class="assistant-compose">
          <label for="assistant-message">Your request</label>
          <textarea id="assistant-message" rows="3"
            placeholder="Build a finite cellulose I-beta (110) slab…"></textarea>
          <div class="form-actions">
            <button id="assistant-send" class="primary-action" type="submit">Send</button>
            <button id="assistant-reset" class="secondary-action" type="button">Reset chat</button>
          </div>
        </form>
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
            <summary>Position restraints (optional)</summary>
            <p class="field-help">For slabs and fibrils, select chain IDs or transverse-layer IDs.
              Optionally restrict the selection by canonical atom names, then provide the x, y and z force constants.</p>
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
            <h3 id="log-heading">Build log</h3>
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
        <div id="capabilities" class="capability-grid">
          <div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div>
        </div>
      </section>
      <footer class="citation-footer" aria-labelledby="citation-heading">
        <p class="section-kicker">PLEASE CITE</p>
        <h2 id="citation-heading">CelluloseForge</h2>
        <p>Sridhar, A. S.; Bajada, M. A. “CelluloseForge: Crystallography-first
          construction of cellulose systems for molecular simulation.” ChemRxiv (2026).
          <a href="https://doi.org/10.26434/chemrxiv.15011884/v1" target="_blank"
            rel="noopener">doi:10.26434/chemrxiv.15011884/v1</a>.</p>
        <p>Software release 1.8.0:
          <a href="https://doi.org/10.5281/zenodo.24011453" target="_blank" rel="noopener">
            doi:10.5281/zenodo.24011453</a>.</p>
      </footer>
    </main>
  </div>
  <script src="/static/vendor/ngl.js" defer></script>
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
.brand strong { display: block; }
.session-state { border: 1px solid var(--line); background: #0d1521; border-radius: 99px;
  padding: .55rem .8rem; color: #bdc8d8; font-size: .8rem; display: flex;
  align-items: center; gap: .5rem; }
.assistant-panel { margin-bottom: 1rem; }
.assistant-conversation { display: grid; gap: .65rem; max-height: 24rem; overflow: auto;
  padding: .75rem; border: 1px solid var(--line); border-radius: .75rem; background: #0b121d; }
.assistant-message { max-width: 88%; padding: .7rem .85rem; border-radius: .75rem;
  background: var(--panel-2); border: 1px solid var(--line); }
.assistant-message.user { justify-self: end; background: #112a2a; border-color: #28564e; }
.assistant-message p { margin: .25rem 0 0; white-space: pre-wrap; }
.assistant-message ul { margin: .4rem 0 0; padding-left: 1.2rem; }
.assistant-compose { margin-top: .8rem; }
.assistant-compose label { display: block; color: var(--muted); font-size: .8rem; font-weight: 700; }
.assistant-compose textarea { width: 100%; margin-top: .35rem; resize: vertical; min-height: 5rem;
  border: 1px solid var(--line); border-radius: .65rem; background: #0b121d; color: var(--ink);
  padding: .75rem; font: inherit; }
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
main { width: min(1280px, calc(100% - 3rem)); margin: 0 auto; padding: 3rem 0 6rem; }
.hero { display: grid; grid-template-columns: 1.15fr .85fr; gap: 2rem; align-items: stretch; }
.hero-copy { padding: 2rem 0; }
.eyebrow { color: var(--accent); margin-bottom: 1.25rem; }
h1 { font-size: clamp(2.2rem, 3.4vw, 3.5rem); line-height: 1.04;
  letter-spacing: -.04em; margin: 0; max-width: 900px; }
h1 span { color: #8190a6; }
.lede { color: #aab6c8; font-size: clamp(1rem, 1.6vw, 1.25rem); line-height: 1.6;
  max-width: 670px; margin: 1.5rem 0; }
.hero-illustration { margin: 1.5rem 0 0; max-width: 670px; overflow: hidden;
  border: 1px solid #30425b; border-radius: 18px; background: #0c1421;
  box-shadow: 0 22px 55px rgba(0, 0, 0, .28); }
.hero-illustration img { display: block; width: 100%; height: auto; }
.structure-preview { min-height: 380px; border: 1px solid #30425b; background: #0c1421;
  border-radius: 24px; overflow: hidden; display: flex; flex-direction: column;
  position: relative; margin: 0; }
.preview-toolbar { display: flex; justify-content: space-between; padding: 1rem 1.1rem;
  border-bottom: 1px solid #223249; color: #9eacc0; font-size: .75rem; }
.preview-toolbar span:last-child { color: #9aa9bd; }
.viewer-wrap { flex: 1; min-height: 290px; position: relative; overflow: hidden;
  background: radial-gradient(circle at 50% 45%, #17263a 0, #0b1320 72%); touch-action: none; }
#structure-viewer { width: 100%; height: 100%; min-height: 290px; display: block; }
.empty-preview { position: absolute; inset: 0; display: grid; place-content: center;
  text-align: center; gap: .6rem; color: #9aa9bd; background-image:
  linear-gradient(rgba(110,168,254,.05) 1px, transparent 1px),
  linear-gradient(90deg, rgba(110,168,254,.05) 1px, transparent 1px);
  background-size: 28px 28px; pointer-events: none; }
.empty-preview[hidden] { display: none; }
.empty-preview strong { font-size: 2rem; color: #6ea8fe; }
.empty-preview span { font-size: .8rem; }
.structure-preview figcaption { color: #9aa9bd; font-size: .75rem; padding: .9rem 1.1rem;
  margin: 0; border-top: 1px solid #223249; }
.viewer-footer { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
.viewer-actions { display: flex; align-items: center; gap: .8rem; white-space: nowrap; }
.viewer-actions a, .text-action { color: #9fc0ff; font: inherit; }
.text-action { border: 0; padding: 0; background: transparent; cursor: pointer; }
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
.review-empty[hidden] { display: none; }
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
.result-status { min-height: 1.2rem; color: #b7c1d0; font-size: .8rem; }
.skeleton { min-height: 150px; border-radius: 15px; background: #182334;
  animation: pulse 1.5s infinite alternate; }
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
  .hero-copy { padding-top: .5rem; } h1 { font-size: 2.15rem; }
  .metrics { grid-template-columns: repeat(2, 1fr); }
  .metrics div:nth-child(2) { border-right: 0; }
  .metrics div:nth-child(-n+2) { border-bottom: 1px solid var(--line); }
  .capability-grid { grid-template-columns: 1fr; }
  .panel-heading { align-items: stretch; flex-direction: column; }
  .filter select { width: 100%; } .panel { padding: 1rem; border-radius: 16px; }
  .form-grid, .form-grid-base { grid-template-columns: 1fr; }
  .job-summary { grid-template-columns: 1fr; }
}
/* Editorial, light visual treatment with system fonts (no network dependency). */
:root {
  color-scheme: light;
  font-family: Inter, "Avenir Next", -apple-system, BlinkMacSystemFont,
    "Segoe UI", sans-serif;
  --ink: #1c2b46;
  --muted: #58677d;
  --panel: #ffffff;
  --panel-2: #fbfaf7;
  --line: #d9dce2;
  --accent: #8a6727;
  --accent-2: #1c2b46;
  --canvas: #f6f5f1;
}
body { background: var(--canvas); color: var(--ink); }
.topbar { background: rgba(255, 255, 255, .96); }
.brand-mark { border-color: #cbb98f; color: var(--accent); background: #fbf8ef; }
.brand strong, h1, h2, .review-empty strong {
  font-family: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
  font-weight: 500;
  letter-spacing: -.025em;
}
#page-title { font-size: clamp(1.4rem, 2.2vw, 2rem); }
.session-state { background: #f8f7f3; color: #43516a; }
.assistant-conversation, .assistant-compose textarea { background: #f8f7f4; }
.assistant-message { background: #fff; }
.assistant-message.user { background: #edf1f7; border-color: #d2d9e5; }
.status-dot { background: #52785e; box-shadow: 0 0 0 4px rgba(82, 120, 94, .12); }
.workflow { background: #f0efeb; }
.workflow li { color: #667186; }
.workflow li:not(:last-child)::after { border-color: #c9cbd0; }
.workflow li > span { border-color: #c4c8ce; }
.workflow li.active > span { background: var(--accent-2); color: #fff; border-color: var(--accent-2); }
.eyebrow, .section-kicker, .rail-label { color: #76591f; }
h1 span { color: #68758a; }
.lede, .panel-intro { color: #526177; }
.hero-illustration, .structure-preview { background: #fff; border-color: #d9dce2; }
.hero-illustration { box-shadow: 0 18px 42px rgba(28, 43, 70, .10); }
.preview-toolbar, .structure-preview figcaption { color: #536178; border-color: #e3e4e6; }
.preview-toolbar span:last-child { color: #6a7588; }
.viewer-wrap { background: radial-gradient(circle at 50% 45%, #f2f0ea 0, #fff 72%); }
.empty-preview { color: #58677d; background-image:
  linear-gradient(rgba(138,103,39,.06) 1px, transparent 1px),
  linear-gradient(90deg, rgba(138,103,39,.06) 1px, transparent 1px); }
.empty-preview strong { color: var(--accent-2); }
.viewer-actions a, .text-action { color: #344e75; }
.metrics, .panel, .capability-card { background: #fff; }
.metrics strong { color: var(--accent); }
.metrics span, .section-kicker { color: #5a6679; }
.panel { box-shadow: 0 18px 45px rgba(28, 43, 70, .06); }
.core-source, .review-badge { color: #4c5b72; border-color: #cbd0d7; }
.review-badge.ok { color: #245c3c; border-color: #9ab9a2; background: #edf6ef; }
.review-badge.incomplete { color: #74530d; border-color: #d9c48d; background: #fbf5e5; }
.review-badge.refused { color: #8a2733; border-color: #d9a2a7; background: #fbefef; }
.form-grid label, .engine-fieldset legend, .check-option, .advanced-fields summary { color: #34435b; }
.form-grid input, .form-grid select, .form-grid textarea, .form-grid-base select,
.filter select { color: #1c2b46; background: #fff; border-color: #bfc6d0; }
.form-grid input:focus, .form-grid select:focus, .form-grid textarea:focus,
.form-grid-base select:focus, .filter select:focus {
  outline: 3px solid rgba(138, 103, 39, .18); border-color: var(--accent);
}
.field-help, .filter { color: #56647a; }
.check-option { background: #fbfaf7; border-color: #d4d7dc; }
.check-option input { accent-color: var(--accent-2); }
.primary-action { border-color: var(--accent-2); color: #fff; background: var(--accent-2); }
.primary-action:hover:not(:disabled) { background: #293d5f; }
.secondary-action { border-color: #aeb7c4; color: #243550; background: #fff; }
.danger-action { border-color: #d7a1a6; color: #812a35; background: #fbefef; }
.review-empty, .review-list, .normalized-grid dd, .job-summary dd, td,
.capability-card dd, .result-status { color: #34435b; }
.review-empty strong, .capability-card h3 { color: #1c2b46; }
.review-message { border-color: #7186a4; background: #f1f4f8; color: #34435b; }
.review-message.error, .error { color: #8a2733; }
.review-panel h3, .result-grid h3, .results-panel details summary { color: #45536a; }
.normalized-grid { border-color: #d9dce2; }
.normalized-grid dt, th { color: #48566d; background: #f3f2ee; }
.normalized-grid dd, th, td { border-color: #e2e3e5; }
.review-panel pre, .job-log, .json-result { color: #243550; background: #f5f6f8; border-color: #d7dce3; }
.placeholder-list dt { color: #344e75; }
.placeholder-list dd { color: #536178; }
.build-confirmation { border-color: #9ab9a2; background: #eff6f0; }
.build-confirmation h3 { color: #245c3c; }
.build-confirmation p { color: #405d49; }
.job-summary div { border-color: #d9dce2; background: #fbfaf7; }
.job-summary dt, .capability-card dt { color: #59677d; }
.table-wrap { border-color: #d9dce2; }
.polymer-tag { color: #344e75; background: #edf1f7; }
.skeleton { background: #e7e6e1; }
.citation-footer { margin: 2.5rem 0 0; padding: 1.5rem 0 0; border-top: 1px solid var(--line); }
.citation-footer h2 { font-size: 1.3rem; }
.citation-footer p:not(.section-kicker) { max-width: 760px; color: #4c5b72; font-size: .82rem; line-height: 1.55; }
.citation-footer a { color: #344e75; }
"""

_JS = r"""
const node = (tag, className, text) => {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
};
const list = (values, empty = 'None') => values?.length ? values.join(' · ') : empty;
let forceFieldLabels = {};
let engineLabels = {};
const engineList = (row) => {
  return (row.engines || []).map((engine) => engineLabels[engine] || engine);
};
let capabilityRows = [];
let capabilityAllomorphs = {};
let requestSchema = {properties: {}};
let requestFormModel = {shapes: {}};
const shapeLabels = {
  'unit-cell': 'Unit cell (smallest crystal repeat)',
  bulk: 'Bulk crystal (replicated periodic)',
  slab: 'Surface slab (exposed crystal face)',
  fibril: 'Fibril (finite cross-section)'
};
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
let molecularStage = null;
let molecularComponent = null;
let viewerResizeObserver = null;
const ensureViewer = () => {
  if (molecularStage) return molecularStage;
  if (!window.NGL || !window.WebGLRenderingContext) {
    throw new Error('Interactive 3D viewing is unavailable in this browser. Download the PDB for PyMOL or VMD.');
  }
  molecularStage = new NGL.Stage('structure-viewer', {
    backgroundColor: '#0b1320', cameraType: 'orthographic', quality: 'medium'
  });
  viewerResizeObserver = new ResizeObserver(() => molecularStage.handleResize());
  viewerResizeObserver.observe(document.getElementById('viewer-wrap'));
  return molecularStage;
};
const resetViewer = () => { if (molecularStage) molecularStage.autoView(250); };
const loadStructure = async (buildId) => {
  const response = await fetch(`/api/v1/builds/${buildId}/structure`);
  if (!response.ok) throw new Error('No browser-viewable PDB is available for this build.');
  const text = await response.text();
  const atomCount = text.split(/\r?\n/).filter((line) => line.startsWith('ATOM  ') || line.startsWith('HETATM')).length;
  if (!atomCount) throw new Error('The coordinate file contains no readable PDB atoms.');
  const stage = ensureViewer();
  stage.removeAllComponents();
  molecularComponent = await stage.loadFile(new File([text], 'structure.pdb', {type: 'chemical/x-pdb'}), {useWorker: false});
  if (atomCount <= 30000) molecularComponent.addRepresentation('ball+stick', {multipleBond: 'symmetric'});
  else if (atomCount <= 200000) molecularComponent.addRepresentation('licorice', {radiusScale: .45, quality: 'low'});
  else molecularComponent.addRepresentation('point', {pointSize: 1.5});
  if (molecularComponent.structure && molecularComponent.structure.unitcell) {
    molecularComponent.addRepresentation('unitcell');
  }
  molecularComponent.autoView(0);
  document.getElementById('empty-preview').hidden = true;
  document.getElementById('viewer-count').textContent = `${atomCount.toLocaleString()} atoms`;
  document.getElementById('viewer-caption').textContent = 'Drag to rotate · scroll to zoom · double-click to reset';
  const reset = document.getElementById('reset-viewer'); reset.hidden = false;
  const download = document.getElementById('download-structure');
  download.href = `/api/v1/builds/${buildId}/structure`; download.hidden = false;
};
document.getElementById('reset-viewer').addEventListener('click', resetViewer);
document.getElementById('structure-viewer').addEventListener('dblclick', resetViewer);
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
    target.append(card);
  });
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
      const placeholders = {
        cells: 'e.g. 2 2 2', face: 'e.g. 1 1 0', fibril_profile: 'e.g. 2 3 2',
        restrain_atom_names: 'C1, C2, O5', restraint_force: 'e.g. 1000 1000 1000'
      };
      control.placeholder = placeholders[name] || 'e.g. 1 2 3';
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
  setOptions(document.getElementById('field-shape'), values, shapeLabels);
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
  if (!target.children.length) target.append(node('span', 'field-help', 'None'));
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
  // Numbers may be written 2x2x2; names are split only on spaces and commas.
  const numeric = type === 'integer' || type === 'number';
  const parts = value.trim().split(numeric ? /[\s,x]+/ : /[\s,]+/).filter(Boolean);
  if (type === 'integer' || type === 'number') {
    const numbers = parts.map(Number);
    if (numbers.some((item) => !Number.isFinite(item))) throw new Error('Numeric values must be finite.');
    if (type === 'integer' && numbers.some((item) => !Number.isInteger(item))) {
      throw new Error('Whole numbers are required here.');
    }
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

const appendAssistantMessage = (speaker, text, questions = []) => {
  const conversation = document.getElementById('assistant-conversation');
  const message = node('div', `assistant-message${speaker === 'You' ? ' user' : ''}`);
  message.append(node('strong', '', speaker), node('p', '', text));
  if (questions.length) {
    const listElement = node('ul');
    questions.forEach((question) => listElement.append(node('li', '', question)));
    message.append(listElement);
  }
  conversation.append(message);
  conversation.scrollTop = conversation.scrollHeight;
};

const applyAssistantRequest = (request) => {
  const polymer = document.getElementById('field-polymer');
  if (request.polymer) polymer.value = request.polymer;
  updateAllomorphs(); updateShapes();
  if (request.allomorph) document.getElementById('field-allomorph').value = request.allomorph;
  if (request.shape) document.getElementById('field-shape').value = request.shape;
  renderShapeFields(); updateForceFields();
  if (request.force_field) document.getElementById('field-force-field').value = request.force_field;
  updateEngines(); updateChainBoundaries();
  Object.entries(request).forEach(([name, value]) => {
    const control = document.querySelector(`[data-field="${name}"]`);
    if (control && name !== 'polymer' && name !== 'allomorph' && name !== 'shape'
        && name !== 'force_field') {
      control.value = Array.isArray(value) ? value.join(' ') : String(value);
    }
  });
  const engines = new Set(request.engines || []);
  document.querySelectorAll('#engine-fields input').forEach((control) => {
    control.checked = engines.has(control.value);
  });
};

const sendAssistantTurn = async (event) => {
  event.preventDefault();
  const input = document.getElementById('assistant-message');
  const text = input.value.trim();
  if (!text) return;
  appendAssistantMessage('You', text);
  input.value = '';
  const button = document.getElementById('assistant-send');
  button.disabled = true; button.textContent = 'Thinking…';
  try {
    const response = await fetch('/api/v1/assistant/turn', {
      method: 'POST', headers: mutationHeaders(), body: JSON.stringify({message: text})
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.message || 'The request was refused.');
    appendAssistantMessage('CelluloseForge', payload.message || 'Request updated.', payload.questions || []);
    if (payload.request && Object.keys(payload.request).length) applyAssistantRequest(payload.request);
    if (payload.status === 'proposal' && payload.review) renderReview(payload.review, true);
  } catch (error) {
    appendAssistantMessage('CelluloseForge', String(error));
  } finally {
    button.disabled = false; button.textContent = 'Send'; input.focus();
  }
};

const resetAssistant = async () => {
  try {
    await requestJSON('/api/v1/assistant/turn', {
      method: 'POST', headers: mutationHeaders(), body: JSON.stringify({message: '/reset'})
    });
    const conversation = document.getElementById('assistant-conversation');
    conversation.replaceChildren();
    appendAssistantMessage('CelluloseForge', 'Request cleared. What would you like to build?');
    document.getElementById('build-form').reset();
  } catch (error) {
    appendAssistantMessage('CelluloseForge', String(error));
  }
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
const loadCapabilities = async () => {
  const path = '/api/v1/capabilities';
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  const payload = await response.json();
  receiveCapabilities(payload);
};
loadCapabilities().catch((error) => {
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
document.getElementById('assistant-form').addEventListener('submit', sendAssistantTurn);
document.getElementById('assistant-reset').addEventListener('click', resetAssistant);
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


def create_app(  # noqa: PLR0913, PLR0915
    config: ServerConfig,
    *,
    port: int = DEFAULT_GUI_PORT,
    security: WebSecurity | None = None,
    jobs: BuildJobs | None = None,
    assistant_model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    assistant_proposer: AssistantProposer = propose_with_ollama,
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
    app.state.assistant = WebAssistant(
        model=assistant_model,
        base_url=ollama_url,
        proposer=assistant_proposer,
    )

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

    @app.get("/static/vendor/ngl.js")  # type: ignore[untyped-decorator]
    async def ngl_javascript() -> Any:
        """Serve the pinned offline molecular viewer inside the authenticated session."""
        return runtime.file(path=NGL_ASSET, media_type="text/javascript")

    @app.get(f"/static/assets/{HERO_IMAGE_NAME}")  # type: ignore[untyped-decorator]
    async def hero_image() -> Any:
        """Serve the README illustration inside the authenticated local session."""
        return runtime.file(path=HERO_IMAGE_ASSET, media_type="image/png")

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

    async def assistant_turn(request: Any) -> Any:
        """Interpret natural language into the same deterministic review payload."""
        try:
            body = await read_body(request)
            if set(body) != {"message"} or not isinstance(body["message"], str):
                raise ToolError(
                    "refused",
                    "assistant requests must contain only one string field named message",
                )
            return await asyncio.to_thread(app.state.assistant.turn, body["message"])
        except ValueError as error:
            return json_response({"status": "refused", "message": str(error)}, status_code=400)
        except AssistantClarificationError as error:
            return {
                "status": "questions",
                "message": "I need a little more information.",
                "questions": [str(error)],
                "request": dict(app.state.assistant.session.fields),
            }
        except AssistantScopeError as error:
            return json_response(
                {
                    "status": "refused",
                    "message": f"That request is outside the supported scope: {error}",
                },
                status_code=422,
            )
        except AssistantError as error:
            return json_response(
                {
                    "status": "refused",
                    "message": f"I could not safely interpret that request: {error}",
                },
                status_code=422,
            )
        except ToolError as error:
            return refused(error)

    assistant_turn.__annotations__["request"] = runtime.request
    app.post("/api/v1/assistant/turn")(assistant_turn)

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
    assistant_model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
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
    app = create_app(
        config,
        port=port,
        security=security,
        assistant_model=assistant_model,
        ollama_url=ollama_url,
    )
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
