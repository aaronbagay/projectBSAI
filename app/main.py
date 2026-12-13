"""FastAPI entry point for the Bible study PWA (HTMX + Jinja2)."""

from __future__ import annotations

import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, AsyncIterator

import httpx
from fastapi import Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import db, retrieval
from app.config import settings

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
TEMPLATES_DIR = APP_DIR / "templates"

security = HTTPBasic(auto_error=False)


def _get_auth_credentials() -> tuple[str | None, str | None]:
    """Read optional HTTP Basic Auth credentials from environment."""
    user = os.getenv("BASIC_AUTH_USER") or os.getenv("APP_BASIC_AUTH_USER")
    password = os.getenv("BASIC_AUTH_PASS") or os.getenv("APP_BASIC_AUTH_PASS")
    if user and password:
        return user, password
    return None, None


def verify_basic_auth(
    credentials: Annotated[HTTPBasicCredentials | None, Depends(security)],
) -> str | None:
    """Enforce HTTP Basic Auth when BASIC_AUTH_USER and BASIC_AUTH_PASS are set."""
    expected_user, expected_pass = _get_auth_credentials()
    if not expected_user or not expected_pass:
        return None

    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required",
        headers={"WWW-Authenticate": "Basic realm=\"Bible Study\""},
    )
    if credentials is None:
        raise unauthorized

    user_ok = secrets.compare_digest(credentials.username.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = secrets.compare_digest(credentials.password.encode("utf-8"), expected_pass.encode("utf-8"))
    if not (user_ok and pass_ok):
        raise unauthorized
    return credentials.username


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    timeout = httpx.Timeout(
        connect=min(settings.embedding_connect_timeout, settings.chat_connect_timeout),
        read=max(settings.embedding_read_timeout, settings.chat_read_timeout),
        write=30.0,
        pool=10.0,
    )
    async with httpx.AsyncClient(timeout=timeout) as client:
        app.state.http_client = client
        try:
            yield
        finally:
            await asyncio.to_thread(db.close_thread_conn)


app = FastAPI(title="Bible Study PWA", lifespan=lifespan)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/health", response_class=PlainTextResponse)
async def health() -> PlainTextResponse:
    """Lightweight liveness/readiness probe checking SQLite read access."""
    try:
        ok = await asyncio.to_thread(db.ping)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {exc}",
        ) from exc
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database health check returned false",
        )
    return PlainTextResponse("ok", status_code=status.HTTP_200_OK)


@app.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    _user: Annotated[str | None, Depends(verify_basic_auth)],
) -> Response:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "query": "",
            "result": None,
            "error": None,
        },
    )


@app.post("/search", response_class=HTMLResponse)
async def search(
    request: Request,
    _user: Annotated[str | None, Depends(verify_basic_auth)],
    query: Annotated[str, Form()] = "",
) -> Response:
    cleaned_query = " ".join(query.split()).strip()
    if not cleaned_query:
        return templates.TemplateResponse(
            request=request,
            name="partials/results.html",
            context={
                "query": "",
                "result": None,
                "error": "Please enter a theme, topic, or study question.",
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    client: httpx.AsyncClient = request.app.state.http_client
    try:
        result = await retrieval.thematic_search(client, cleaned_query)
    except retrieval.UpstreamError as exc:
        return templates.TemplateResponse(
            request=request,
            name="partials/results.html",
            context={
                "query": cleaned_query,
                "result": None,
                "error": f"Unable to reach {exc.service} service: {exc.detail}",
            },
            status_code=status.HTTP_502_BAD_GATEWAY,
        )

    return templates.TemplateResponse(
        request=request,
        name="partials/results.html",
        context={
            "query": cleaned_query,
            "result": result,
            "error": None,
        },
    )


@app.get("/xrefs/{verse_id}", response_class=HTMLResponse)
async def xrefs(
    request: Request,
    verse_id: str,
    _user: Annotated[str | None, Depends(verify_basic_auth)],
    source_ref: str = "",
) -> Response:
    client: httpx.AsyncClient = request.app.state.http_client
    items = await retrieval.fetch_xrefs(client, verse_id)
    if source_ref:
        items = [
            retrieval.XrefHit(
                source_reference=source_ref,
                verse_id=x.verse_id,
                reference=x.reference,
                text=x.text,
                source=x.source,
            )
            for x in items
        ]

    return templates.TemplateResponse(
        request=request,
        name="partials/xrefs.html",
        context={
            "verse_id": verse_id,
            "source_ref": source_ref,
            "xrefs": items,
        },
    )