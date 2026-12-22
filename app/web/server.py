"""
The web server: the same per-turn graph, served to two devices at once.

    browser (each partner's phone or laptop)
        |  HTTPS: log in, read memory
        |  WebSocket /ws: say something, start/stop the exercise, end session
        v
    FastAPI app  ->  SessionHub  ->  LiveSession (one per couple)  ->  graph.astream()

Run it with `python server.py` (see the README). On a laptop, Tailscale
serves it to both phones over HTTPS, which phone browsers need for the
microphone later.

Auth: each partner logs in as themselves (see app/memory/auth.py). The
browser holds a random token in an HttpOnly cookie; only its hash is in
the database. The WebSocket reads the same cookie and checks the Origin
header, so another website can't open a socket with your cookie.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from prometheus_client import make_asgi_app
from pydantic import BaseModel

from app.graph import asweep_orphan_threads, build_graph
from app.memory import auth, db, memory_store, timeutil
from app.model import OfflineChatModel, get_model, get_safety_classifier
from app.nodes.private import build_private_graph
from app.web.live import SessionHub

COOKIE = "couples_token"
STATIC = Path(__file__).parent / "static"
_MEMORY_SCOPES = {memory_store.SCOPE_COUPLE}


class RegisterIn(BaseModel):
    username: str
    couple_password: str
    my_name: str
    partner_name: str
    my_password: str


class JoinIn(BaseModel):
    username: str
    couple_password: str
    my_name: str
    my_password: str


class LoginIn(BaseModel):
    username: str
    my_name: str
    my_password: str


def create_app(model=None, classifier=None, checkpoint_path: str | None = None) -> FastAPI:
    """model / classifier: injected in tests (a fake model); by default the
    real ones from .env, or the offline stand-in without a key."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.init_db()
        memory_store.seed_reference_documents()
        path = checkpoint_path or os.environ.get("COUPLES_AGENT_CHECKPOINTS", "checkpoints.db")
        chat_model = model if model is not None else get_model()
        safety_classifier = classifier if model is not None else get_safety_classifier()
        async with AsyncSqliteSaver.from_conn_string(path) as checkpointer:
            await asweep_orphan_threads(checkpointer)  # no session is live at startup
            graph = build_graph(chat_model, checkpointer, safety_classifier)
            private_graph = build_private_graph(chat_model, checkpointer, safety_classifier)
            app.state.hub = SessionHub(graph, checkpointer, chat_model, private_graph)
            app.state.offline = isinstance(chat_model, OfflineChatModel)
            yield

    app = FastAPI(title="Couples companion", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.mount("/metrics", make_asgi_app())
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # --- helpers ---

    def _set_cookie(request: Request, response: Response, token: str):
        secure = (request.url.scheme == "https"
                  or request.headers.get("x-forwarded-proto") == "https")
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=secure,
                            max_age=auth.TOKEN_DAYS * 86400)

    def _who(request: Request) -> tuple[int, str]:
        who = auth.resolve_token(request.cookies.get(COOKIE))
        if not who:
            raise HTTPException(401, "Not logged in.")
        return who

    def _logged_in(request: Request, response: Response, couple_id: int, role: str) -> dict:
        _set_cookie(request, response, auth.issue_token(couple_id, role))
        return {"role": role, "names": db.get_partner_names(couple_id)}

    # --- pages and accounts ---

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.post("/api/register")
    async def register(body: RegisterIn, request: Request, response: Response):
        try:
            couple_id, role = auth.register_web(body.username, body.couple_password,
                                                body.my_name, body.partner_name, body.my_password)
        except auth.AuthError as e:
            raise HTTPException(400, str(e)) from e
        return _logged_in(request, response, couple_id, role)

    @app.post("/api/join")
    async def join(body: JoinIn, request: Request, response: Response):
        try:
            couple_id, role = auth.join(body.username, body.couple_password,
                                        body.my_name, body.my_password)
        except auth.AuthError as e:
            raise HTTPException(400, str(e)) from e
        return _logged_in(request, response, couple_id, role)

    @app.post("/api/login")
    async def login(body: LoginIn, request: Request, response: Response):
        try:
            couple_id, role = auth.partner_login(body.username, body.my_name, body.my_password)
        except auth.AuthError as e:
            raise HTTPException(401, str(e)) from e
        return _logged_in(request, response, couple_id, role)

    @app.post("/api/logout")
    async def logout(request: Request, response: Response):
        auth.revoke_token(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/me")
    async def me(request: Request):
        couple_id, role = _who(request)
        return {"role": role, "names": db.get_partner_names(couple_id),
                "offline": request.app.state.offline}

    # --- memory transparency (the CLI's /memory) ---

    @app.get("/api/memory")
    async def memory_index(request: Request):
        couple_id, _ = _who(request)
        docs = memory_store.list_documents(couple_id, _MEMORY_SCOPES, limit=50)
        return [{"id": d["id"], "type": d["doc_type"], "title": d["title"],
                 "updated": timeutil.humanize_delta(d["updated_at"])} for d in docs]

    @app.get("/api/memory/{doc_id}")
    async def memory_document(doc_id: int, request: Request):
        couple_id, _ = _who(request)
        doc = memory_store.get_document(doc_id)
        if not doc or doc["couple_id"] != couple_id or doc["doc_scope"] not in _MEMORY_SCOPES:
            raise HTTPException(404, "No such document for this account.")
        return {"id": doc["id"], "title": doc["title"], "type": doc["doc_type"],
                "version": doc["version"], "content": doc["content"],
                "updated": timeutil.humanize_delta(doc["updated_at"])}

    # --- the live session ---

    def _origin_ok(ws: WebSocket) -> bool:
        """Browsers always send Origin. Accept this server's own host (as the
        browser or a proxy like Tailscale saw it) or one listed in
        COUPLES_AGENT_ALLOWED_ORIGINS; refuse any other site."""
        origin = ws.headers.get("origin")
        if not origin:
            return True  # not a browser (tests, scripts): the cookie still decides
        allowed = {o.strip() for o in os.environ.get("COUPLES_AGENT_ALLOWED_ORIGINS", "").split(",")
                   if o.strip()}
        hosts = {ws.headers.get("host"), ws.headers.get("x-forwarded-host")} - {None}
        return origin in allowed or origin.split("://", 1)[-1] in hosts

    def _run(live, coro):
        """Run a turn as a task, so this socket keeps reading (e.g. a tap on
        Support services) while the model thinks. The session's lock keeps
        turns in order."""
        task = asyncio.create_task(coro)
        live.tasks.add(task)
        task.add_done_callback(live.tasks.discard)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        if not _origin_ok(ws):
            await ws.close(code=4403)
            return
        who = auth.resolve_token(ws.cookies.get(COOKIE))
        if not who:
            await ws.close(code=4401)
            return
        couple_id, role = who
        await ws.accept()
        live = await ws.app.state.hub.get_or_start(couple_id)
        await live.attach(role, ws)
        try:
            while True:
                event = await ws.receive_json()
                kind = event.get("type") if isinstance(event, dict) else None
                if live.ended:
                    await ws.send_json({"type": "notice", "text": "This session has ended."})
                elif kind == "say":
                    _run(live, live.say(role, str(event.get("text", ""))))
                elif kind == "start_exercise":
                    _run(live, live.say(role, "Let's do a conflict debrief.", start_exercise=True))
                elif kind == "stop_exercise":
                    _run(live, live.stop_exercise(role))
                elif kind == "private":
                    _run(live, live.private(role, str(event.get("text", ""))))
                elif kind == "support":
                    await live.show_support(role)
                elif kind == "end":
                    _run(live, live.end(role))
        except WebSocketDisconnect:
            pass
        finally:
            await live.detach(role, ws)

    return app
