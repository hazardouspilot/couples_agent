"""
Live joint sessions for the web app: one per couple, shared by every
device either partner has open.

What this layer adds on top of the per-turn graph (which is unchanged):

  - WHO SPOKE comes from the logged-in connection, not a typed prefix.
  - ONE TURN AT A TIME. Each live session has an asyncio.Lock. If both
    partners send at once, the second message waits for the first turn to
    finish, then runs through the graph (and the safety gate) on its own.
    A LangGraph thread must never run two turns concurrently: both would
    start from the same checkpoint and one turn's state would be lost.
  - BROADCAST. Each event (a partner's message, the agent's reply, code-
    written crisis text) goes to every open device of both partners.
  - The on-screen log is kept in memory only, for a device that connects
    mid-session. It is dropped when the session ends, like the LangGraph
    thread, so no transcript outlives the session.

Session lifecycle: the first device to connect starts a session; "End
session" runs the curator, closes the session and deletes its thread; the
IPV protocol ends it with no curator, as in the CLI.
"""

import asyncio
import contextlib
from dataclasses import dataclass, field

from fastapi import WebSocket

from app.curator import curate_session
from app.graph import adelete_session_thread, thread_config
from app.memory import db
from app.nodes.context import compute_temporal_context
from app.nodes.exercise import EXERCISES, expected_speaker, get_exercise
from app.nodes.private import private_thread_id
from app.observability import TURNS, MetricsCallback, turn_route
from app.prompts import speaker_message
from app.resources.crisis_resources import format_crisis_message
from app.state import new_session_state

METRICS_CALLBACK = MetricsCallback()
MAX_MESSAGE_CHARS = 4000
MAX_LOG_EVENTS = 500


@dataclass
class LiveSession:
    couple_id: int
    session_id: int
    names: dict[str, str]
    gap: str | None
    graph: object
    checkpointer: object
    model: object
    private_graph: object = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    sockets: dict[str, set[WebSocket]] = field(
        default_factory=lambda: {"partner_a": set(), "partner_b": set()})
    log: list[dict] = field(default_factory=list)
    first_turn: bool = True
    ended: bool = False
    busy: bool = False
    expected: str | None = None
    exercise: str | None = None
    tasks: set = field(default_factory=set)
    # The private box: per partner, its own lock, thread and on-screen log.
    private_locks: dict = field(default_factory=lambda: {
        "partner_a": asyncio.Lock(), "partner_b": asyncio.Lock()})
    private_log: dict = field(default_factory=lambda: {"partner_a": [], "partner_b": []})
    private_started: set = field(default_factory=set)

    @property
    def config(self) -> dict:
        return {**thread_config(self.session_id), "callbacks": [METRICS_CALLBACK]}

    def private_config(self, role: str) -> dict:
        return {"configurable": {"thread_id": private_thread_id(self.session_id, role)},
                "callbacks": [METRICS_CALLBACK]}

    # --- sending ---

    def presence(self) -> dict:
        return {"type": "presence",
                "online": [r for r, s in self.sockets.items() if s]}

    def status(self) -> dict:
        return {"type": "status", "busy": self.busy, "expected": self.expected,
                "exercise": self.exercise}

    async def _send(self, ws: WebSocket, event: dict):
        with contextlib.suppress(Exception):  # a closed socket is cleaned up on disconnect
            await ws.send_json(event)

    async def send_to(self, role: str, event: dict):
        for ws in list(self.sockets[role]):
            await self._send(ws, event)

    async def broadcast(self, event: dict, log: bool = True):
        if log:
            self.log.append(event)
            del self.log[:-MAX_LOG_EVENTS]
        for role in self.sockets:
            await self.send_to(role, event)

    # --- connections ---

    async def attach(self, role: str, ws: WebSocket):
        self.sockets[role].add(ws)
        await self._send(ws, {"type": "hello", "role": role, "names": self.names,
                              "gap": self.gap, "log": self.log,
                              "exercises": [{"key": e.key, "label": e.label}
                                            for e in EXERCISES.values()],
                              "private_log": self.private_log[role]})
        await self._send(ws, self.status())
        await self.broadcast(self.presence(), log=False)

    async def detach(self, role: str, ws: WebSocket):
        self.sockets[role].discard(ws)
        await self.broadcast(self.presence(), log=False)

    # --- a turn ---

    async def start_exercise(self, role: str, key: str):
        chosen = get_exercise(key)
        if chosen is None:
            return
        if self.exercise:
            await self.send_to(role, {"type": "notice", "text":
                                      f"You're in the {self.exercise}. Stop it first to "
                                      "start another."})
            return
        await self.say(role, f"Let's do the {chosen.title}.", start_exercise=chosen.key)

    async def say(self, role: str, text: str, start_exercise: str | None = None):
        text = (text or "").strip()[:MAX_MESSAGE_CHARS]
        if not text:
            return
        async with self.lock:
            if self.ended:
                return
            # An exercise question is for one partner: don't record the
            # other partner's message as that answer. Tell only the sender.
            if self.expected and self.expected != role and not start_exercise:
                await self.send_to(role, {
                    "type": "notice",
                    "text": f"This question is for {self.names[self.expected]}. "
                            "You can answer when it's your turn."})
                return

            extra = ({"active_exercise": start_exercise, "exercise_step": -1}
                     if start_exercise else {})
            turn = {"messages": [speaker_message(text, role, self.names)], "speaker": role, **extra}
            if self.first_turn:
                turn = {**new_session_state(self.couple_id, self.session_id, self.names,
                                            surface="web"), **turn}

            await self.broadcast({"type": "message", "speaker": role, "text": text})
            self.busy = True
            await self.broadcast(self.status(), log=False)
            try:
                nodes_run = set()
                async for chunk in self.graph.astream(turn, self.config, stream_mode="updates"):
                    nodes_run.update(chunk)
                TURNS.labels(turn_route(nodes_run)).inc()
                self.first_turn = False
                state = (await self.graph.aget_state(self.config)).values
            except Exception as e:  # API/network errors: report, keep the session alive
                problem = type(e).__name__
                await self.broadcast({"type": "notice", "text":
                                      f"Something went wrong reaching the model ({problem}). "
                                      "Please try again."}, log=False)
                return
            finally:
                self.busy = False

            for text_block in state.get("display", []):
                await self.broadcast({"type": "display", "text": text_block})
            if state.get("session_ended"):  # IPV protocol: no reply, no curator
                await self._finish(curate=False, reason="safety")
                return
            await self.broadcast({"type": "agent", "text": state["messages"][-1].text})
            chosen = get_exercise(state.get("active_exercise"))
            self.exercise = chosen.title if chosen else None
            self.expected = expected_speaker(state)
            await self.broadcast(self.status(), log=False)

    async def stop_exercise(self, role: str):
        """LANGGRAPH CONCEPT: aupdate_state edits the thread's saved state
        directly, as if a node had returned this update."""
        async with self.lock:
            if self.ended or self.first_turn or not self.exercise:
                return
            await self.graph.aupdate_state(self.config, {
                "active_exercise": None, "exercise_step": -1, "exercise_answers": {}})
            self.exercise, self.expected = None, None
            await self.broadcast({"type": "notice", "text":
                                  f"{self.names[role]} stopped the exercise. "
                                  "Back to talking freely."})
            await self.broadcast(self.status(), log=False)

    async def private(self, role: str, text: str):
        """One partner talking to the companion alone. Runs on that partner's
        own thread and lock, so it works while a joint turn is running, and
        every event goes only to that partner's devices."""
        text = (text or "").strip()[:MAX_MESSAGE_CHARS]
        if not text or self.private_graph is None:
            return

        async def send(event: dict):
            self.private_log[role].append(event)
            del self.private_log[role][:-MAX_LOG_EVENTS]
            await self.send_to(role, event)

        async with self.private_locks[role]:
            if self.ended:
                return
            turn = {"messages": [speaker_message(text, role, self.names)], "speaker": role}
            if role not in self.private_started:
                turn = {**new_session_state(self.couple_id, self.session_id, self.names,
                                            surface="web"),
                        "joint_mode": False, **turn}
            await send({"type": "private", "from": "me", "text": text})
            await self.send_to(role, {"type": "private_status", "busy": True})
            config = self.private_config(role)
            try:
                await self.private_graph.ainvoke(turn, config)
                self.private_started.add(role)
                state = (await self.private_graph.aget_state(config)).values
            except Exception as e:
                await self.send_to(role, {"type": "private", "from": "notice", "text":
                                          f"Something went wrong ({type(e).__name__}). "
                                          "Please try again."})
                return
            finally:
                await self.send_to(role, {"type": "private_status", "busy": False})
            for text_block in state.get("display", []):
                await send({"type": "private", "from": "display", "text": text_block})
            await send({"type": "private", "from": "coach", "text": state["messages"][-1].text})

    async def show_support(self, role: str):
        """Support services on the asking partner's devices only, with no
        model call and nothing logged: asking for help is private."""
        await self.send_to(role, {"type": "display", "text": format_crisis_message(),
                                  "private": True})

    # --- ending ---

    async def end(self, role: str):
        async with self.lock:
            if not self.ended:
                # A status, not a log line: the device shows it while the
                # curator runs and clears it when "ended" arrives.
                await self.broadcast({"type": "ending", "by": role}, log=False)
                await self._finish(curate=True, reason="ended")

    async def _finish(self, curate: bool, reason: str):
        """Curator first (it reads the session from the checkpoint), then
        always close the session and delete its thread. Caller holds the lock."""
        self.ended = True
        notes: list[str] = []
        if curate and not self.first_turn:
            with contextlib.suppress(Exception):  # exit is never blocked
                state = (await self.graph.aget_state(self.config)).values
                if state.get("messages") and not state.get("session_ended"):
                    notes = await asyncio.to_thread(
                        curate_session, self.model, self.couple_id, self.session_id,
                        state["messages"], safety_flagged=bool(state.get("safety_flags")),
                        now_text=state.get("now_text"),
                        temporal_context=state.get("temporal_context"),
                        flagged_ids=state.get("safety_flagged_ids"))
        if db.get_partner_names(self.couple_id):
            db.end_session(self.session_id)
        with contextlib.suppress(Exception):
            await adelete_session_thread(self.checkpointer, self.session_id)
        for role in self.private_log:  # private threads: never curated, always deleted
            with contextlib.suppress(Exception):
                await self.checkpointer.adelete_thread(private_thread_id(self.session_id, role))
            self.private_log[role].clear()
        self.log.clear()
        await self.broadcast({"type": "ended", "reason": reason, "notes": notes}, log=False)


class SessionHub:
    """The live session for each couple, created when a device connects."""

    def __init__(self, graph, checkpointer, model, private_graph=None):
        self.graph, self.checkpointer, self.model = graph, checkpointer, model
        self.private_graph = private_graph
        self.sessions: dict[int, LiveSession] = {}
        self._lock = asyncio.Lock()

    async def get_or_start(self, couple_id: int) -> LiveSession:
        async with self._lock:
            live = self.sessions.get(couple_id)
            if live and not live.ended:
                return live
            names = db.get_partner_names(couple_id)
            session_id = db.start_session(couple_id)
            _, _, gap = compute_temporal_context(couple_id, session_id)
            live = LiveSession(couple_id, session_id, names, gap, self.graph,
                               self.checkpointer, self.model, self.private_graph)
            self.sessions[couple_id] = live
            return live

    def current(self, couple_id: int) -> LiveSession | None:
        live = self.sessions.get(couple_id)
        return live if live and not live.ended else None
