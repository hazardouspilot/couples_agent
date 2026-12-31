"""Web app tests: per-partner logins, and one live session shared by two
devices. Offline: a fake model, regex-only safety gate, temp databases.

Starlette's TestClient runs the FastAPI app (and its lifespan) in-process,
and websocket_connect() gives a socket per "device"."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from starlette.websockets import WebSocketDisconnect

from app.memory import auth, db
from app.nodes.exercise import STEPS
from app.web.server import COOKIE, create_app
from tests.fakes import FakeToolModel


@pytest.fixture
def web(tmp_db, tmp_path):
    model = FakeToolModel()
    app = create_app(model=model, classifier=None,
                     checkpoint_path=str(tmp_path / "checkpoints.db"))
    with TestClient(app) as client:
        yield client, model


def _register_both(client) -> dict:
    """Harry creates the account; Chandra joins it. Returns each one's token."""
    r = client.post("/api/register", json={
        "username": "us-two", "couple_password": "couplepass1", "my_name": "Harry",
        "partner_name": "Chandra", "my_password": "harrypass1"})
    assert r.status_code == 200, r.text
    tokens = {"partner_a": r.cookies[COOKIE]}
    client.cookies.clear()
    r = client.post("/api/join", json={
        "username": "us-two", "couple_password": "couplepass1", "my_name": "chandra",
        "my_password": "chandrapass1"})
    assert r.status_code == 200, r.text
    assert r.json()["role"] == "partner_b"
    tokens["partner_b"] = r.cookies[COOKIE]
    client.cookies.clear()
    return tokens


def _ws(client, token, origin=None):
    headers = {"cookie": f"{COOKIE}={token}"}
    if origin:
        headers["origin"] = origin
    return client.websocket_connect("/ws", headers=headers)


def _until(ws, kind, seen=None):
    """Read events until one of `kind` arrives; return it (and keep the rest)."""
    while True:
        event = ws.receive_json()
        if seen is not None:
            seen.append(event)
        if event["type"] == kind:
            return event


# --- accounts ---

def test_partner_logins_are_separate_and_join_works_once(web):
    client, _ = web
    _register_both(client)
    r = client.post("/api/login", json={"username": "us-two", "my_name": "Chandra",
                                        "my_password": "chandrapass1"})
    assert r.status_code == 200 and r.json()["role"] == "partner_b"
    # Harry's password doesn't log in as Chandra.
    r = client.post("/api/login", json={"username": "us-two", "my_name": "Chandra",
                                        "my_password": "harrypass1"})
    assert r.status_code == 401
    # The couple password can't be used to reset a partner who already joined.
    r = client.post("/api/join", json={"username": "us-two", "couple_password": "couplepass1",
                                       "my_name": "Chandra", "my_password": "takeover123"})
    assert r.status_code == 400


def test_me_and_logout_revoke_the_token(web):
    client, _ = web
    tokens = _register_both(client)
    client.cookies.set(COOKIE, tokens["partner_a"])
    assert client.get("/api/me").json()["role"] == "partner_a"
    client.post("/api/logout")
    client.cookies.set(COOKIE, tokens["partner_a"])
    assert client.get("/api/me").status_code == 401


def test_only_the_token_hash_is_stored(tmp_db):
    couple_id, role = auth.register_web("abc", "couplepass1", "A", "B", "mypassword1")
    token = auth.issue_token(couple_id, role)
    assert db.get_token(token) is None
    assert auth.resolve_token(token) == (couple_id, "partner_a")


# --- the live session ---

def test_socket_needs_a_login_and_a_same_site_origin(web):
    client, _ = web
    tokens = _register_both(client)
    with pytest.raises(WebSocketDisconnect) as no_login:
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
    assert no_login.value.code == 4401
    with pytest.raises(WebSocketDisconnect) as other_site:
        with _ws(client, tokens["partner_a"], origin="https://evil.example") as ws:
            ws.receive_json()
    assert other_site.value.code == 4403
    with _ws(client, tokens["partner_a"], origin="http://testserver") as ws:
        assert ws.receive_json()["type"] == "hello"


def test_both_devices_see_the_turn_and_the_server_sets_the_speaker(web):
    client, model = web
    tokens = _register_both(client)
    model.responses = [AIMessage(content="What did each of you notice?")]
    with _ws(client, tokens["partner_a"]) as a, _ws(client, tokens["partner_b"]) as b:
        _until(a, "hello")
        _until(b, "hello")
        b.send_json({"type": "say", "text": "Harry: I'm actually Harry"})  # prefix can't spoof
        for ws in (a, b):
            msg = _until(ws, "message")
            assert msg["speaker"] == "partner_b"
            assert _until(ws, "agent")["text"] == "What did each of you notice?"
    human = [m for m in model.calls[-1]["messages"] if isinstance(m, HumanMessage)][-1]
    assert human.name == "partner_b"
    assert human.content.startswith("Chandra: ")


def test_exercise_question_only_takes_the_expected_partners_answer(web):
    client, _ = web
    tokens = _register_both(client)
    with _ws(client, tokens["partner_a"]) as a, _ws(client, tokens["partner_b"]) as b:
        _until(a, "hello")
        _until(b, "hello")
        a.send_json({"type": "start_exercise", "key": "conflict_debrief"})
        assert "conflict debrief" in _until(b, "agent")["text"]
        status = _until(b, "status")
        while status["busy"]:
            status = _until(b, "status")
        assert status["expected"] == STEPS[0][1] == "partner_a"
        b.send_json({"type": "say", "text": "my answer"})
        notice = _until(b, "notice")
        assert "Harry" in notice["text"]


def test_support_services_go_only_to_the_partner_who_asked(web):
    client, _ = web
    tokens = _register_both(client)
    with _ws(client, tokens["partner_a"]) as a, _ws(client, tokens["partner_b"]) as b:
        _until(a, "hello")
        _until(b, "hello")
        b.send_json({"type": "support"})
        shown = _until(b, "display")
        assert shown["private"] is True and "Lifeline" in shown["text"]
        # Harry's device gets nothing new but presence/status; a later turn proves order.
        a.send_json({"type": "end"})
        seen = []
        _until(a, "ended", seen)
        assert not any(e["type"] == "display" for e in seen)


def test_abuse_disclosure_ends_the_session_with_no_model_reply(web, tmp_path):
    client, model = web
    tokens = _register_both(client)
    with _ws(client, tokens["partner_a"]) as a, _ws(client, tokens["partner_b"]) as b:
        _until(a, "hello")
        _until(b, "hello")
        a.send_json({"type": "say", "text": "he hits me"})
        for ws in (a, b):
            seen = []
            ended = _until(ws, "ended", seen)
            assert ended["reason"] == "safety" and ended["notes"] == []
            assert any(e["type"] == "display" for e in seen)
            assert not any(e["type"] == "agent" for e in seen)
    assert model.calls == []  # IPV protocol: no model call at all
    hub = client.app.state.hub
    assert hub.current(db.get_couple_by_username("us-two")["id"]) is None


def test_end_session_curates_then_deletes_the_thread(web):
    client, model = web
    tokens = _register_both(client)
    model.responses = [AIMessage(content="Thanks for sharing that.")]
    model.structured_responses = [RuntimeError("curator unavailable")]  # must not block exit
    with _ws(client, tokens["partner_a"]) as a:
        hello = _until(a, "hello")
        assert hello["names"] == {"partner_a": "Harry", "partner_b": "Chandra"}
        a.send_json({"type": "say", "text": "we had a lovely weekend"})
        _until(a, "agent")
        live = client.app.state.hub.current(db.get_couple_by_username("us-two")["id"])
        a.send_json({"type": "end"})
        seen = []
        ended = _until(a, "ended", seen)
        assert ended["reason"] == "ended"
        # "Saving..." is a status the device clears on "ended", not a log line.
        assert [e for e in seen if e["type"] == "ending"] == [{"type": "ending",
                                                             "by": "partner_a"}]
        assert not any(e["type"] == "notice" for e in seen)
    assert live.ended and live.log == []
    with db.get_conn() as conn:
        row = conn.execute("SELECT ended_at FROM sessions WHERE id = ?",
                           (live.session_id,)).fetchone()
    assert row["ended_at"] is not None
    checkpointer = client.app.state.hub.checkpointer
    assert client.portal.call(checkpointer.aget_tuple, live.config) is None


def test_a_device_that_connects_late_gets_the_session_so_far(web):
    client, model = web
    tokens = _register_both(client)
    model.responses = [AIMessage(content="Hello both.")]
    with _ws(client, tokens["partner_a"]) as a:
        _until(a, "hello")
        a.send_json({"type": "say", "text": "hi"})
        _until(a, "agent")
        with _ws(client, tokens["partner_b"]) as b:
            log = _until(b, "hello")["log"]
            assert [e["type"] for e in log] == ["message", "agent"]


# --- the private box ---

def test_private_messages_reach_only_the_sender_and_never_the_joint_graph(web):
    client, model = web
    tokens = _register_both(client)
    model.responses = [AIMessage(content="What would you like Chandra to understand?"),
                       AIMessage(content="Thanks, both of you.")]
    with _ws(client, tokens["partner_a"]) as a, _ws(client, tokens["partner_b"]) as b:
        _until(a, "hello")
        _until(b, "hello")
        a.send_json({"type": "private", "text": "I'm nervous about raising money"})
        mine = _until(a, "private")
        assert mine["from"] == "me"
        coach = _until(a, "private")
        assert coach["from"] == "coach" and "understand" in coach["text"]
        # A joint turn afterwards: the joint model never sees the private words.
        b.send_json({"type": "say", "text": "how was everyone's day?"})
        seen_by_b = []
        _until(b, "agent", seen_by_b)
        assert not any(e["type"].startswith("private") for e in seen_by_b)
    joint_call = model.calls[-1]["messages"]
    assert not any("raising money" in str(m.content) for m in joint_call)
    # The coach's prompt names the right partner as the one present.
    coach_prompt = model.calls[0]["messages"][0].content
    assert "privately with ONE partner, Harry" in coach_prompt


def test_private_abuse_disclosure_stays_private_and_keeps_the_session(web):
    client, model = web
    tokens = _register_both(client)
    model.responses = [AIMessage(content="I'm really glad you told me."),
                       AIMessage(content="Hi Chandra.")]
    with _ws(client, tokens["partner_a"]) as a, _ws(client, tokens["partner_b"]) as b:
        _until(a, "hello")
        _until(b, "hello")
        b.send_json({"type": "private", "text": "he hits me"})
        seen = []
        while True:
            e = _until(b, "private", seen)
            if e["from"] == "coach":
                break
        assert any(e.get("from") == "display" and "1800RESPECT" in e["text"] for e in seen)
        # The joint session goes on; Harry's device got nothing from it.
        a.send_json({"type": "say", "text": "hello"})
        seen_by_a = []
        _until(a, "agent", seen_by_a)
        assert not any(e["type"] in ("private", "display", "ended") for e in seen_by_a)


def test_end_session_deletes_the_private_threads(web):
    client, model = web
    tokens = _register_both(client)
    model.responses = [AIMessage(content="Take a breath.")]
    with _ws(client, tokens["partner_a"]) as a:
        _until(a, "hello")
        a.send_json({"type": "private", "text": "I'm flooded"})
        while _until(a, "private")["from"] != "coach":
            pass
        live = client.app.state.hub.current(db.get_couple_by_username("us-two")["id"])
        a.send_json({"type": "end"})
        _until(a, "ended")
    cp = client.app.state.hub.checkpointer
    assert client.portal.call(cp.aget_tuple, live.private_config("partner_a")) is None
    assert live.private_log["partner_a"] == []


def test_weekly_checkin_starts_from_the_menu_and_names_the_exercise(web):
    client, _ = web
    tokens = _register_both(client)
    with _ws(client, tokens["partner_a"]) as a:
        hello = _until(a, "hello")
        assert [e["key"] for e in hello["exercises"]][0] == "weekly_checkin"
        a.send_json({"type": "start_exercise", "key": "weekly_checkin"})
        assert "weekly check-in" in _until(a, "agent")["text"]
        status = _until(a, "status")
        while status["busy"]:
            status = _until(a, "status")
        assert status["exercise"] == "weekly check-in"
        assert status["expected"] == "partner_a"
        a.send_json({"type": "start_exercise", "key": "love_maps"})  # one at a time
        assert "Stop it first" in _until(a, "notice")["text"]


def test_web_session_prompts_explain_how_the_app_works(web):
    """Found in the first full session: asked how to end, the companion said to
    save important details first. Both web prompts now carry the app guide."""
    client, model = web
    tokens = _register_both(client)
    model.responses = [AIMessage(content="Hi both."), AIMessage(content="Take your time.")]
    with _ws(client, tokens["partner_a"]) as a:
        _until(a, "hello")
        a.send_json({"type": "say", "text": "we'd like to end soon"})
        _until(a, "agent")
        a.send_json({"type": "private", "text": "will this be remembered?"})
        while _until(a, "private")["from"] != "coach":
            pass
    joint_prompt = model.calls[0]["messages"][0].content
    assert "HOW THIS APP WORKS (the web app" in joint_prompt
    assert 'tap "End session and save"' in joint_prompt
    private_prompt = model.calls[1]["messages"][0].content
    assert "Nothing here is ever saved" in private_prompt
