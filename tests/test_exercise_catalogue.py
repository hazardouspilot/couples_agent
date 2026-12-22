"""The exercise catalogue run through the generic engine: every exercise
asks code-written questions in turn, makes one model call for the
reflection, and saves its answers before that call."""

import json
import re

import pytest
from langchain_core.messages import AIMessage

from app.graph import build_graph, make_checkpointer, thread_config
from app.memory import db
from app.nodes.exercise import EXERCISES, _ask, expected_speaker, get_exercise
from app.nodes.exercise_catalogue import BOTH, LOVE_MAPS
from app.prompts import speaker_message
from app.state import new_session_state
from tests.fakes import FakeToolModel

NAMES = {"partner_a": "Harry", "partner_b": "Chandra"}
POSITIVE = ["weekly_checkin", "appreciation", "love_maps"]


@pytest.fixture
def s(tmp_db, tmp_path):
    couple = db.create_couple("couple-a", "hash", "Harry", "Chandra")
    session = db.start_session(couple)
    return {"couple": couple, "session": session, "config": thread_config(session),
            "cp": make_checkpointer(str(tmp_path / "cp.db"))}


def test_positive_exercises_come_first_and_debrief_is_kept():
    assert list(EXERCISES)[:3] == POSITIVE
    assert "conflict_debrief" in EXERCISES


@pytest.mark.parametrize("key", list(EXERCISES))
def test_every_question_formats_cleanly(key):
    steps = get_exercise(key).steps_for(7)
    for i, (_, who, _) in enumerate(steps):
        assert who in ("partner_a", "partner_b", BOTH)
        text = _ask(steps, i, NAMES)
        assert not re.search(r"[{}]", text), text


def test_love_maps_draw_is_stable_within_a_session_and_varies_across_sessions():
    assert LOVE_MAPS.steps_for(3) == LOVE_MAPS.steps_for(3)
    draws = {tuple(q for _, _, q in LOVE_MAPS.steps_for(i)) for i in range(1, 8)}
    assert len(draws) > 1
    # Guess then answer, alternating who guesses.
    whos = [w for _, w, _ in LOVE_MAPS.steps_for(3)]
    assert whos == ["partner_a", "partner_b", "partner_b", "partner_a"] * 2


@pytest.mark.parametrize("key", POSITIVE)
def test_positive_exercise_runs_end_to_end(s, key):
    model = FakeToolModel(responses=[AIMessage(content="Lovely to hear, both of you.")])
    graph = build_graph(model, s["cp"])
    start = {**new_session_state(s["couple"], s["session"], NAMES),
             "messages": [speaker_message("Let's start.", "partner_a", NAMES)],
             "speaker": "partner_a", "active_exercise": key, "exercise_step": -1}
    state = graph.invoke(start, s["config"])
    steps = get_exercise(key).steps_for(s["session"])
    assert f"There are {len(steps)} short questions" in state["messages"][-1].content

    for i in range(len(steps)):
        who = expected_speaker(state) or "partner_a"
        assert who == (steps[i][1] if steps[i][1] != BOTH else "partner_a")
        state = graph.invoke({"messages": [speaker_message(f"answer {i}", who, NAMES)],
                              "speaker": who}, s["config"])

    assert len(model.calls) == 1  # questions are code; one call for the reflection
    assert state["messages"][-1].content == "Lovely to hear, both of you."
    (record,) = db.list_exercise_records(s["couple"])
    assert record["exercise_key"] == key
    assert len(json.loads(record["data_json"])) == len({(k, w) for k, w, _ in steps})
    assert state["active_exercise"] is None
