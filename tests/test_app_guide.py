"""Tests for app/app_guide.py: the prompt's HOW THIS APP WORKS section must
match what the app really shows and does, so these check it against the
code it describes rather than against fixed text."""

from pathlib import Path

from app import app_guide
from app.curator import UPDATABLE_TYPES
from app.nodes.exercise import EXERCISES
from app.prompts import build_system_prompt

NAMES = {"partner_a": "Harry", "partner_b": "Chandra"}
INDEX_HTML = (Path(__file__).parent.parent / "app/web/static/index.html").read_text()


def test_every_label_the_guide_names_is_on_screen():
    labels = [app_guide.BTN_END, app_guide.BTN_MEMORY, app_guide.BTN_SUPPORT,
              app_guide.BTN_STOP, app_guide.BTN_LOGOUT, app_guide.TAB_TOGETHER,
              app_guide.TAB_PRIVATE]
    html = INDEX_HTML.replace("&#9776;", "\u2630")
    missing = [label for label in labels if label not in html]
    assert not missing, f"index.html no longer shows {missing}: update app_guide.py"
    assert "\u2630" in html  # the menu button the guide points to


def test_web_guide_names_every_exercise_in_the_catalogue():
    guide = app_guide.web_guide()
    for exercise in EXERCISES.values():
        assert exercise.label in guide


def test_guide_lists_exactly_the_documents_the_curator_can_update():
    # If the curator gains or loses a document type, this sentence is wrong.
    assert set(UPDATABLE_TYPES) == {"shared_goals", "agreements", "conflict_patterns",
                                    "appreciations"}
    for guide in (app_guide.web_guide(), app_guide.CLI_GUIDE):
        assert "goals, agreements" in guide and "patterns" in guide
        assert "appreciations" in guide


def test_web_prompt_explains_saving_and_how_to_end():
    prompt = build_system_prompt(NAMES, surface="web")
    assert "HOW THIS APP WORKS (the web app" in prompt
    assert "/quit" not in prompt
    lowered = prompt.lower()
    assert "don't suggest saving" in lowered
    assert f'tap "{app_guide.BTN_END}"' in prompt
    assert "no transcript is kept" in lowered


def test_cli_prompt_is_the_default():
    prompt = build_system_prompt(NAMES)
    assert "HOW THIS APP WORKS (the command-line version" in prompt
    assert "/quit" in prompt
    assert app_guide.BTN_END not in prompt


def test_private_guide_says_nothing_there_is_saved():
    guide = app_guide.PRIVATE_GUIDE_WEB
    assert "Nothing here is ever saved" in guide and app_guide.TAB_PRIVATE in guide
