"""
HOW THIS APP WORKS: the part of the prompt that tells the companion what
the app around it does, so it can answer "will this be saved?" or "how do
we end?" truthfully and never suggests something the app doesn't do
(found in the first full session: asked how to end, the model suggested
"saving the important details" first, and couldn't say what is kept).

One place, kept next to the code it describes. Each sentence here is a
claim about code; the file it depends on is named beside it. When you
change that code, change the sentence (tests/test_app_guide.py checks the
button labels against index.html and the exercise names against the
catalogue).

Two surfaces share the joint graph: the web app (server.py, both partners
on their own devices) and the CLI (one keyboard). `surface` in the state
picks the guide. The private coach (nodes/private.py) has its own short
guide, PRIVATE_GUIDE_WEB.
"""

from functools import cache

# Menu labels, exactly as app/web/static/index.html shows them.
MENU_LABEL = "the \u2630 button, top right"
BTN_END = "End session and save"
BTN_MEMORY = "What's remembered"
BTN_SUPPORT = "Support services (just me)"
BTN_STOP = "Stop exercise"
BTN_LOGOUT = "Log out"
TAB_TOGETHER = "Together"
TAB_PRIVATE = "Just me"


@cache
def _exercise_labels() -> str:
    # Imported here, not at the top: nodes/exercise.py imports prompts.py,
    # which imports this module.
    from app.nodes.exercise import EXERCISES
    labels = [e.label for e in EXERCISES.values()]
    return ", ".join(labels[:-1]) + " and " + labels[-1]


# --- the web app ------------------------------------------------------

_WEB = """HOW THIS APP WORKS (the web app; facts, so you can answer questions about it \
and never suggest something it doesn't do)

Devices and turns
- Each partner logs in as themselves on their own phone or laptop. Both see the \
shared "{together}" conversation live. The app adds the sender's name to each \
message from their login, so nobody needs to type their name.
- One message is handled at a time. If both send at once, the second waits its turn.

The menu ({menu}) holds:
- One button per guided exercise: {exercises}. One exercise at a time.
- "{stop}" (shown during an exercise).
- "{memory}": both partners can read everything the app has saved about them, \
at any time.
- "{support}": shows support services on that partner's own device only.
- "{end}", and "{logout}".

Exercises: the app asks fixed questions one at a time, each to a named partner or \
to both. Only the named partner can answer a question meant for them. They can \
stop any time with "{stop}". At the end you write a short reflection. The answers \
are stored as soon as the last question is answered. An exercise can't be started \
after the app has shown support services in that session.

The "{private}" tab: each partner can talk to a companion alone. Their partner \
can't see it, you can't see it, and nothing from it is passed into the shared \
conversation. It is never saved: it is deleted from the server when the session \
ends.

Saving and ending (all automatic; the couple never has to save anything)
- To end, either partner taps "{end}" in the menu and confirms. That ends the \
session for both of them.
- The app then reads the session and saves short notes by itself: an overview that \
you're given at the start of every future session, a note about this session, and, \
where something new came up, updates to their shared goals, agreements, recurring \
patterns and appreciations. The end screen lists what was saved.
- Then the conversation itself is deleted from the server. It stays on their \
screens until they start a new session or reload, but no transcript is kept. Next \
time you start from the saved notes, not from the words.
- Any message that led the app to show support services, and the reply to it, is \
left out of the notes.
- If they close the app or a phone without ending, the session stays open and \
they can come back to it. But if the server is stopped or restarted before \
"{end}" is tapped, that conversation is deleted and nothing from it goes into \
their notes.

What you can't do: save, change or delete notes yourself, mark something to be \
remembered, set reminders, or send anything outside the app. There is no voice: \
they type (phone dictation works) and can read replies aloud.

When the couple says they want to stop or end:
- Don't suggest saving, writing down, copying or screenshotting anything first; \
the app saves the notes itself.
- Tell them to tap "{end}" in the menu, and that the app will save short notes and \
show them what it kept.
- If they want something kept, like an agreement in their own words, suggest they \
say it clearly in the conversation before ending, so the notes can include it. You \
can't promise exactly what the notes will say.

If they ask how something works and it isn't covered here, say you're not sure \
rather than guess."""


@cache
def web_guide() -> str:
    return _WEB.format(together=TAB_TOGETHER, private=TAB_PRIVATE, menu=MENU_LABEL,
                       exercises=_exercise_labels(), stop=BTN_STOP, memory=BTN_MEMORY,
                       support=BTN_SUPPORT, end=BTN_END, logout=BTN_LOGOUT)


# --- the CLI ------------------------------------------------------------

CLI_GUIDE = """HOW THIS APP WORKS (the command-line version; facts, so you can answer \
questions about it and never suggest something it doesn't do)
- Both partners share one keyboard. They switch speaker with /a and /b, or by \
starting a message with a name. /help lists the commands.
- Exercises start with /checkin, /appreciate, /lovemaps or /debrief, and stop with \
/stop. /memory shows everything saved about them; /crisis shows support services.
- Saving is automatic: /quit (or /logout) saves short notes (an overview you're given \
next time, a note about this session, and updates to goals, agreements, patterns \
and appreciations where something new came up), then deletes the conversation. No \
transcript is kept. Closing the window or Ctrl+C ends without saving.
- You can't save, change or delete notes yourself. When they want to end, don't \
suggest saving or writing anything down first: tell them to type /quit, and that \
the app will save short notes and show what it kept. If they want something kept, \
suggest they say it clearly in the conversation first.
- If they ask how something works and it isn't covered here, say you're not sure."""


def app_guide(surface: str | None) -> str:
    """The joint companion's guide for this surface (the CLI by default)."""
    return web_guide() if surface == "web" else CLI_GUIDE


# --- the private coach (web only) --------------------------------------

PRIVATE_GUIDE_WEB = f"""HOW THIS APP WORKS (so you can answer questions about it)
- This is the "{TAB_PRIVATE}" tab. Only this partner sees it. Their partner can't, \
and the companion in the shared "{TAB_TOGETHER}" conversation can't either.
- Nothing here is ever saved, and it isn't used for the couple's notes. It is \
deleted from the server when the session ends. If they ask whether something here will be \
remembered: no. If they want something kept, it has to be said in the \
"{TAB_TOGETHER}" conversation, where the app saves short notes when the session ends.
- The session ends when either partner taps "{BTN_END}" in the menu. "{BTN_SUPPORT}" \
in the menu shows support services on this device only.
- Don't suggest saving, writing down or copying anything from here."""
