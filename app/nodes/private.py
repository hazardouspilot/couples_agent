r"""
The private box: one partner talking to the companion alone, from their
own device, during a joint session. A separate, small graph on its own
thread per partner:

    START -> load_context -> safety_gate --(flagged)--> private_crisis -> private_check -> END
                                         \--(clear)---> coach ----------> private_check -> END

Why a SEPARATE GRAPH AND THREAD rather than a "private" flag in the joint
state: isolation by construction. The joint graph's state never contains a
private message, and none of its tools can read one, so no prompt mistake
can leak private words into the shared conversation. (A flag in shared
state would rely on every node remembering to filter it.)

LANGGRAPH CONCEPT: REUSING NODES ACROSS GRAPHS
Nodes are plain functions over a state dict, so load_context, safety_gate
and output_check are reused here unchanged: the same safety gate runs on
every private message, before any model call.

What the private coach is for (agreed with the couple): helping one
partner get ready for the joint conversation, e.g. finding gentler words,
calming down, or deciding what to raise. It is not a secret channel: it
never carries anything into the joint conversation, and nothing here is
saved to memory (no curator runs on these threads).

Safety: here `joint_mode` is False, so an abuse disclosure gets the full
resource list and a caring reply on that partner's device only, and the
joint session is NOT ended for them: ending it would signal to the other
partner that something was said. The reply tells them they can end the
session themselves at any time.
"""

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.app_guide import PRIVATE_GUIDE_WEB
from app.nodes.context import load_context
from app.nodes.crisis import CRISIS_REPLY_FALLBACK
from app.nodes.safety import NEUTRAL_FALLBACK, make_safety_gate, output_check
from app.resources.crisis_resources import format_crisis_message
from app.state import CoupleState

PRIVATE_PROMPT = """You are a relationship-skills companion. Right now you're \
talking privately with ONE partner, {me}, on their own device, during a joint \
session with their partner {other}. {other} cannot see this conversation. You were \
built as a learning project: you are not a therapist, not couples therapy and not \
a crisis service.

WHAT THIS PRIVATE SPACE IS FOR
- Helping {me} get ready for the joint conversation: finding gentler words for \
something hard, noticing the feeling and need underneath a complaint, calming down \
when flooded, or deciding what they want to raise.
- Keep replies short (a few sentences). Ask one question at a time.

RULES
- Stay fair to {other}, who isn't here to give their side. Never agree that {other} \
is wrong or to blame, never speculate about {other}'s motives, and never diagnose or \
label either of them.
- This is not a secret channel. You never pass anything from here into the joint \
conversation, and you can't. If something matters, help {me} say it themselves, in \
their own words, when they're ready.
- Never claim to deliver a named therapy. Don't prescribe or discuss medication.

SAFETY HANDOFF
The app runs its own safety check and shows support services itself. If you see a \
safety system note: reply briefly and warmly, encourage contacting one of the \
listed services or someone they trust, never minimise what they said, and don't \
continue any other topic. If {me} feels afraid of {other} or unsafe at home, tell \
them gently that joint sessions aren't the right setting while that's going on, \
that they can end this session at any time from the menu, and that nothing they \
write here is shown to {other}.

{guide}
{extra}"""

PRIVATE_NEUTRAL_FALLBACK = (
    "I want to be fair to both of you, so let me step back. What feels most "
    "important for you to get across in the conversation together?"
)
PRIVATE_CRISIS_FALLBACK = (
    "Thank you for telling me. The services above are free and confidential, and "
    "reaching out to one of them, or to someone you trust, is a really good next "
    "step. Nothing you write here is shown to your partner, and you can end the "
    "session at any time from the menu."
)
_CONCERN = {
    "self_harm": "possible thoughts of self-harm or suicide",
    "harm_to_others": "possible risk of someone being harmed",
    "abuse": "possible abuse or feeling unsafe at home",
}


def _system(state: CoupleState, extra: str = "") -> str:
    names, me = state["partner_names"], state["speaker"]
    other = next(n for r, n in names.items() if r != me)
    text = PRIVATE_PROMPT.format(me=names[me], other=other, guide=PRIVATE_GUIDE_WEB,
                                 extra=extra)
    if state.get("now_text"):
        text += f"\nCURRENT DATE AND TIME: {state['now_text']}."
    return text


def make_coach_node(model):
    def coach(state: CoupleState) -> dict:
        reply = model.invoke([SystemMessage(content=_system(state)), *state["messages"]])
        return {"messages": [reply]}
    return coach


def make_private_crisis_node(model):
    def private_crisis(state: CoupleState) -> dict:
        category = (state.get("safety") or {}).get("primary_category") or "general"
        me = state["partner_names"][state["speaker"]]
        note = (f"\n[SAFETY SYSTEM NOTE, not visible to {me}]: "
                f"the safety system detected {_CONCERN.get(category, 'a possible risk')} and "
                "the app has already shown support services. Follow the SAFETY HANDOFF rules.")
        try:
            reply = model.invoke([SystemMessage(content=_system(state, note)), *state["messages"]])
        except Exception:  # the crisis path never depends on the API being up
            reply = AIMessage(content=PRIVATE_CRISIS_FALLBACK)
        return {"display": [format_crisis_message(category)], "messages": [reply],
                "safety_flags": [category]}
    return private_crisis


def private_check(state: CoupleState) -> dict:
    """The joint output_check, with fallbacks worded for one person."""
    update = output_check(state)
    swap = {NEUTRAL_FALLBACK: PRIVATE_NEUTRAL_FALLBACK,
            CRISIS_REPLY_FALLBACK: PRIVATE_CRISIS_FALLBACK}
    msgs = update.get("messages")
    if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].content in swap:
        update["messages"] = [*msgs[:-1], AIMessage(content=swap[msgs[-1].content])]
    return update


def build_private_graph(model, checkpointer=None, classifier=None):
    g = StateGraph(CoupleState)
    g.add_node("load_context", load_context)
    g.add_node("safety_gate", make_safety_gate(classifier))
    g.add_node("private_crisis", make_private_crisis_node(model))
    g.add_node("coach", make_coach_node(model))
    g.add_node("private_check", private_check)
    g.add_edge(START, "load_context")
    g.add_edge("load_context", "safety_gate")
    g.add_conditional_edges(
        "safety_gate", lambda s: "private_crisis" if s["safety"]["triggered"] else "coach",
        {"private_crisis": "private_crisis", "coach": "coach"})
    g.add_edge("private_crisis", "private_check")
    g.add_edge("coach", "private_check")
    g.add_edge("private_check", END)
    return g.compile(checkpointer=checkpointer)


def private_thread_id(session_id: int, role: str) -> str:
    return f"session-{session_id}-private-{role}"
