"""
The exercise catalogue: data, not code. Each exercise is a list of steps
(answer key, who answers, question) that the generic engine in
exercise.py walks one turn at a time, plus a note telling the model how to
write the closing reflection.

Everything here is written in our own words. The ideas come from
relationship research and the two books the couple chose; no questionnaire
items or book text are reproduced (same rule as docs/reference_notes.md):

  weekly_checkin    Gottman's idea of a regular "state of the union" talk and
                    rituals of connection; built around the couple's own
                    Monday date-night habit. Starts with appreciation, so the
                    harder question comes after some goodwill.
  appreciation      Gratitude research (Algoe's "find, remind, bind") and
                    Gottman's fondness and admiration. The receiving step
                    matters: letting appreciation land is part of the skill.
  love_maps         Gottman's love maps: how well each knows the other's
                    current world. Questions rotate per session; no scoring.
  conflict_debrief  The original exercise (see exercise.py), kept for when
                    a disagreement needs looking back on.

Question placeholders: {name} is the person asked, {other} their partner.
Steps for BOTH ("together") get neither.
"""

import random
from dataclasses import dataclass

A, B, BOTH = "partner_a", "partner_b", "together"


@dataclass(frozen=True)
class Exercise:
    key: str
    title: str          # "weekly check-in": used in sentences
    label: str          # menu label
    intro: str          # shown before the first question
    reflection_note: str
    steps: tuple = ()   # fixed steps; empty when build_steps is used
    rotate: bool = False  # True: steps drawn per session (love maps)

    def steps_for(self, session_id: int | None) -> list[tuple[str, str, str]]:
        if not self.rotate:
            return list(self.steps)
        return _love_map_steps(session_id or 0)


def _each(key: str, question: str) -> list[tuple[str, str, str]]:
    """The same question to partner A, then partner B."""
    return [(key, A, question), (key, B, question)]


_REFLECT_COMMON = (
    "Write a short closing reflection (under 120 words). Reflect each partner evenly "
    "and in their own words, without ranking or scoring anything. Don't start a new "
    "topic, and don't ask a question at the end.\n\nANSWERS:\n{answers}"
)

WEEKLY_CHECKIN = Exercise(
    key="weekly_checkin",
    title="weekly check-in",
    label="Weekly check-in",
    intro=("Let's do your weekly check-in: a few questions each, taking turns, starting "
           "with what went well."),
    reflection_note=("The couple has just finished their weekly check-in. Warmly name the "
                     "appreciations they shared, acknowledge the hard parts without trying "
                     "to fix them, and affirm the plan they made together. "
                     + _REFLECT_COMMON),
    steps=(
        *_each("appreciated", "{name}: what's one thing {other} did this week that you "
                              "appreciated?"),
        *_each("high_low", "{name}: what was a high point of your week, and what was hard?"),
        *_each("on_my_mind", "{name}: is there anything about the two of you that's on "
                             "your mind, big or small, that you'd like to mention while "
                             "it's still small? It's fine to say 'nothing this week'."),
        *_each("support", "{name}: what would help you most this coming week, and is "
                          "there something {other} could do?"),
        ("together_plan", BOTH, "Together: what's one thing you'll do this week just for "
                                "the two of you? I'll keep it with your agreements."),
    ),
)

APPRECIATION = Exercise(
    key="appreciation",
    title="appreciation round",
    label="Appreciation round",
    intro=("Let's do an appreciation round. You'll take turns telling each other something "
           "specific, and the other person just lets it land. No need to return the "
           "compliment straight away."),
    reflection_note=("The couple has just finished an appreciation round. Briefly mirror "
                     "what each appreciated in the other, in their own words, and how it "
                     "landed. " + _REFLECT_COMMON),
    steps=(
        ("gave_specific", A, "{name}: tell {other} one specific thing they did recently that "
                             "you appreciated, and what it meant to you."),
        ("received", B, "{name}: take a moment with that. What's it like to hear it?"),
        ("gave_specific", B, "{name}: your turn. One specific thing {other} did recently "
                             "that you appreciated, and what it meant to you."),
        ("received", A, "{name}: take a moment with that. What's it like to hear it?"),
        ("gave_quality", A, "{name}: name a quality in {other} that you admire, and a time "
                            "you saw it."),
        ("received_quality", B, "{name}: how does it feel to be seen that way?"),
        ("gave_quality", B, "{name}: a quality in {other} that you admire, and a time you "
                            "saw it."),
        ("received_quality", A, "{name}: how does it feel to be seen that way?"),
    ),
)

# Love maps: each partner guesses something about the other's world right
# now, then the other says how close it was. Drawn from this pool per session.
LOVE_MAP_POOL = (
    "what's something {other} is looking forward to in the next month?",
    "what's been taking up most of {other}'s headspace lately?",
    "who's someone {other} would love to spend more time with?",
    "what would {other} choose for a perfect free Saturday?",
    "what's a small thing that reliably lifts {other}'s mood?",
    "what's something {other} hopes to do one day that they haven't done yet?",
    "what's worrying {other} a little at the moment, even if it's minor?",
    "what's a recent moment that made {other} proud?",
)
LOVE_MAP_ROUNDS = 2  # per partner

LOVE_MAPS = Exercise(
    key="love_maps",
    title="love maps",
    label="Love maps",
    intro=("Let's play love maps: how well do you know each other's world right now? "
           "Each of you guesses something about the other, then the other says how close "
           "it was and fills in the rest. There's no score."),
    reflection_note=("The couple has just finished a love maps round. Reflect what each "
                     "learned about the other, with warmth and curiosity; near-misses are "
                     "just new things to know. " + _REFLECT_COMMON),
    rotate=True,
)


def _love_map_steps(session_id: int) -> list[tuple[str, str, str]]:
    """A different draw each session, but fixed within one (the engine
    recomputes the steps every turn, so they must not change mid-exercise)."""
    picks = random.Random(session_id).sample(LOVE_MAP_POOL, LOVE_MAP_ROUNDS * 2)
    steps = []
    for i, question in enumerate(picks):
        guesser, other = (A, B) if i % 2 == 0 else (B, A)
        steps.append((f"guess_{i + 1}", guesser, "{name}: " + question))
        steps.append((f"answer_{i + 1}", other,
                      "{name}: how close was {other}? Tell them anything they didn't know."))
    return steps
