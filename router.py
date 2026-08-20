"""Routing policies over a session.

Three policies are compared:

- AlwaysStrong: every turn goes to the strong model. The cache stays warm
  for the whole session.
- NaivePerPromptRouter: scores each prompt in isolation and sends easy
  ones to the cheap model. This is the textbook router — and it ignores
  that a mid-session switch cold-prefills the entire transcript.
- CacheAwareRouter: only switches when the switch is actually cheaper for
  the whole turn: at compaction points (the cache is already invalid, so
  the switch is free), when the history/new-input ratio is under the
  closed-form break-even, or when the expected output is large enough to
  claw back the cold-prefill penalty.
"""

from pricing import ModelPrice
from session import SessionState, Turn
from breakeven import switch_breakeven_ratio, output_breakeven_tokens


class Policy:
    name = "base"

    def __init__(self, strong: ModelPrice, cheap: ModelPrice):
        self.strong = strong
        self.cheap = cheap

    def choose(self, state: SessionState, turn: Turn) -> ModelPrice:
        raise NotImplementedError

    def run(self, turns: list[Turn]) -> SessionState:
        state = SessionState()
        for i, turn in enumerate(turns):
            model = self.choose(state, turn)
            state.execute_turn(i, model, turn)
        return state


class AlwaysStrong(Policy):
    name = "always-strong"

    def choose(self, state: SessionState, turn: Turn) -> ModelPrice:
        return self.strong


class NaivePerPromptRouter(Policy):
    """Routes on prompt difficulty alone, blind to cache state."""

    name = "naive-per-prompt"

    def choose(self, state: SessionState, turn: Turn) -> ModelPrice:
        return self.strong if turn.hard else self.cheap


class CacheAwareRouter(Policy):
    """Routes easy turns to the cheap model only when the whole turn wins."""

    name = "cache-aware"

    def choose(self, state: SessionState, turn: Turn) -> ModelPrice:
        if turn.hard:
            return self.strong

        # A compaction invalidates every cache: switching is free, take it.
        if turn.compaction or state.warm_model is None:
            return self.cheap

        # Already on the cheap model with a warm cache: stay.
        if state.warm_model == self.cheap.name:
            return self.cheap

        history = state.history_tokens
        new = max(turn.new_input_tokens, 1)

        # Short-session regime: history small relative to the new input.
        if history / new <= switch_breakeven_ratio(self.strong, self.cheap):
            return self.cheap

        # Long-output regime: output savings can cover the prefill penalty.
        needed = output_breakeven_tokens(self.strong, self.cheap, history, new)
        if turn.output_tokens > needed:
            return self.cheap

        return self.strong
