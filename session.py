"""Session model: turns, history growth, and per-model prompt-cache state.

A session is a sequence of turns. Each turn appends its input and output
to the shared conversation history. Every model keeps its own prompt
cache: the cache is warm for a model only if that model processed the
current prefix on the previous request. Switching models — or compacting
the context — invalidates the warm prefix.
"""

import random
from dataclasses import dataclass, field

from pricing import ModelPrice, turn_input_cost, turn_output_cost


@dataclass
class Turn:
    """One user/agent turn in a session."""

    new_input_tokens: int
    output_tokens: int
    hard: bool               # does this turn need the strong model's quality?
    compaction: bool = False  # context was compacted/reset just before this turn


@dataclass
class TurnRecord:
    """Cost accounting for one executed turn."""

    index: int
    model: str
    history_tokens: int
    new_input_tokens: int
    output_tokens: int
    cache_warm: bool
    input_cost: float
    output_cost: float

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost


@dataclass
class SessionState:
    """Mutable state threaded through a session run."""

    history_tokens: int = 0
    warm_model: str | None = None  # model whose cache matches the prefix
    records: list = field(default_factory=list)

    def execute_turn(self, index: int, model: ModelPrice, turn: Turn) -> TurnRecord:
        if turn.compaction:
            # Compaction rewrites the prefix: every model's cache is cold,
            # and the transcript shrinks to a summary.
            self.history_tokens = max(self.history_tokens // 4, 0)
            self.warm_model = None

        warm = self.warm_model == model.name
        rec = TurnRecord(
            index=index,
            model=model.name,
            history_tokens=self.history_tokens,
            new_input_tokens=turn.new_input_tokens,
            output_tokens=turn.output_tokens,
            cache_warm=warm,
            input_cost=turn_input_cost(model, self.history_tokens,
                                       turn.new_input_tokens, warm),
            output_cost=turn_output_cost(model, turn.output_tokens),
        )
        self.records.append(rec)
        # The transcript grows by this turn's input and output, and the
        # serving model's cache now covers the new prefix.
        self.history_tokens += turn.new_input_tokens + turn.output_tokens
        self.warm_model = model.name
        return rec

    @property
    def total_cost(self) -> float:
        return sum(r.total_cost for r in self.records)


def synthetic_agent_session(num_turns: int = 30,
                            system_prompt_tokens: int = 6_000,
                            trivial_fraction: float = 0.7,
                            compaction_every: int = 0,
                            seed: int = 7) -> list[Turn]:
    """Generate a plausible agent session.

    Most turns are small control-flow steps (run a test, read a result);
    a minority are hard reasoning or long-output turns. The first turn
    carries the system prompt and tool schemas.
    """
    rng = random.Random(seed)
    turns: list[Turn] = []
    for i in range(num_turns):
        trivial = rng.random() < trivial_fraction
        if i == 0:
            turns.append(Turn(new_input_tokens=system_prompt_tokens,
                              output_tokens=400, hard=True))
            continue
        if trivial:
            turn = Turn(new_input_tokens=rng.randint(100, 400),
                        output_tokens=rng.randint(50, 400), hard=False)
        else:
            turn = Turn(new_input_tokens=rng.randint(300, 1_200),
                        output_tokens=rng.randint(1_500, 6_000), hard=True)
        if compaction_every and i % compaction_every == 0:
            turn.compaction = True
        turns.append(turn)
    return turns
