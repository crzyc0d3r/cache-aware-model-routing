"""Model pricing tables and per-turn cost primitives.

Prices are expressed in dollars per million tokens. Cached input tokens
(prompt-cache hits) are billed at a fraction of the base input rate
(10% for the providers modeled here).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    """Pricing for a single model."""

    name: str
    input_per_mtok: float   # $ per 1M input tokens (cold / uncached)
    output_per_mtok: float  # $ per 1M output tokens
    cached_input_fraction: float = 0.10  # cache-hit tokens billed at this fraction

    @property
    def cached_input_per_mtok(self) -> float:
        return self.input_per_mtok * self.cached_input_fraction


# Representative frontier / fast-tier pricing.
OPUS_5 = ModelPrice(name="opus-5", input_per_mtok=5.00, output_per_mtok=25.00)
HAIKU_4_5 = ModelPrice(name="haiku-4.5", input_per_mtok=1.00, output_per_mtok=5.00)


def turn_input_cost(model: ModelPrice, history_tokens: int, new_tokens: int,
                    cache_warm: bool) -> float:
    """Input cost of one turn.

    If the model's prompt cache is warm for this conversation prefix, the
    history is billed at the cached rate and only the new tokens are billed
    cold. If the cache is cold (first turn on this model, or the prefix
    changed), the entire transcript is billed at the full input rate.
    """
    if cache_warm:
        return (history_tokens * model.cached_input_per_mtok
                + new_tokens * model.input_per_mtok) / 1_000_000
    return (history_tokens + new_tokens) * model.input_per_mtok / 1_000_000


def turn_output_cost(model: ModelPrice, output_tokens: int) -> float:
    """Output cost of one turn."""
    return output_tokens * model.output_per_mtok / 1_000_000
