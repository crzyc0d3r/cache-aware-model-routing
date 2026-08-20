"""Closed-form break-even analysis for mid-session model switching.

Let H be the history tokens already in the conversation, N the new tokens
this turn, Ps the strong model's input price, and Pc the cheap model's
input price. With a warm cache, staying on the strong model costs

    stay   = 0.1 * Ps * H + Ps * N

while switching to the cheap model forces a cold prefill of everything:

    switch = Pc * (H + N)

Setting them equal and solving for H/N gives the history-to-input ratio
at which switching stops paying:

    H/N = (Ps - Pc) / (Pc - 0.1 * Ps)

The numerator is the savings per new token from using the cheap model;
the denominator is the loss per history token from re-prefilling cold
instead of reading warm.
"""

from pricing import ModelPrice, turn_input_cost


def switch_breakeven_ratio(strong: ModelPrice, cheap: ModelPrice) -> float:
    """Max history/new-input ratio at which switching is still cheaper.

    Returns infinity if the cheap model's cold rate is at or below the
    strong model's cached rate (switching then always wins on input).
    """
    saving_per_new_token = strong.input_per_mtok - cheap.input_per_mtok
    loss_per_history_token = (cheap.input_per_mtok
                              - strong.cached_input_per_mtok)
    if loss_per_history_token <= 0:
        return float("inf")
    return saving_per_new_token / loss_per_history_token


def output_breakeven_tokens(strong: ModelPrice, cheap: ModelPrice,
                            history_tokens: int, new_tokens: int) -> float:
    """Output tokens the cheap model must produce for the turn to break even.

    The switch adds an input-cost penalty (cold prefill of the history);
    the cheap model claws it back through its lower output rate. Returns
    infinity when the cheap model has no output-price advantage.
    """
    stay = turn_input_cost(strong, history_tokens, new_tokens, cache_warm=True)
    switch = turn_input_cost(cheap, history_tokens, new_tokens, cache_warm=False)
    extra_input_cost = switch - stay
    output_saving_per_tok = (strong.output_per_mtok
                             - cheap.output_per_mtok) / 1_000_000
    if output_saving_per_tok <= 0:
        return float("inf")
    if extra_input_cost <= 0:
        return 0.0
    return extra_input_cost / output_saving_per_tok
