# Cache-aware model routing

A cost simulator showing why a cheaper model does not imply a cheaper turn.

A warm prompt cache can outweigh a lower per-token price. In this simulation,
reading cached history costs 10% of the model’s base input rate. A switch
to a model with a cold cache requires processing the entire history again.
With 60,000 history tokens and 200 new tokens, staying on the USD 5 per
million model costs USD 0.031. Switching to the USD 1 per million model
costs about USD 0.060.

This project turns that arithmetic into runnable code: the closed-form
break-even condition, the worked example, and a full synthetic agent session
comparing three routing policies (always-strong, naive per-prompt routing,
and cache-aware routing that only switches where the session's cache is
already broken — e.g. right after a compaction — or where the turn genuinely
wins).

## Input cost and break-even point

Let $`H`$ and $`N`$ count history and new tokens, respectively. The two
input rates $`P_s`$ and $`P_c`$ are in dollars per million tokens.
The costs below are in dollars.

```math
C_{\mathrm{stay}}=\frac{P_s(0.1H+N)}{10^6},\qquad C_{\mathrm{switch}}=\frac{P_c(H+N)}{10^6}
```

If the cheaper model’s cold input rate exceeds the strong model’s cached
rate, the two input costs are equal when

```math
\frac{H}{N}=\frac{P_s-P_c}{P_c-0.1P_s}
```

For the example rates, the ratio is **8**. Switching saves on input when
the history is shorter than eight times the new input. If the cheaper
model’s cold rate is at or below the cached rate, the function returns
infinity because there is no finite crossover.

A separate output calculation finds how many cheaper output tokens would
offset the cold-prefill penalty (about 1,450 in the worked example).

## Code map

| File | Responsibility |
|---|---|
| [`pricing.py`](pricing.py) | Model price table and per-turn input/output cost primitives, including the 10% cached-input rate |
| [`breakeven.py`](breakeven.py) | Closed-form break-even conditions: history/input ratio and output-token threshold |
| [`session.py`](session.py) | Session model: turns, history growth, compaction, and per-model prompt-cache state; synthetic agent-session generator |
| [`router.py`](router.py) | The three routing policies (`AlwaysStrong`, `NaivePerPromptRouter`, `CacheAwareRouter`) |
| [`main.py`](main.py) | Entry point: runs the worked example, the break-even tables, and the policy comparison |

`main.py` drives everything: it builds turns with `session.py`, hands them to
each policy in `router.py`, which prices every turn through `pricing.py` and
consults `breakeven.py` for switch decisions.

## Architecture

![Cache-aware model routing · Architecture and data flow](docs/architecture.svg)

## Run

```bash
python main.py
```

No dependencies beyond the Python 3.10+ standard library.

Expected highlights: the worked example prints USD 0.031 (stay) vs USD 0.060
(switch); the break-even table flips from "switch" to "stay" at 1,600 tokens
of history for a 200-token instruction; and in the 30-turn session the naive
per-prompt router costs ~16% MORE than never routing at all, while the
cache-aware policy only wins once compactions give it free switch points.
