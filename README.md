# cache-aware-model-routing

A cost simulator showing why a cheaper model does not imply a cheaper turn.

Model routing looks like a free cost lever: score each incoming prompt for
difficulty and send the easy ones to a cheaper model. The catch is prompt
caching. Providers bill cache-hit input tokens at ~10% of the base rate, but
the cache belongs to one model — switch models mid-session and the new model
must cold-prefill the entire transcript at full price. With a 60,000-token
history and a 200-token instruction, staying on a $5/M model with a warm
cache costs $0.031 while switching to a $1/M model costs $0.060: the model
with 5x cheaper tokens produces a bill roughly 2x larger.

This project turns that arithmetic into runnable code: the closed-form
break-even condition, the worked example, and a full synthetic agent session
comparing three routing policies (always-strong, naive per-prompt routing,
and cache-aware routing that only switches where the session's cache is
already broken — e.g. right after a compaction — or where the turn genuinely
wins).

## The math

With history `H`, new tokens `N`, strong-model input price `Ps`, and cheap
input price `Pc`:

- Staying warm costs `0.1 * Ps * H + Ps * N`
- Switching costs `Pc * (H + N)` (nothing is warm on the new model)

Equating gives the break-even ratio `H/N = (Ps - Pc) / (Pc - 0.1 * Ps)` — for
the $5/M vs $1/M pair modeled here that is **8**: switching pays only while
the history is under 8x the new input. A separate output-side break-even
computes how many output tokens the cheap model must produce (at its lower
output rate) to claw back the cold-prefill penalty (~1,450 tokens in the
worked example).

## Code map

| File | Responsibility |
|---|---|
| `pricing.py` | Model price table and per-turn input/output cost primitives, including the 10% cached-input rate |
| `breakeven.py` | Closed-form break-even conditions: history/input ratio and output-token threshold |
| `session.py` | Session model: turns, history growth, compaction, and per-model prompt-cache state; synthetic agent-session generator |
| `router.py` | The three routing policies (`AlwaysStrong`, `NaivePerPromptRouter`, `CacheAwareRouter`) |
| `main.py` | Entry point: runs the worked example, the break-even tables, and the policy comparison |

`main.py` drives everything: it builds turns with `session.py`, hands them to
each policy in `router.py`, which prices every turn through `pricing.py` and
consults `breakeven.py` for switch decisions.

## Architecture

```mermaid
flowchart TD
    A[Incoming turn] --> B{Hard prompt?}
    B -- yes --> S[Strong model<br/>warm cache]
    B -- no --> C{Cache already broken?<br/>compaction / reset}
    C -- yes --> H[Cheap model<br/>switch is free]
    C -- no --> D{History / new input<br/>&lt; break-even ratio?}
    D -- yes --> H
    D -- no --> E{Expected output ><br/>output break-even?}
    E -- yes --> H
    E -- no --> S
    S --> F[Bill: 0.1·Ps·H + Ps·N]
    H --> G[Bill: Pc·(H+N) if cold]
```

## Run

```bash
python main.py
```

No dependencies beyond the Python 3.10+ standard library.

Expected highlights: the worked example prints $0.031 (stay) vs $0.060
(switch); the break-even table flips from "switch" to "stay" at 1,600 tokens
of history for a 200-token instruction; and in the 30-turn session the naive
per-prompt router costs ~16% MORE than never routing at all, while the
cache-aware policy only wins once compactions give it free switch points.
