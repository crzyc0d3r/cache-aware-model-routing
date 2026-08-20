"""Run the three scenarios: the worked example, break-even math, and a
full synthetic agent session comparing routing policies.

Usage:
    python main.py
"""

from pricing import OPUS_5, HAIKU_4_5, turn_input_cost
from breakeven import switch_breakeven_ratio, output_breakeven_tokens
from router import AlwaysStrong, NaivePerPromptRouter, CacheAwareRouter
from session import synthetic_agent_session


def scenario_worked_example() -> None:
    print("=" * 72)
    print("Scenario 1 - the mid-session switch, 60k-token history, 200-token turn")
    print("=" * 72)
    history, new = 60_000, 200

    stay = turn_input_cost(OPUS_5, history, new, cache_warm=True)
    switch = turn_input_cost(HAIKU_4_5, history, new, cache_warm=False)

    print(f"  Stay on {OPUS_5.name:<10} (warm cache) : input cost = ${stay:.3f}")
    print(f"  Switch to {HAIKU_4_5.name:<9} (cold prefill): input cost = ${switch:.3f}")
    ratio = switch / stay
    print(f"  The 5x-cheaper model produced a bill {ratio:.1f}x larger.")
    print()


def scenario_breakeven() -> None:
    print("=" * 72)
    print("Scenario 2 - break-even conditions")
    print("=" * 72)
    r = switch_breakeven_ratio(OPUS_5, HAIKU_4_5)
    print(f"  Switching pays only while history < {r:.0f}x the new input.")
    print(f"  With a 200-token instruction the conversation must be under "
          f"{200 * r:,.0f} tokens.")
    needed = output_breakeven_tokens(OPUS_5, HAIKU_4_5, 60_000, 200)
    print(f"  At 60k history, the cheap model must emit > {needed:,.0f} output "
          f"tokens for the switch to break even on output savings.")
    print()
    print("  History size vs cheaper option for a 200-token easy turn:")
    print(f"  {'history':>10} | {'stay(strong)':>12} | {'switch(cheap)':>13} | winner")
    for h in (0, 500, 1_000, 1_600, 5_000, 20_000, 60_000, 200_000):
        stay = turn_input_cost(OPUS_5, h, 200, cache_warm=True)
        switch = turn_input_cost(HAIKU_4_5, h, 200, cache_warm=False)
        winner = "switch" if switch < stay else "stay"
        print(f"  {h:>10,} | ${stay:>11.4f} | ${switch:>12.4f} | {winner}")
    print()


def scenario_session() -> None:
    print("=" * 72)
    print("Scenario 3 - 30-turn agent session, 70% trivial turns")
    print("=" * 72)
    for compaction_every, label in ((0, "no compaction"),
                                    (10, "compaction every 10 turns")):
        turns = synthetic_agent_session(num_turns=30,
                                        compaction_every=compaction_every)
        print(f"  [{label}]")
        results = []
        for policy_cls in (AlwaysStrong, NaivePerPromptRouter, CacheAwareRouter):
            policy = policy_cls(OPUS_5, HAIKU_4_5)
            state = policy.run(turns)
            switches = sum(1 for a, b in zip(state.records, state.records[1:])
                           if a.model != b.model)
            cold = sum(1 for rec in state.records if not rec.cache_warm)
            results.append((policy.name, state.total_cost, switches, cold))
        base = results[0][1]
        print(f"  {'policy':<18} | {'total cost':>10} | {'vs strong':>9} "
              f"| {'switches':>8} | {'cold prefills':>13}")
        for name, cost, switches, cold in results:
            delta = (cost - base) / base * 100
            print(f"  {name:<18} | ${cost:>9.4f} | {delta:>+8.1f}% "
                  f"| {switches:>8} | {cold:>13}")
        print()


if __name__ == "__main__":
    scenario_worked_example()
    scenario_breakeven()
    scenario_session()
