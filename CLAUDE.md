# invest_sim

A simulator for retirement withdrawal strategies. We test withdrawal rules against
real and synthetic investment return data under a variety of assumptions, and
(eventually) optimize the rules. The overarching objective is to **maximize the
net present value of utility** of consumption, accounting for impatience,
mortality, and the changing ability to enjoy consumption with age.

## Working principles

- **Keep it simple, stupid (KISS).** Prefer the most direct implementation that
  works. Add structure only when a concrete need appears, not in anticipation.
- **Fail fast.** Validate inputs at the boundary and raise immediately on bad
  state. No silent fallbacks, no defensive guessing, no swallowing errors.
- **No backward compatibility.** When we change a design, we change it cleanly.
  Do not keep deprecated paths, shims, or compatibility flags. Delete the old
  thing and update the callers.

## Architecture

The design separates concerns so each piece can be swapped independently:

```
returns data (real or synthetic)
        |
   advance_one_step   <- the fundamental engine: one period forward
        |
   withdrawal rule    <- how much to take out this period
        |
   allocation rule    <- how the withdrawal is split across assets
        |
   rebalance rule     <- optional reshaping of the portfolio after returns
        |
   utility (CRRA x survival x discount x age-weight)
        |
   Monte Carlo / optimizer
```

- `State` holds the mutable per-period state: period index, ages, per-asset
  investment values, and last withdrawal.
- `advance_one_step` is the core engine. It applies a withdrawal rule, an
  allocation rule, returns, and an optional rebalance rule, returning the new
  state plus an info record for that period.
- Rules are plain functions (or small callables) so they compose freely.
- Utility, mortality, and optimization are layers on top of the engine, not
  baked into it.

## Conventions

- All money/return math uses numpy arrays; one element per asset.
- Returns are fractional (0.07 = +7%).
- Default period is one year, but the engine is period-agnostic.

## Layout

- `invest_sim/` — the package (engine, rules, utility, mortality).
- `tests/` — pytest tests.
