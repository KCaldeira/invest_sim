# invest_sim

Simulate retirement withdrawal strategies against real and synthetic investment
return data, and (eventually) optimize them. The objective is to maximize the
net present value of utility of consumption, accounting for impatience,
mortality, and the changing ability to enjoy consumption with age.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

## Layout

- `invest_sim/`
  - `state.py` — the per-period `State` (period, ages, investments, last withdrawal).
  - `engine.py` — `advance_one_step` (the core engine) and `simulate_path`.
  - `withdrawal.py` — withdrawal rules (`fixed`, `fixed_fraction`, `declining`).
  - `allocation.py` — how a withdrawal is split across assets (`proportional`).
  - `mortality.py` — Gompertz hazard / survival curves.
  - `utility.py` — CRRA utility and the NPV-of-utility objective.
  - `config.py` — load/validate a JSON config (fail-fast).
  - `returns.py` — Monte Carlo return-path generation (`lognormal_iid`).
  - `objective.py` — config + fraction → expected NPV of utility (couple objective).
  - `optimize.py` — choose the withdrawal fraction maximizing expected utility.
  - `__main__.py` — CLI: `python -m invest_sim <config.json>`.
- `configs/` — sample JSON configurations.
- `tests/` — pytest tests.
- `examples/run_basic.py` — a minimal hand-wired run.

## Config-driven runs

Everything for a scenario lives in a JSON file (no hard-coded numbers). Run:

```bash
.venv/bin/python -m invest_sim configs/couple_constant_fraction.json
```

The sample models a couple (male 70, female 65), a single risky asset with annual
log-return Normal(0.07, 0.18), Gompertz mortality by sex, CRRA utility
(`eta=1.5`, `rho=0`), and a constant-fraction-of-wealth withdrawal rule whose
fraction is optimized to maximize the expected NPV of utility. The household
objective sums the living people's utilities (each enjoys the full withdrawal
while alive). See `configs/couple_constant_fraction.json` for the schema.

## Quick example

```python
import numpy as np
from invest_sim import State, simulate_path
from invest_sim import withdrawal

state = State(period=0, ages=[70, 68], investments=[6_000_000, 4_000_000])
returns_path = np.tile([0.07, 0.03], (30, 1))   # 30 years, two assets

final, history = simulate_path(
    state, returns_path, withdrawal_rule=withdrawal.fixed(400_000)
)
print(final.total_assets)
```

## Design principles

See `CLAUDE.md`: keep it simple, fail fast, no backward compatibility.
