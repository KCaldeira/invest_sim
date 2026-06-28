"""CLI entry point.

    python -m invest_sim configs/couple_constant_fraction.json

Loads the config, optimizes the constant withdrawal fraction (or evaluates the
configured one if optimization is disabled), and prints a summary.
"""

import sys

from invest_sim import config as cfg
from invest_sim import optimize


def _print_consumption_summary(result: dict, initial_total: float):
    print(f"\n  {'year':>4}  {'p10':>14}  {'p50 (median)':>14}  {'p90':>14}")
    n = result["n_years"]
    for t in range(n):
        # Print first 5 years, then every 5th, to keep output readable.
        if t < 5 or t % 5 == 0 or t == n - 1:
            print(
                f"  {t:>4}  {result['consumption_p10'][t]:>14,.0f}  "
                f"{result['consumption_p50'][t]:>14,.0f}  "
                f"{result['consumption_p90'][t]:>14,.0f}"
            )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m invest_sim <config.json>", file=sys.stderr)
        return 2

    config = cfg.load_config(argv[0])
    initial_total = float(cfg.initial_investments(config).sum())

    if config["optimization"].get("enabled", False):
        result = optimize.optimize_fraction(config)
        print(f"config: {argv[0]}")
        print(f"paths: {result['n_paths']}   years: {result['n_years']}   "
              f"initial assets: {initial_total:,.0f}")
        print(f"\noptimal constant withdrawal fraction: {result['fraction']:.4%}")
        print(f"expected NPV of utility:               {result['expected_utility']:.6f}")
        print(f"first-year withdrawal at optimum:      "
              f"{result['fraction'] * initial_total:,.0f}")
        _print_consumption_summary(result, initial_total)
    else:
        fraction = config["strategy"]["params"]["fraction"]
        result = optimize.evaluate_fraction(config, fraction)
        print(f"config: {argv[0]}")
        print(f"paths: {result['n_paths']}   years: {result['n_years']}")
        print(f"\nfraction: {result['fraction']:.4%}")
        print(f"expected NPV of utility: {result['expected_utility']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
