"""
Compare camera setups and strategies on the same simulated shots.

    python -m rebounder.evaluate                    # all setups, 100 shots each
    python -m rebounder.evaluate --shots 20 --setup station+robot
"""

import argparse
from collections import Counter
from functools import partial
from multiprocessing import Pool

import numpy as np

from .config import load_config
from .sim import SETUPS, run_shot


def summarise(results) -> dict:
    n = Counter(r.outcome for r in results)
    took = [r.t_done - r.t_loose for r in results if r.outcome == "collected"]
    err = {h: [e for r in results for hz, e in r.errors if hz == h] for h in (0.5, 1.0)}
    return {
        "collected": n["collected"], "left": n["left"], "player": n["player"], "missed": n["missed"],
        "median_s": float(np.median(took)) if took else float("nan"),
        "p90_s": float(np.percentile(took, 90)) if took else float("nan"),
        "bumped": sum(r.bumps > 0 for r in results),
        "err_0.5s": float(np.median(err[0.5])) if err[0.5] else float("nan"),
        "err_1.0s": float(np.median(err[1.0])) if err[1.0] else float("nan"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--setup", choices=list(SETUPS))
    ap.add_argument("--home", type=float, nargs=2, default=(3.2, 3.0), help="robot waiting spot x y")
    ap.add_argument("--barrier", action="store_true", help="wall or fence around the area")
    ap.add_argument("--config", help="YAML with values that differ from config.py")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cases = [(a.setup, True)] if a.setup else \
        [("robot", False), ("station+robot", False)] + [(s, True) for s in SETUPS]
    cols = None
    seeds = range(a.first_seed, a.first_seed + a.shots)
    with Pool() as pool:
        for setup, predictive in cases:
            f = partial(run_shot, setup=setup, predictive=predictive, home=tuple(a.home),
                        barrier=a.barrier, cfg=cfg)
            s = summarise(pool.map(f, seeds, chunksize=4))
            if cols is None:
                cols = list(s)
                print(f"{'cameras':17}{'strategy':10}" + "".join(f"{c:>10}" for c in cols))
            print(f"{setup:17}{'predict' if predictive else 'wait':10}"
                  + "".join(f"{s[c]:>10.2f}" if isinstance(s[c], float) else f"{s[c]:>10}"
                            for c in cols), flush=True)


if __name__ == "__main__":
    main()
