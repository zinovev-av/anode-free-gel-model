"""Parameter study: how gel conductivity and gel thickness limit an anode-free NMC811 cell.

python scripts/study.py   ->  results/*.csv  (about 15 min on 2 cores)
"""
from __future__ import annotations

import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afree import Params, run_cc  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)

SIGMA_S_CM = np.logspace(-6, -2, 17)          # gel conductivity, S/cm
L_GEL_UM = np.array([5, 10, 20, 40, 80, 160])  # gel layer between Cu and cathode
RATES = [0.1, 0.2, 0.5, 1.0, 2.0]


def one(job):
    kind, sig, L, rate, extra = job
    p = Params(sigma_gel=sig * 100.0, L_gel=L * 1e-6, **extra)
    mode = "discharge" if kind == "dis" else "charge"
    try:
        r = run_cc(p, rate, mode)
    except Exception as e:  # keep the study going; failures are counted in the summary
        return dict(kind=kind, sigma_S_cm=sig, L_gel_um=L, c_rate=rate, retention=np.nan,
                    stop=f"error: {e}", solver_ok=False, c_wall_min=np.nan, **extra)
    return dict(kind=kind, sigma_S_cm=sig, L_gel_um=L, c_rate=rate, retention=r.retention,
                stop=r.stop_reason, solver_ok=r.solver_ok, c_wall_min=r.c_wall_min,
                **{k: v for k, v in extra.items()})


def main():
    jobs = []
    # 1. discharge map at 1C, base case (gel everywhere, t+ = 0.26)
    jobs += [("dis", s, L, 1.0, {}) for s, L in itertools.product(SIGMA_S_CM, L_GEL_UM)]
    # 2. rate dependence for a 20 um gel layer
    jobs += [("dis", s, 20, c, {}) for s, c in itertools.product(SIGMA_S_CM, RATES) if c != 1.0]
    # 3. scenarios at 1C, 20 um: high transference number; liquid electrolyte in the cathode pores;
    #    thicker cathode (3 mAh/cm2)
    jobs += [("dis", s, 20, 1.0, {"t_plus": 0.6}) for s in SIGMA_S_CM]
    jobs += [("dis", s, 20, 1.0, {"gel_in_cathode": False}) for s in SIGMA_S_CM]
    jobs += [("dis", s, 20, 1.0, {"areal_capacity_mAh_cm2": 3.0}) for s in SIGMA_S_CM]
    jobs += [("dis", s, 20, 1.0, {"areal_capacity_mAh_cm2": 1.0}) for s in SIGMA_S_CM]
    # 4. sensitivity to the kinetic constants (1C, 20 um)
    jobs += [("dis", s, 20, 1.0, {"k_c": 3.4e-7}) for s in SIGMA_S_CM]
    jobs += [("dis", s, 20, 1.0, {"i0_Li": 1.0}) for s in SIGMA_S_CM]
    # 5. charging (Li plating on Cu) at 1C over the map
    jobs += [("chg", s, L, 1.0, {}) for s, L in itertools.product(SIGMA_S_CM, L_GEL_UM)]
    print(f"{len(jobs)} simulations")
    out = []
    with Pool(2) as pool:
        for k, res in enumerate(pool.imap(one, jobs, chunksize=2)):
            out.append(res)
            if k % 25 == 0:
                pd.DataFrame(out).to_csv(RES / "study_partial.csv", index=False)
                print(k, flush=True)
    df = pd.DataFrame(out)
    df.to_csv(RES / "study.csv", index=False)
    print(df.groupby(["kind"]).size())
    print("solver failures:", int((~df.solver_ok).sum()))


if __name__ == "__main__":
    main()
