"""How much do the results depend on the assumption D_gel ~ sigma_gel?

The salt diffusivity is set to D_gel = D_ref (sigma_gel/sigma_ref)^alpha. alpha = 1 is the main assumption,
alpha = 0 keeps D at its liquid value (same as scripts/ohmic_only.py). For each alpha the conductivity sigma90
that keeps 90 % of the electrolyte-unlimited 1C capacity is found (2 mAh/cm2, 20 um gel, gel also in the cathode).

python scripts/d_exponent.py -> results/d_exponent.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afree import Params, run_cc  # noqa: E402

ALPHAS = [0.0, 0.5, 1.0, 1.5]
SIGMAS = np.logspace(-5.5, -2.5, 13)  # S/cm


def one(args):
    alpha, s_cm = args
    r = run_cc(Params(sigma_gel=s_cm * 100, alpha_D=alpha), 1.0)
    return alpha, float(s_cm), float(r.retention), r.stop_reason


def sigma90(sig, rel):
    k = np.where(rel >= 0.9)[0][0]
    return float(10 ** np.interp(0.9, [rel[k - 1], rel[k]], np.log10([sig[k - 1], sig[k]])))


if __name__ == "__main__":
    ref = run_cc(Params(sigma_gel=1.0), 1.0).retention
    with Pool(2) as pool:
        res = pool.map(one, [(a, s) for a in ALPHAS for s in SIGMAS])
    out = dict(reference_retention=float(ref), alphas={})
    for a in ALPHAS:
        rows = [r for r in res if r[0] == a]
        sig = np.array([r[1] for r in rows])
        rel = np.array([r[2] / ref for r in rows])
        out["alphas"][str(a)] = dict(sigma90_S_cm=sigma90(sig, rel),
                                     rows=[dict(sigma_S_cm=r[1], rel=r[2] / ref, stop=r[3]) for r in rows])
    (ROOT / "results" / "d_exponent.json").write_text(json.dumps(out, indent=2))
    print({a: round(v["sigma90_S_cm"] * 1e3, 3) for a, v in out["alphas"].items()}, "mS/cm")
