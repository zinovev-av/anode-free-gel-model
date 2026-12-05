"""Control run: keep the salt diffusivity at its liquid value while the conductivity falls,
so that only ohmic and kinetic losses remain (1C, 20 um gel, 2 mAh/cm2).

python scripts/ohmic_only.py -> results/ohmic_only.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afree import Params, run_cc  # noqa: E402

ref = run_cc(Params(sigma_gel=1.0), 1.0).retention
rows = []
for s_cm in np.logspace(-5.5, -3, 11):
    s = s_cm * 100
    p = Params(sigma_gel=s, D_ref=Params().D_ref * Params().sigma_ref / s)  # D_gel = liquid value
    r = run_cc(p, 1.0)
    rows.append(dict(sigma_S_cm=float(s_cm), rel=float(r.retention / ref), stop=r.stop_reason))
sig = np.array([r["sigma_S_cm"] for r in rows]); rel = np.array([r["rel"] for r in rows])
k = np.where(rel >= 0.9)[0][0]
s90 = 10 ** np.interp(0.9, [rel[k - 1], rel[k]], np.log10([sig[k - 1], sig[k]]))
out = dict(rows=rows, sigma90_S_cm=float(s90))
(ROOT / "results" / "ohmic_only.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
