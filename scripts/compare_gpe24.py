"""Model vs. the lab cells GPE24-PIS (7-10.10.2025).

Lab cells: NMC cathode 3x3 cm, about 2.05 mAh/cm2 (18.5 mAh theoretical over 9 cm2), wetted with
100 uL of liquid 3 M LiTFSI/SN, gel in a polyimide separator, lithium on copper, about C/10, 4.3-2.5 V.
First discharge: PIS-4 15.3 mAh (83 %), PIS-2 about 9 mAh (49 %), PIS-1 about 6.8 mAh (37 %).
The gel conductivity of these cells was not measured; gels made the same way on other membranes
gave 0.09-0.63 mS/cm (data in the companion database). The model is run over that range, with the
cathode pores filled either by the same gel (pessimistic) or by a liquid (optimistic).

python scripts/compare_gpe24.py -> results/compare_gpe24.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afree import Params, run_cc  # noqa: E402

LOADING = 18.48 / 9.0          # mAh/cm2, from the lab sheet (theoretical capacity / cathode area)
C_RATE = 0.1
L_GEL = 40e-6                  # m, gelled PIS was 37-46 um thick in GPE21
LAB = {"PIS-4": 15.3 / 18.48, "PIS-2": 9.0 / 18.48, "PIS-1": 6.8 / 18.48}

base = Params(areal_capacity_mAh_cm2=LOADING, L_gel=L_GEL, V_min=2.5)
ref = run_cc(base.with_(sigma_gel=1.0), C_RATE).retention
rows = []
# 3.4e-5 S/cm: what the whole cell resistance (Re(Z) = 13 ohm over 9 cm2) would mean if it were all gel
# 1e-5 and 2e-5: below every gel measured in autumn, to find where the model starts to lose capacity
for s_cm in [1e-5, 2e-5, 3.4e-5, 0.9e-4, 2e-4, 5e-4, 6.3e-4]:
    for in_cat in (True, False):
        r = run_cc(base.with_(sigma_gel=s_cm * 100, gel_in_cathode=in_cat), C_RATE)
        rows.append(dict(sigma_S_cm=s_cm, gel_in_cathode=in_cat,
                         rel_to_unlimited=float(r.retention / ref), stop=r.stop_reason))
out = dict(loading_mAh_cm2=LOADING, c_rate=C_RATE, L_gel_um=L_GEL * 1e6, lab_first_discharge=LAB, model=rows)
(ROOT / "results" / "compare_gpe24.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
