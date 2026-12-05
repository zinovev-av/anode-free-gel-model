"""Numbers for the validation table: solver vs analytical solutions.

python scripts/validate.py -> results/validation.json, figures/fig5_validation.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from afree import Params, Cell, run_cc, ocp_nmc811, F, R  # noqa: E402
from test_model import sphere_flux_analytic  # noqa: E402

out = {}

# 1. particle: constant flux into a sphere
p = Params(N_r=40, N_cat=2, N_gel=2)
cell = Cell(p, x0=0.5)
j, dt = 1e-6, 2.0
c0 = cell.cs[0, -1]
taus, num = [], []
for k in range(1, 1501):
    cell.advance(0.0, np.full(p.N_cat, j), dt)
    if k % 50 == 0:
        taus.append(cell.t * p.Ds / p.Rp ** 2)
        num.append((cell.cs_surface(np.full(p.N_cat, j))[0] - c0) * p.Ds / (j * p.Rp))
ana = sphere_flux_analytic(np.array(taus))
out["sphere_max_rel_err"] = float(np.max(np.abs(np.array(num) / ana - 1)))
# with the production grid (N_r = 10)
p10 = Params(N_r=10, N_cat=2, N_gel=2)
cell = Cell(p10, x0=0.5)
num10 = []
for k in range(1, 1501):
    cell.advance(0.0, np.full(p10.N_cat, j), dt)
    if k % 50 == 0:
        num10.append((cell.cs_surface(np.full(p10.N_cat, j))[0] - c0) * p10.Ds / (j * p10.Rp))
out["sphere_max_rel_err_Nr10"] = float(np.max(np.abs(np.array(num10) / ana - 1)))

# 2. Newman porous-electrode resistance at t = 0
f = F / (R * 298.15)
rows = []
for sg in [0.005, 0.05, 0.5]:
    p = Params(sigma_gel=sg, N_cat=60, N_gel=10, Ds=1e-9)
    cell = Cell(p, x0=0.5)
    I = 0.01
    jj, phi1, ok = cell.solve_current_distribution(I)
    V, _ = cell.voltage(I, jj, phi1)
    R_num = (float(ocp_nmc811(0.5)) - V) / I
    kap = sg * p.eps_c ** 1.5
    sig = p.sigma_s
    cs = 0.5 * p.cs_max
    i0 = p.k_c * np.sqrt(p.c0 * cs * (p.cs_max - cs))
    L = p.L_cat
    nu = L * np.sqrt(p.a_s * i0 * f * (kap + sig) / (kap * sig))
    R_pe = L / (kap + sig) * (1 + (2 + (sig / kap + kap / sig) * np.cosh(nu)) / (nu * np.sinh(nu)))
    R_ana = 1 / (f * p.i0_Li) + p.L_gel / sg + R_pe
    rows.append(dict(sigma_gel_S_cm=sg / 100, R_num_ohm_cm2=R_num * 1e4, R_analytic_ohm_cm2=R_ana * 1e4,
                     rel_err=R_num / R_ana - 1))
out["newman_resistance"] = rows

# 3. Sand time
p = Params(sigma_gel=0.1, L_gel=600e-6, N_gel=300)
i = 40.0
t_s = np.pi * p.D_gel * (p.c0 * F) ** 2 / (4 * (i * (1 - p.t_plus)) ** 2)
cell = Cell(p, x0=0.9)
dt = t_s / 2000
tw, cw = [], []
while cell.t < 1.5 * t_s:
    jj, phi1, ok = cell.solve_current_distribution(-i)
    V, c_wall = cell.voltage(-i, jj, phi1)
    tw.append(cell.t); cw.append(c_wall)
    if c_wall <= 0:
        break
    cell.advance(-i, jj, dt)
# linear interpolation of the zero crossing between the last two steps
t_num = tw[-2] + (tw[-1] - tw[-2]) * cw[-2] / (cw[-2] - cw[-1])
out["sand_time_s"] = dict(analytic=float(t_s), numerical=float(t_num), rel_err=float(t_num / t_s - 1), time_step_s=float(dt))

# 4. grid / time-step convergence of the 1C capacity
base = Params(sigma_gel=0.1)
conv = []
for k, (nc, ng, nr, st) in enumerate([(8, 4, 6, 120), (16, 8, 10, 240), (32, 16, 20, 480), (64, 32, 40, 960)]):
    r = run_cc(base.with_(N_cat=nc, N_gel=ng, N_r=nr, steps_per_hour_at_1C=st), 1.0)
    conv.append(dict(N_cat=nc, N_gel=ng, N_r=nr, steps_per_hour=st, retention=r.retention))
out["convergence_1C_sigma_1e-3"] = conv

# 5. conservation over a 1C discharge
p = Params(sigma_gel=0.1)
cell = Cell(p)
ns0, ne0 = cell.lithium_inventory()
I = p.current(1.0)
for _ in range(200):
    jj, phi1, ok = cell.solve_current_distribution(I)
    cell.advance(I, jj, 10.0)
ns1, ne1 = cell.lithium_inventory()
out["conservation"] = dict(solid_rel_err=float(abs((ns1 - ns0) / (I * cell.t / F) - 1)),
                           salt_rel_change=float(abs(ne1 / ne0 - 1)))

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "validation.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))

# figure: three checks
fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.8))
ax[0].plot(taus, ana, "k-", label="analytic (series)")
ax[0].plot(taus, num, "o", ms=3, mfc="none", label="solver, 40 shells")
ax[0].plot(taus, num10, "x", ms=3, label="solver, 10 shells")
ax[0].set_xlabel(r"$D_s t/R_p^2$"); ax[0].set_ylabel(r"$(c_{surf}-c_0)D_s/(jR_p)$")
ax[0].set_title("particle, constant flux", fontsize=8); ax[0].legend(frameon=False, fontsize=7)
sg = [r["sigma_gel_S_cm"] for r in rows]
ax[1].loglog(sg, [r["R_analytic_ohm_cm2"] for r in rows], "k-", label="Newman / Euler–Tobias")
ax[1].loglog(sg, [r["R_num_ohm_cm2"] for r in rows], "o", mfc="none", label="solver")
ax[1].set_xlabel("gel conductivity, S cm$^{-1}$"); ax[1].set_ylabel(r"cell resistance at $t=0$, Ω cm²")
ax[1].set_title("porous-electrode resistance", fontsize=8); ax[1].legend(frameon=False, fontsize=7)
tt = np.array(tw) / t_s
ax[2].plot(tt, np.array(cw) / p.c0, "-", color="#3b6ea5", label="solver")
ax[2].axvline(1.0, color="k", ls="--", lw=1, label="Sand time")
ax[2].set_xlabel(r"$t/\tau_\mathrm{Sand}$"); ax[2].set_ylabel(r"$c_e$ at Cu / $c_0$")
ax[2].set_title("plating through a thick gel", fontsize=8); ax[2].legend(frameon=False, fontsize=7)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "fig5_validation.png", dpi=150)
