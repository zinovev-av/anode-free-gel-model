"""Figures and summary numbers from results/study.csv, plus a few example runs.

python scripts/figures.py -> figures/fig1..fig4, fig6; results/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afree import Params, Cell, run_cc, F  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

# conductivities to mark (S/cm), from the companion database project (gpe-insitu-database)
MARK = {
    "my early lab gel (journal)": (1.9e-5, "#c0392b"),
    "succinonitrile gels, median": (5.7e-4, "#d9822b"),
    "carbonate gels, median": (1.4e-3, "#3b6ea5"),
}
DOSSIER = (2e-4, 5e-4)  # my autumn gels, 2 M LiTFSI/SN, as rounded in my talk; lab sheets: 0.21-0.63 mS/cm on PVDF-HFP/SN/LiTFSI (GPE16, GPE21)


def crit_sigma(sig, ret, level):
    """Smallest conductivity at which retention reaches `level` (log interpolation)."""
    sig, ret = np.asarray(sig), np.asarray(ret)
    o = np.argsort(sig)
    sig, ret = sig[o], ret[o]
    above = np.where(ret >= level)[0]
    if len(above) == 0:
        return np.nan
    k = above[0]
    if k == 0:
        return sig[0]
    x0, x1 = np.log10(sig[k - 1]), np.log10(sig[k])
    y0, y1 = ret[k - 1], ret[k]
    return 10 ** (x0 + (level - y0) * (x1 - x0) / (y1 - y0))


def rule_of_thumb(L_gel_um, c_rate=1.0, p=None):
    """Salt-depletion estimate: the steady salt drop across gel + cathode reaches ~2 c0 when
    sigma = (1-t+) I sigma_ref (L_gel + L_cat / (2 eps^b)) / (2 F c0 D_ref)   [S/m]."""
    p = p or Params()
    I = p.current(c_rate)
    Leff = np.asarray(L_gel_um) * 1e-6 + p.L_cat / (2 * p.eps_c ** p.bruggeman)
    return (1 - p.t_plus) * I * p.sigma_ref * Leff / (2 * F * p.c0 * p.D_ref) / 100.0  # S/cm


def mark(ax, y=0.03):
    for lab, (s, c) in MARK.items():
        ax.axvline(s, color=c, lw=1, ls="--")
        ax.text(s * 0.93, y, lab, color=c, fontsize=6.3, va="bottom", ha="right", rotation=90)
    ax.axvspan(*DOSSIER, color="#999", alpha=0.18, lw=0)
    ax.text(np.sqrt(DOSSIER[0] * DOSSIER[1]), 1.08, "my autumn gels\n(GPE16, GPE21)", fontsize=6, ha="center", va="top", color="#555")


def main():
    df = pd.read_csv(RES / "study.csv")
    for col in ["t_plus", "gel_in_cathode", "areal_capacity_mAh_cm2", "k_c", "i0_Li"]:
        if col not in df:
            df[col] = np.nan
    # capacity relative to the same cell with an electrolyte that does not limit it (10 mS/cm):
    # separates the effect of the gel from solid diffusion in NMC, which caps 1C at ~94 % of nominal
    scen_cols = ["t_plus", "gel_in_cathode", "areal_capacity_mAh_cm2", "k_c", "i0_Li"]
    key = df[scen_cols].apply(lambda r: "|".join(str(v) for v in r), axis=1) + "|" + df["kind"] + "|" + df["L_gel_um"].astype(str) + "|" + df["c_rate"].astype(str)
    ref = df.loc[np.isclose(df.sigma_S_cm, 1e-2)].assign(key=key).set_index("key")["retention"]
    df["plateau"] = key.map(ref)
    df["rel"] = df["retention"] / df["plateau"]
    base = df[df[scen_cols].isna().all(axis=1)]
    dis = base[base.kind == "dis"]
    summary = {"n_simulations": int(len(df)), "solver_failures": int((~df.solver_ok).sum()),
               "stop_reasons": df["stop"].value_counts().to_dict()}

    # ---------- fig1: map at 1C
    m = dis[dis.c_rate == 1.0].pivot(index="L_gel_um", columns="sigma_S_cm", values="rel")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    S, L = np.meshgrid(m.columns.values, m.index.values)
    cs = ax.contourf(S, L, np.clip(m.values, 0, 1.0), levels=np.linspace(0, 1, 11), cmap="viridis")
    cl = ax.contour(S, L, m.values, levels=[0.5, 0.8, 0.9], colors="w", linewidths=0.8)
    ax.clabel(cl, fmt=lambda v: f"{v:.0%}", fontsize=7)
    Ls = np.logspace(np.log10(5), np.log10(160), 50)
    ax.plot(rule_of_thumb(Ls), Ls, color="#f39c12", lw=1.3, ls="-.", label="salt-depletion estimate")
    for lab, (s, c) in MARK.items():
        ax.axvline(s, color=c, lw=1, ls="--")
        ax.text(s * 0.93, 5.5, lab, color="w", fontsize=6, va="bottom", ha="right", rotation=90)
    ax.axvspan(*DOSSIER, color="w", alpha=0.25, lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("gel conductivity, S cm$^{-1}$"); ax.set_ylabel("gel layer on Cu, µm")
    ax.set_title("1C discharge capacity relative to an unlimited electrolyte\n(2 mAh/cm² NMC811, gel also in the cathode pores)", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left", labelcolor="w")
    fig.colorbar(cs, ax=ax, label="relative capacity")
    fig.savefig(FIG / "fig1_map_1C.png"); plt.close(fig)

    crit = {}
    for L in sorted(dis.L_gel_um.unique()):
        d = dis[(dis.c_rate == 1.0) & (dis.L_gel_um == L)]
        crit[int(L)] = dict(sigma90_S_cm=crit_sigma(d.sigma_S_cm, d.rel, 0.9),
                            sigma50_S_cm=crit_sigma(d.sigma_S_cm, d.rel, 0.5),
                            rule_of_thumb_S_cm=float(rule_of_thumb(L)))
    summary["critical_sigma_1C"] = crit

    # ---------- fig2: rate dependence, 20 um
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    rates = sorted(dis[dis.L_gel_um == 20].c_rate.unique())
    cmap = plt.get_cmap("plasma")
    rate_crit = {}
    for k, c in enumerate(rates):
        d = dis[(dis.L_gel_um == 20) & (dis.c_rate == c)].sort_values("sigma_S_cm")
        ax.plot(d.sigma_S_cm, d.rel, "o-", ms=3, color=cmap(k / len(rates)), label=f"{c:g}C")
        rate_crit[f"{c:g}C"] = dict(sigma90_S_cm=crit_sigma(d.sigma_S_cm, d.rel, 0.9),
                                    sigma50_S_cm=crit_sigma(d.sigma_S_cm, d.rel, 0.5),
                                    plateau_vs_nominal=float(d.plateau.iloc[0]),
                                    rel_at={f"{s:.1e}": float(np.interp(np.log10(s), np.log10(d.sigma_S_cm), d.rel))
                                                  for s in [1.9e-5, 2e-4, 5e-4, 5.7e-4, 1.4e-3]})
    mark(ax)
    ax.set_xscale("log"); ax.set_ylim(0, 1.12)
    ax.set_xlabel("gel conductivity, S cm$^{-1}$"); ax.set_ylabel("relative discharge capacity")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), title="20 µm gel", title_fontsize=7)
    fig.savefig(FIG / "fig2_rates.png"); plt.close(fig)
    summary["rates_L20"] = rate_crit

    # ---------- fig3: scenarios at 1C, 20 um
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    sc = {"base: gel everywhere, t+ = 0.26, 2 mAh/cm²": dis[(dis.c_rate == 1.0) & (dis.L_gel_um == 20)],
          "t+ = 0.6": df[(df.kind == "dis") & (df.t_plus == 0.6)],
          "liquid electrolyte in cathode pores": df[(df.kind == "dis") & (df.gel_in_cathode == False)],  # noqa: E712
          "1 mAh/cm² cathode": df[(df.kind == "dis") & (df.areal_capacity_mAh_cm2 == 1.0)],
          "3 mAh/cm² cathode": df[(df.kind == "dis") & (df.areal_capacity_mAh_cm2 == 3.0)],
          "cathode i0 × 0.1": df[(df.kind == "dis") & (df.k_c == 3.4e-7)],
          "Li/Cu i0 × 0.1": df[(df.kind == "dis") & (df.i0_Li == 1.0)]}
    styles = ["k-", "-", "-", "--", "--", ":", ":"]
    scen = {}
    for (lab, d), st in zip(sc.items(), styles):
        d = d.sort_values("sigma_S_cm")
        ax.plot(d.sigma_S_cm, d.rel, st, lw=1.3 if st == "k-" else 1.0, label=lab)
        scen[lab] = dict(sigma90_S_cm=crit_sigma(d.sigma_S_cm, d.rel, 0.9),
                         sigma50_S_cm=crit_sigma(d.sigma_S_cm, d.rel, 0.5),
                         plateau_vs_nominal=float(d.plateau.iloc[0]))
    mark(ax)
    ax.set_xscale("log"); ax.set_ylim(0, 1.12)
    ax.set_xlabel("gel conductivity, S cm$^{-1}$"); ax.set_ylabel("relative capacity at 1C")
    ax.legend(frameon=False, fontsize=6.3, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(FIG / "fig3_scenarios.png"); plt.close(fig)
    summary["scenarios_1C_L20"] = scen

    # ---------- fig4: charging (plating on Cu) at 1C
    ch = base[base.kind == "chg"]
    m = ch.pivot(index="L_gel_um", columns="sigma_S_cm", values="rel")
    sand = ch.assign(s=ch.stop.str.contains("Sand")).pivot(index="L_gel_um", columns="sigma_S_cm", values="s")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    S, L = np.meshgrid(m.columns.values, m.index.values)
    cs = ax.contourf(S, L, np.clip(m.values, 0, 1.0), levels=np.linspace(0, 1, 11), cmap="viridis")
    ax.scatter(S[sand.values.astype(bool)], L[sand.values.astype(bool)], marker="x", s=10, color="w",
               label="stopped: salt used up at Cu (Sand limit)")
    for lab, (s, c) in MARK.items():
        ax.axvline(s, color=c, lw=1, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("gel conductivity, S cm$^{-1}$"); ax.set_ylabel("gel layer on Cu, µm")
    ax.set_title("1C charge (Li plating on Cu) accepted before 4.3 V,\nrelative to an unlimited electrolyte", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper left", labelcolor="w")
    fig.colorbar(cs, ax=ax, label="relative capacity")
    fig.savefig(FIG / "fig4_charge_1C.png"); plt.close(fig)
    crit_ch = {}
    for L in sorted(ch.L_gel_um.unique()):
        d = ch[ch.L_gel_um == L]
        crit_ch[int(L)] = dict(sigma90_S_cm=crit_sigma(d.sigma_S_cm, d.rel, 0.9),
                               plateau_vs_nominal=float(d.plateau.iloc[0]),
                               n_sand=int(d.stop.str.contains("Sand").sum()))
    summary["charge_1C"] = crit_ch

    # ---------- fig6: what limits the cell -- voltage curves and salt profiles at the end of a 1C discharge
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.0))
    examples = {}
    for s_cm, col in [(1e-2, "#2c3e50"), (1.4e-3, "#3b6ea5"), (5.7e-4, "#d9822b"), (2e-4, "#7f8c8d")]:
        p = Params(sigma_gel=s_cm * 100)
        r = run_cc(p, 1.0, record=True)
        ax[0].plot(r.Q / p.Q_nom, r.V, color=col, label=f"{s_cm:.1e} S/cm")
        # rerun to the end state to get the profile
        cell = Cell(p)
        I = p.current(1.0)
        t_end = r.capacity_C_m2 / I
        n = max(int(t_end / 5.0), 1)
        dt = t_end / n
        for _ in range(n):
            j, phi1, ok = cell.solve_current_distribution(I)
            if not ok:
                break
            cell.advance(I, j, dt)
        ax[1].plot(cell.g.x * 1e6, cell.ce / p.c0, color=col)
        examples[f"{s_cm:.1e}"] = dict(retention=r.retention, stop=r.stop_reason,
                                       ce_min_rel=float(cell.ce.min() / p.c0))
    ax[1].axvline(20, color="k", lw=0.8, ls=":")
    ax[1].text(10, 0.05, "gel", ha="center", fontsize=7); ax[1].text(33, 0.05, "cathode", ha="center", fontsize=7)
    ax[0].set_xlabel("capacity / nominal"); ax[0].set_ylabel("cell voltage, V")
    ax[0].legend(frameon=False, fontsize=7, title="1C, 20 µm gel", title_fontsize=7)
    ax[1].set_xlabel("distance from Cu, µm"); ax[1].set_ylabel("salt concentration / initial")
    ax[1].set_title("at the end of discharge", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_what_limits.png"); plt.close(fig)
    summary["examples_1C_L20"] = examples

    # ---------- the lab cell: anode-free NMC, slow first cycle
    lab = {}
    for s_cm in [1.9e-5, 2e-4, 5e-4]:
        for c in [0.05, 0.1]:
            for L in [25, 50]:
                r = run_cc(Params(sigma_gel=s_cm * 100, L_gel=L * 1e-6), c)
                lab[f"sigma={s_cm:.1e},C={c},L={L}um"] = dict(retention=r.retention, stop=r.stop_reason)
    summary["lab_like_slow_discharge"] = lab

    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
