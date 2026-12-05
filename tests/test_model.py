"""Checks of the solver against analytical solutions and conservation laws."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afree import Params, Cell, run_cc, ocp_nmc811, F, R  # noqa: E402


def sphere_flux_analytic(tau, n_terms=200):
    """Dimensionless surface excess (c_s - c0) * D / (j R) for constant flux into a sphere:
    3 tau + 1/5 - 2 sum exp(-l_n^2 tau) / l_n^2, with l_n the positive roots of tan(l) = l."""
    roots = [brentq(lambda z: np.tan(z) - z, (k + 0.5) * np.pi - np.pi + 1e-9 + np.pi * 0.5 * 0,
                    (k + 0.5) * np.pi - 1e-9) for k in range(1, n_terms + 1)]
    roots = np.array(roots)
    return 3 * tau + 0.2 - 2 * np.sum(np.exp(-np.outer(tau, roots ** 2)) / roots ** 2, axis=1)


def test_ocp_endpoints():
    assert abs(float(ocp_nmc811(Params().x_charged)) - 4.3) < 2e-3
    x = np.linspace(0.27, 0.99, 200)
    assert np.all(np.diff(ocp_nmc811(x)) < 0), "OCP must fall as the cathode is lithiated"


def test_particle_diffusion_constant_flux():
    p = Params(N_r=40, N_cat=2, N_gel=2)
    cell = Cell(p, x0=0.5)
    j = 1e-6  # mol/m2/s into the particle
    dt = 2.0
    tau_list, num = [], []
    c0 = cell.cs[0, -1]
    for k in range(1, 1501):
        cell.advance(0.0, np.full(p.N_cat, j), dt)
        if k % 300 == 0:
            tau_list.append(cell.t * p.Ds / p.Rp ** 2)
            num.append((cell.cs_surface(np.full(p.N_cat, j))[0] - c0) * p.Ds / (j * p.Rp))
    ana = sphere_flux_analytic(np.array(tau_list))
    assert np.allclose(num, ana, rtol=0.02), (num, ana)


def test_conservation():
    p = Params(sigma_gel=0.1)
    cell = Cell(p)
    n_s0, n_e0 = cell.lithium_inventory()
    I = p.current(1.0)
    for _ in range(50):
        j, phi1, ok = cell.solve_current_distribution(I)
        assert ok
        cell.advance(I, j, 10.0)
    n_s1, n_e1 = cell.lithium_inventory()
    assert abs((n_s1 - n_s0) - I * cell.t / F) / (I * cell.t / F) < 1e-9
    assert abs(n_e1 - n_e0) / n_e0 < 1e-12


def test_steady_gradient_in_gel():
    """In the gel layer the salt flux is constant at steady state: dc/dx = -(1-t+) I / (F D)."""
    p = Params(sigma_gel=0.1, L_gel=40e-6, N_gel=20)
    cell = Cell(p)
    I = p.current(0.5)
    for _ in range(400):  # 400 s >> L^2/D = 85 s
        j, phi1, ok = cell.solve_current_distribution(I)
        cell.advance(I, j, 1.0)
    g = cell.g
    slope = np.polyfit(g.x[: p.N_gel], cell.ce[: p.N_gel], 1)[0]
    expected = -(1 - p.t_plus) * I / (F * p.D_gel)
    assert abs(slope / expected - 1) < 0.01, (slope, expected)


def test_instant_resistance_newman():
    """At t = 0 (no gradients) and small current the voltage drop equals
    R_anode + L_gel/kappa_gel + R_porous (Euler & Tobias / Newman porous-electrode result)."""
    p = Params(sigma_gel=0.05, N_cat=60, N_gel=10, Ds=1e-9, k_c=3.4e-6)
    cell = Cell(p, x0=0.5)
    I = 0.01  # A/m2, linear regime
    j, phi1, ok = cell.solve_current_distribution(I)
    V, _ = cell.voltage(I, j, phi1)
    ocv = float(ocp_nmc811(0.5))
    R_num = (ocv - V) / I
    f = F / (R * p.T)
    kap = p.sigma_gel * p.eps_c ** p.bruggeman
    sig = p.sigma_s
    cs = 0.5 * p.cs_max
    i0 = p.k_c * np.sqrt(p.c0 * cs * (p.cs_max - cs))
    L = p.L_cat
    nu = L * np.sqrt(p.a_s * i0 * f * (kap + sig) / (kap * sig))
    R_pe = L / (kap + sig) * (1 + (2 + (sig / kap + kap / sig) * np.cosh(nu)) / (nu * np.sinh(nu)))
    R_an = 1.0 / (f * p.i0_Li)
    R_gel = p.L_gel / p.sigma_gel
    R_ana = R_an + R_gel + R_pe
    assert abs(R_num / R_ana - 1) < 0.01, (R_num, R_ana)


def test_sand_time():
    """Charging (plating on Cu) through a thick gel: salt at the Cu surface vanishes at Sand's time
    t_s = pi D (c0 F)^2 / (4 (i (1 - t+))^2) (semi-infinite diffusion)."""
    p = Params(sigma_gel=0.1, L_gel=600e-6, N_gel=300, t_plus=0.26)
    D = p.D_gel
    i = 40.0  # A/m2
    t_s = np.pi * D * (p.c0 * F) ** 2 / (4 * (i * (1 - p.t_plus)) ** 2)
    assert np.sqrt(D * t_s) < 0.2 * p.L_gel  # semi-infinite assumption holds
    cell = Cell(p, x0=0.9)
    dt = t_s / 2000
    t_dep = None
    while cell.t < 2 * t_s:
        j, phi1, ok = cell.solve_current_distribution(-i)
        V, c_wall = cell.voltage(-i, j, phi1)
        if c_wall <= 0.0:
            t_dep = cell.t
            break
        cell.advance(-i, j, dt)
    assert t_dep is not None
    assert abs(t_dep / t_s - 1) < 0.03, (t_dep, t_s)


def test_convergence_1C():
    base = Params(sigma_gel=0.1)
    r1 = run_cc(base, 1.0)
    r2 = run_cc(base.with_(N_cat=32, N_gel=16, N_r=20, steps_per_hour_at_1C=480), 1.0)
    assert abs(r1.retention - r2.retention) < 0.01, (r1.retention, r2.retention)


def test_liquid_cell_slow_discharge_full():
    r = run_cc(Params(sigma_gel=0.949), 0.1)
    assert r.retention > 0.98 and r.stop_reason in ("voltage", "particles full")


def test_diffusivity_exponent():
    from afree import Params
    p = Params(sigma_gel=Params().sigma_ref / 100)
    assert np.isclose(p.D_gel, p.D_ref / 100)
    assert np.isclose(p.with_(alpha_D=0.5).D_gel, p.D_ref / 10)
    assert np.isclose(p.with_(alpha_D=0.0).D_gel, p.D_ref)
