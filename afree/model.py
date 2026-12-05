"""Pseudo-two-dimensional (Doyle-Fuller-Newman type) model of an anode-free Li-metal cell
with a gel electrolyte, written from scratch.

Geometry (x from the copper side):

    Cu | Li plated on Cu (planar, Butler-Volmer) | gel layer, L_gel | porous NMC811 cathode, L_cat | Al
    x=0                                                            x=L_gel                 x=L_gel+L_cat

State variables : salt concentration c_e in every electrolyte cell, Li concentration c_s in every
                  radial shell of one representative particle per cathode cell.
Algebraic part  : pore-wall flux j_k (insertion > 0) in each cathode cell and the potential
                  difference Phi = phi_s - phi_e, solved by Newton at every time step.

Time stepping is first-order operator splitting: (1) given concentrations, solve the current
distribution; (2) advance the particles and the electrolyte with implicit Euler using that flux.
Each step is linear except (1). The scheme is checked against analytical solutions in tests/.

Sign convention: I > 0 is discharge (Li stripped from Cu, inserted into NMC).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import root

from .params import F, R, Params, nyman_shape, ocp_nmc811


# ----------------------------------------------------------------------------- grid
@dataclass
class Grid:
    x: np.ndarray        # cell centres, m
    h: np.ndarray        # cell widths, m
    eps: np.ndarray      # liquid/gel volume fraction in the cell
    is_cat: np.ndarray   # bool, cell belongs to the cathode
    n_gel: int
    n_cat: int
    r: np.ndarray        # particle shell centres
    dr: float
    r_faces: np.ndarray


def make_grid(p: Params) -> Grid:
    hg = p.L_gel / p.N_gel
    hc = p.L_cat / p.N_cat
    h = np.r_[np.full(p.N_gel, hg), np.full(p.N_cat, hc)]
    x = np.cumsum(h) - h / 2
    eps = np.r_[np.ones(p.N_gel), np.full(p.N_cat, p.eps_c)]
    is_cat = np.r_[np.zeros(p.N_gel, bool), np.ones(p.N_cat, bool)]
    dr = p.Rp / p.N_r
    r_faces = np.linspace(0, p.Rp, p.N_r + 1)
    r = 0.5 * (r_faces[1:] + r_faces[:-1])
    return Grid(x, h, eps, is_cat, p.N_gel, p.N_cat, r, dr, r_faces)


# ----------------------------------------------------------------------------- transport properties
class Transport:
    """Effective electrolyte properties per cell (conductivity depends on local concentration)."""

    def __init__(self, p: Params, g: Grid):
        self.p, self.g = p, g
        brug = np.where(g.is_cat, p.eps_c ** p.bruggeman, 1.0)
        sig0 = np.full(g.x.size, p.sigma_gel)
        D0 = np.full(g.x.size, p.D_gel)
        if not p.gel_in_cathode:
            sig0[g.is_cat] = p.sigma_ref
            D0[g.is_cat] = p.D_ref
        self.kappa0 = sig0 * brug          # effective conductivity at c0
        self.D_eff = D0 * brug             # effective salt diffusivity

    def kappa(self, c):
        """Effective conductivity at local concentration c, with the Nyman (2008) concentration shape
        rescaled so that kappa(c0) = kappa0."""
        rel = np.maximum(c, 1e-3) / self.p.c0
        return self.kappa0 * nyman_shape(rel) / nyman_shape(1.0)


def face_coeff(val_cell, h):
    """Harmonic-mean coefficient on internal faces, returned as val/distance (series resistances)."""
    return 1.0 / (0.5 * h[:-1] / val_cell[:-1] + 0.5 * h[1:] / val_cell[1:])


# ----------------------------------------------------------------------------- the cell
class Cell:
    def __init__(self, p: Params, x0: float | None = None):
        self.p = p
        self.g = make_grid(p)
        self.tr = Transport(p, self.g)
        self.ce = np.full(self.g.x.size, p.c0)
        x0 = p.x_charged if x0 is None else x0
        self.cs = np.full((self.g.n_cat, p.N_r), x0 * p.cs_max)
        self.j_prev = None
        self.phi1_prev = None
        self.t = 0.0
        self.f = F / (R * p.T)
        # particle diffusion matrix (implicit Euler, finite volumes in spherical shells)
        rf = self.g.r_faces
        self.shell_vol = (rf[1:] ** 3 - rf[:-1] ** 3) / 3.0
        self.face_area = rf[1:-1] ** 2  # internal faces (4*pi cancels)
        self.Q_inserted = 0.0  # C/m2 passed since start (positive = discharge)

    # ------------------------------------------------------------------ helpers
    @property
    def cat(self):
        return self.g.is_cat

    def cs_surface(self, j):
        """Surface concentration from the outer shell value plus the flux gradient over half a shell."""
        return self.cs[:, -1] + j * (0.5 * self.g.dr) / self.p.Ds

    def i0_cat(self, ce_cat, cs_surf):
        p = self.p
        cs = np.clip(cs_surf, 1e-6 * p.cs_max, (1 - 1e-9) * p.cs_max)
        return p.k_c * np.sqrt(np.maximum(ce_cat, 1e-3) * cs * (p.cs_max - cs))

    # ------------------------------------------------------------------ current distribution
    def _phi_profile(self, j, I, ce):
        """Given pore-wall fluxes j (mol/m2/s) return Phi_k - Phi_1 in the cathode cells."""
        p, g = self.p, self.g
        hc = g.h[self.cat]
        aF = p.a_s * F
        ie_face = I - np.cumsum(aF * j * hc)[:-1]        # electrolyte current on internal cathode faces
        kap = self.tr.kappa(ce)[self.cat]
        kface = face_coeff(kap, hc)                       # kappa/dx
        sface = p.sigma_s / hc[:-1]                       # sigma/dx (uniform cells)
        lnc = np.log(np.maximum(ce[self.cat], 1e-3))
        dphi = -(I - ie_face) / sface + ie_face / kface - (2 * (1 - p.t_plus) / self.f) * np.diff(lnc)
        return np.r_[0.0, np.cumsum(dphi)]

    def solve_current_distribution(self, I):
        p, g = self.p, self.g
        nc = g.n_cat
        hc = g.h[self.cat]
        aF = p.a_s * F
        ce_cat = self.ce[self.cat]
        j_scale = max(abs(I), 1e-3) / (aF * p.L_cat)
        j0 = self.j_prev if self.j_prev is not None and np.all(np.isfinite(self.j_prev)) else np.full(nc, I / (aF * p.L_cat))
        cs_s0 = self.cs_surface(j0)
        phi1_0 = self.phi1_prev if self.phi1_prev is not None else float(ocp_nmc811(cs_s0[0] / p.cs_max))

        def resid(y):
            j = y[:nc] * j_scale
            phi = y[nc] + self._phi_profile(j, I, self.ce)
            cs_s = self.cs_surface(j)
            U = ocp_nmc811(cs_s / p.cs_max)
            i0 = self.i0_cat(ce_cat, cs_s)
            eta = phi - U
            j_bv = -(i0 / F) * 2.0 * np.sinh(np.clip(0.5 * self.f * eta, -60.0, 60.0))
            r1 = (j - j_bv) / j_scale
            r2 = (np.sum(aF * j * hc) - I) / (abs(I) + 1e-3)
            return np.r_[r1, r2]

        y0 = np.r_[j0 / j_scale, phi1_0]
        sol = root(resid, y0, method="hybr", options={"xtol": 1e-10})
        if not sol.success or np.max(np.abs(resid(sol.x))) > 1e-6:
            sol = root(resid, y0, method="lm", options={"xtol": 1e-12, "ftol": 1e-12})
        if not sol.success or np.max(np.abs(resid(sol.x))) > 1e-6:
            # restart from a uniform distribution (the previous one can be far off after depletion)
            y1 = np.r_[np.full(nc, I / (aF * p.L_cat)) / j_scale, phi1_0]
            sol = root(resid, y1, method="hybr", options={"xtol": 1e-10})
        j = sol.x[:nc] * j_scale
        phi1 = sol.x[nc]
        ok = sol.success and np.max(np.abs(resid(sol.x))) < 1e-5
        self.j_prev, self.phi1_prev = j, phi1
        return j, phi1, ok

    # ------------------------------------------------------------------ voltage
    def voltage(self, I, j, phi1):
        """Cell voltage phi_s(Al) - phi_s(Cu), using a Li reference in the electrolyte at x=0 (phi_e=0)."""
        p, g = self.p, self.g
        ce = self.ce
        f = self.f
        kap = self.tr.kappa(ce)
        D = self.tr.D_eff
        # electrolyte potential at cell centres
        c_wall = ce[0] + (1 - p.t_plus) * I / F * (0.5 * g.h[0]) / D[0]      # salt flux at x=0
        phi_e = np.empty(ce.size)
        phi_e[0] = -I * (0.5 * g.h[0]) / kap[0] + (2 * (1 - p.t_plus) / f) * (np.log(ce[0]) - np.log(max(c_wall, 1e-3)))
        # electrolyte current on all internal faces
        ie = np.full(ce.size - 1, I, dtype=float)
        ncat0 = g.n_gel
        hc = g.h[self.cat]
        ie[ncat0:] = I - np.cumsum(p.a_s * F * j * hc)[:-1]
        kface = face_coeff(kap, g.h)
        lnc = np.log(np.maximum(ce, 1e-3))
        phi_e[1:] = phi_e[0] + np.cumsum(-ie / kface + (2 * (1 - p.t_plus) / f) * np.diff(lnc))
        phi_s_cat = phi1 + self._phi_profile(j, I, ce) + phi_e[self.cat]
        phi_s_al = phi_s_cat[-1] - I * (0.5 * hc[-1]) / p.sigma_s
        # anode: Li/Li+ in the electrolyte at the wall, Butler-Volmer with symmetric transfer
        eta_a = (2.0 / f) * np.arcsinh(I / (2.0 * p.i0_Li)) + I * p.R_int
        # the Li reference at x=0 sits at the wall concentration; phi_e(0) = 0 by definition
        phi_s_cu = eta_a
        return phi_s_al - phi_s_cu, c_wall

    # ------------------------------------------------------------------ transport step
    def advance(self, I, j, dt):
        p, g = self.p, self.g
        # particles: implicit Euler, one tridiagonal system per particle (same matrix for all)
        nr = p.N_r
        V = self.shell_vol
        A = self.face_area
        coef = p.Ds * A / g.dr
        main = V / dt + np.r_[coef, 0] + np.r_[0, coef]
        up = -coef
        lo = -coef
        ab = np.zeros((3, nr))
        ab[0, 1:] = up
        ab[1] = main
        ab[2, :-1] = lo
        rhs = self.cs * (V / dt)[None, :]
        rhs[:, -1] += j * p.Rp ** 2           # flux into the outer shell (4*pi cancels)
        self.cs = solve_banded((1, 1), ab, rhs.T).T
        self.cs = np.clip(self.cs, 0.0, p.cs_max)
        # electrolyte: implicit Euler
        n = g.x.size
        D = self.tr.D_eff
        dface = face_coeff(D, g.h)                 # D/dx on internal faces
        mainc = g.eps * g.h / dt + np.r_[dface, 0] + np.r_[0, dface]
        ab = np.zeros((3, n))
        ab[0, 1:] = -dface
        ab[1] = mainc
        ab[2, :-1] = -dface
        rhs = g.eps * g.h / dt * self.ce
        rhs[0] += (1 - p.t_plus) * I / F                       # Li+ released at x=0 (discharge)
        src = np.zeros(n)
        src[self.cat] = -(1 - p.t_plus) * p.a_s * j * g.h[self.cat]
        rhs += src
        self.ce = solve_banded((1, 1), ab, rhs)
        self.t += dt
        self.Q_inserted += I * dt

    def save(self):
        return (self.ce.copy(), self.cs.copy(), self.t, self.Q_inserted,
                None if self.j_prev is None else self.j_prev.copy(), self.phi1_prev)

    def restore(self, st):
        self.ce, self.cs, self.t, self.Q_inserted, self.j_prev, self.phi1_prev = (
            st[0].copy(), st[1].copy(), st[2], st[3], None if st[4] is None else st[4].copy(), st[5])

    # ------------------------------------------------------------------ bookkeeping
    def lithium_inventory(self):
        """Moles of Li per m2 in particles and of salt in the electrolyte."""
        p, g = self.p, self.g
        part = np.sum(self.cs * self.shell_vol[None, :], axis=1) / (p.Rp ** 3 / 3.0)   # mean conc per particle
        n_solid = np.sum(part * p.eps_s * g.h[self.cat])
        n_salt = np.sum(self.ce * g.eps * g.h)
        return n_solid, n_salt


# ----------------------------------------------------------------------------- protocols
@dataclass
class Result:
    t: np.ndarray
    V: np.ndarray
    Q: np.ndarray          # C/m2 passed (absolute)
    capacity_C_m2: float
    retention: float       # capacity / nominal
    stop_reason: str
    c_wall_min: float
    ce_min: float
    solver_ok: bool


def _run_cc(p: Params, c_rate: float, mode: str = "discharge", x0: float | None = None,
            dt_scale: float = 1.0, max_hours: float | None = None, record: bool = False) -> Result:
    """Constant-current discharge (from the charged state) or charge (from the discharged state).

    Stops at the voltage limit, at full particle saturation, or (charge) when the salt at the copper
    surface is depleted (diffusion-limited plating, the Sand limit).
    """
    sign = 1.0 if mode == "discharge" else -1.0
    if x0 is None:
        x0 = p.x_charged if mode == "discharge" else p.x_discharged
    cell = Cell(p, x0=x0)
    I = sign * p.current(c_rate)
    t_end = (max_hours if max_hours is not None else 1.6 / c_rate) * 3600.0
    dt = 3600.0 / (c_rate * p.steps_per_hour_at_1C) / dt_scale
    dt = min(dt, 3600.0 / 200 / dt_scale) if c_rate < 1 else dt
    ts, Vs, Qs = [], [], []
    stop = "time"
    ok_all = True
    c_wall_min = np.inf
    ce_min = np.inf
    V_prev = None
    Q_prev = 0.0
    Q = 0.0
    prev_state = cell.save()
    j_last = None
    dt_nom = dt
    dt_min = dt_nom / 512.0
    while cell.t < t_end:
        j, phi1, ok = cell.solve_current_distribution(I)
        V, c_wall = cell.voltage(I, j, phi1)
        if not ok or not np.isfinite(V):
            if V_prev is None:
                # no current distribution exists even at t = 0: the polarisation at this current
                # already exceeds the window (checked in tests: happens only for very low conductivity)
                stop = "cut-off reached at t = 0"
                break
            if dt <= dt_min:
                ok_all = False
                if cell.ce.min() < 0.02 * p.c0:
                    stop = "salt depleted in the cell (no solution at this current)"
                elif mode == "discharge" and cell.cs[:, -1].max() > 0.99 * p.cs_max:
                    stop = "particles full"
                    ok_all = True
                elif mode == "charge" and cell.cs[:, -1].min() < 0.02 * p.cs_max:
                    stop = "particles empty"
                    ok_all = True
                else:
                    stop = "solver"
                break
            # the current distribution could not be found: step back and refine
            cell.restore(prev_state)
            dt = max(dt / 2.0, dt_min)
            cell.advance(I, j_last, dt)
            continue
        c_wall_min = min(c_wall_min, c_wall)
        ce_min = min(ce_min, cell.ce.min())
        Q = abs(cell.Q_inserted)
        if record:
            ts.append(cell.t); Vs.append(V); Qs.append(Q)
        hit_v = (mode == "discharge" and V <= p.V_min) or (mode == "charge" and V >= p.V_max)
        if hit_v:
            if V_prev is not None:   # linear interpolation of the capacity at the cut-off
                Vc = p.V_min if mode == "discharge" else p.V_max
                w = (V_prev - Vc) / (V_prev - V) if V_prev != V else 1.0
                Q = Q_prev + w * (Q - Q_prev)
            stop = "voltage"
            break
        if mode == "charge" and c_wall <= 1e-3 * p.c0:
            stop = "salt depleted at Cu (Sand limit)"
            break
        V_prev, Q_prev = V, Q
        # implicit step with rejection: keep concentrations positive and changes moderate
        prev_state = cell.save()
        j_last = j
        while True:
            cell.advance(I, j, dt)
            dce = np.abs(cell.ce - prev_state[0])
            bad = ((cell.ce.min() < 0.0) or np.any(dce > 0.15 * p.c0)
                   or np.any(dce > 0.3 * np.maximum(prev_state[0], 0.02 * p.c0)))
            if bad and dt > dt_min:
                cell.restore(prev_state)
                dt = max(dt / 2.0, dt_min)
                continue
            break
        if cell.ce.min() < 0.0:
            cell.ce = np.maximum(cell.ce, 1e-6 * p.c0)
        dt = min(dt * 1.25, dt_nom)
        if mode == "discharge" and np.all(cell.cs[:, -1] >= 0.9999 * p.cs_max):
            stop = "particles full"
            Q = abs(cell.Q_inserted)
            break
    return Result(np.array(ts), np.array(Vs), np.array(Qs), Q, Q / p.Q_nom, stop, c_wall_min, ce_min, ok_all)


def run_cc(p: Params, c_rate: float, mode: str = "discharge", x0: float | None = None,
           dt_scale: float = 1.0, max_hours: float | None = None, record: bool = False) -> Result:
    """Constant-current run with automatic refinement.

    Near salt depletion the split time step can walk into a state with no current distribution.
    If that happens the run is repeated with 2x, 4x ... 16x smaller nominal steps until it ends
    at a physical limit (voltage cut-off, full particles, Sand limit); the result reports
    solver_ok = False only if even the finest run fails.
    """
    scale = dt_scale
    while True:
        r = _run_cc(p, c_rate, mode, x0, scale, max_hours, record)
        if r.solver_ok or scale >= 16 * dt_scale:
            return r
        scale *= 2
