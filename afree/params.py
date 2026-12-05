"""Parameters of the anode-free cell model.

SI units inside the code (m, s, mol, A, S/m). Conductivities are quoted in S/cm in the README.

Sources
-------
NMC811 cathode: thickness-independent properties from Chen et al., J. Electrochem. Soc. 167, 080534
(2020) (LG M50 parameter set): OCP fit (their Eq. 8), particle radius 5.22 um, particle diffusivity
4e-15 m2/s, porosity 0.335, maximum concentration 63104 mol/m3, electronic conductivity 0.18 S/m.
Liquid reference electrolyte (1 M LiPF6 in EC:EMC): Nyman et al., Electrochim. Acta 53, 6356 (2008):
conductivity polynomial, D = 1.77e-10 m2/s at 1 M, t+ = 0.26.
Assumptions (not taken from one source; varied in the sensitivity study):
- gel diffusivity scales with gel conductivity: D_gel = D_ref * sigma_gel / sigma_ref (same obstruction
  factor for ion mobility and salt diffusion);
- exchange current density of the cathode i0 ~ 3 A/m2 at mid-state of charge (typical NMC value);
- Li plating/stripping on Cu: i0 = 10 A/m2 (1 mA/cm2), no interphase resistance;
- Bruggeman exponent 1.5 for the gel inside the cathode pores.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

F = 96485.33212
R = 8.314462618
T_REF = 298.15


@dataclass
class Params:
    # gel layer between Cu and cathode (the "separator" made of gel)
    L_gel: float = 20e-6          # m
    sigma_gel: float = 1e-1       # S/m  (= 1e-3 S/cm)
    t_plus: float = 0.26
    c0: float = 1000.0            # mol/m3, salt concentration in the gel
    gel_in_cathode: bool = True   # True: the same gel fills the cathode pores (in-situ polymerisation)
    # liquid reference (used for D scaling and for the 'liquid in cathode' scenario)
    sigma_ref: float = 0.949      # S/m, Nyman 2008 at 1 M
    D_ref: float = 1.77e-10       # m2/s, Nyman 2008 at 1 M
    # cathode (NMC811, Chen 2020) -- thickness set by areal capacity
    areal_capacity_mAh_cm2: float = 2.0
    eps_c: float = 0.335
    eps_s: float = 0.665
    Rp: float = 5.22e-6
    Ds: float = 4e-15
    cs_max: float = 63104.0
    sigma_s: float = 0.18         # S/m, effective electronic conductivity
    bruggeman: float = 1.5
    k_c: float = 3.4e-6           # A/m2 (m3/mol)^1.5 ; i0 = k_c * sqrt(ce * cs * (cs_max - cs))
    x_charged: float = 0.2613     # stoichiometry at OCP = 4.3 V (Chen 2020 fit)
    x_discharged: float = 0.95    # nominal end of discharge (defines 1C)
    # anode (Li on Cu)
    i0_Li: float = 10.0           # A/m2
    R_int: float = 0.0            # ohm m2, extra interfacial resistance
    # protocol
    V_max: float = 4.3
    V_min: float = 3.0
    T: float = T_REF
    # numerics
    N_gel: int = 8
    N_cat: int = 16
    N_r: int = 10
    steps_per_hour_at_1C: int = 240
    alpha_D: float = 1.0          # D_gel = D_ref * (sigma_gel / sigma_ref) ** alpha_D
    extra: dict = field(default_factory=dict)

    # ----------------------------------------------------------- derived
    @property
    def dx_window(self) -> float:
        return self.x_discharged - self.x_charged

    @property
    def L_cat(self) -> float:
        """Cathode thickness that gives the requested areal capacity over the nominal window."""
        q = self.areal_capacity_mAh_cm2 * 36000.0  # mAh/cm2 -> C/m2  (1 mAh/cm2 = 36 000 C/m2)
        return q / (F * self.cs_max * self.eps_s * self.dx_window)

    @property
    def Q_nom(self) -> float:
        """Nominal areal capacity, C/m2."""
        return self.areal_capacity_mAh_cm2 * 36000.0

    def current(self, c_rate: float) -> float:
        """Current density (A/m2) for a C-rate (1C = nominal capacity in one hour)."""
        return c_rate * self.Q_nom / 3600.0

    @property
    def D_gel(self) -> float:
        return self.D_ref * (self.sigma_gel / self.sigma_ref) ** self.alpha_D

    @property
    def a_s(self) -> float:
        return 3.0 * self.eps_s / self.Rp

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


def nyman_shape(c_molL):
    """Conductivity of 1 M LiPF6/EC:EMC vs concentration (Nyman 2008), S/m; used only for its shape."""
    c = np.maximum(c_molL, 1e-6)
    return 0.1297 * c ** 3 - 2.51 * c ** 1.5 + 3.329 * c


def ocp_nmc811(x):
    """Open-circuit potential of NMC811 vs Li/Li+ (Chen et al. 2020, Eq. 8), valid for 0.25 < x < 0.95.

    Above x = 0.95 the fit is extended with an ideal-solution term (RT/F) ln((1-x)/(1-0.95)) so that the
    potential falls as the particle surface approaches full lithiation. This tail decides where slow
    discharges end (particles fill to x ~ 1); results are therefore reported relative to a cell with a
    non-limiting electrolyte.
    """
    x = np.asarray(x, dtype=float)
    u = (-0.8090 * x + 4.4875 - 0.0428 * np.tanh(18.5138 * (x - 0.5542))
         - 17.7326 * np.tanh(15.7890 * (x - 0.3117)) + 17.5842 * np.tanh(15.9308 * (x - 0.3120)))
    xe = np.clip(x, 0.0, 1 - 1e-9)
    tail = np.where(xe > 0.95, (R * T_REF / F) * np.log((1 - xe) / 0.05), 0.0)
    return u + tail
