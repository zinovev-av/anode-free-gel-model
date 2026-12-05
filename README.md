# How conductive must a gel electrolyte be? A from-scratch P2D model of an anode-free cell

*A pseudo-two-dimensional (Doyle–Fuller–Newman type) model of a Cu | gel | NMC811 anode-free lithium-metal cell, written
from scratch in Python and checked against analytical solutions, used to find the gel conductivity and thickness at which
the cell starts to lose capacity, and to put my own lab gels on that map.*

**Author:** Aleksandr Zinovev · **Companion project:** [gpe-insitu-database](https://github.com/zinovev-av/gpe-insitu-database) (conductivities of 40 published in-situ gels and of my lab gels)

## The question

In an anode-free cell lithium is plated from the cathode onto bare copper. With an in-situ polymerised gel the same gel
sits between Cu and the cathode **and** fills the cathode pores. Published in-situ gels conduct 0.5–5 mS/cm; my own gels
measured 0.4–19 µS/cm early in the project and 0.2–0.5 mS/cm later. **How conductive must the gel be, and does the gel layer or the gel inside the cathode set the limit?**

## Main results

![map](figures/fig1_map_1C.png)

1. **At 1C a 2 mAh/cm² NMC811 cell needs about 0.5 mS/cm.** Capacity stays within 10 % of the electrolyte-unlimited
   cell above σ₉₀ = 0.31 mS/cm for a 5 µm gel layer, 0.50 mS/cm for 20 µm and 1.5 mS/cm for 160 µm, and collapses within
   one decade below it (half capacity at 0.16–0.84 mS/cm).
2. **What runs out is salt, not voltage.** Below σ₉₀ the salt in the cathode pores is used up before the end of discharge
   (Fig. 6). A control run with the salt diffusivity kept at its liquid value gives σ₉₀ = 0.04 mS/cm: the ohmic drop alone
   would allow a twelve times less conductive gel (`scripts/ohmic_only.py`). A one-line estimate — the steady salt drop
   across gel and cathode reaching 2c₀,
   σ* = (1 − t₊) I σ_ref (L_gel + L_cat / 2ε^1.5) / (2 F c₀ D_ref) —
   reproduces the half-capacity conductivity within a factor of 2 for thin gels and within ~10 % for 80–160 µm (Fig. 1, dash-dot).
3. **The gel inside the cathode matters more than the gel layer.** With liquid electrolyte left in the cathode pores the
   requirement drops five-fold, to 0.09 mS/cm; raising t₊ from 0.26 to 0.6 halves it (0.27 mS/cm); a 1 or 3 mAh/cm²
   cathode moves it to 0.16 or 0.95 mS/cm. The kinetics of the cathode and of Li on Cu do not matter (×0.1 in exchange current: <2 %).
4. **σ₉₀ scales with the current:** 0.05, 0.10, 0.27, 0.50 and 0.97 mS/cm at C/10, C/5, C/2, 1C and 2C (20 µm gel).
5. **Charging is limited in the same way.** At 1C, plating onto Cu needs 0.48–1.7 mS/cm for 5–160 µm gels to accept 90 % of
   the charge; the classic failure — salt exhausted at the copper surface (Sand's limit) — appears only for 5 µm gels,
   because the cathode pores deplete first.
6. **Where my gels sit.** My early gels (July–August, best 19 µS/cm in the lab journal, 25 µm) give, relative to an
   unlimited electrolyte:

   | cathode | C/20 | C/10 |
   |---|---|---|
   | 1 mAh/cm² | 1.00 | 0.98 |
   | 2 mAh/cm² | 0.66 | 0.26 |

   My autumn gels (0.2–0.5 mS/cm with 2 M LiTFSI/SN, as rounded in my talk; the lab sheets give 0.21–0.63 mS/cm,
   measured on PVDF-HFP/SN/LiTFSI membranes in GPE16 and GPE21; shaded in the figures) give full capacity up to C/5 at
   2 mAh/cm², 73–100 % at C/2, 29–90 % at 1C and 6–36 % at 2C. So the talk's conclusion "conductivity is not the limiting
   factor" holds for slow cycling and stops holding near 1C.

7. **Check against my lab cells (GPE24, October 2025).** Four pouch cells: NMC cathode 3×3 cm, 2.05 mAh/cm²
   (18.5 mAh in theory), wetted with 100 µL of liquid 3 M LiTFSI/SN, gel in a polyimide separator, lithium on copper,
   about C/10, 4.3–2.5 V. First discharge: 83 %, 49 % and 37 % of theory (the fourth cell short-circuited).
   The model, with the same loading, rate and a 40 µm gel (`scripts/compare_gpe24.py`), gives **100 %** for any gel
   from 0.09 to 0.63 mS/cm, whether the cathode pores hold gel or liquid. Even if the whole measured cell resistance
   (Re(Z) ≈ 13 Ω, i.e. 3.4×10⁻⁵ S/cm if it were all gel) sat in the gel, a liquid-filled cathode still gives 100 %;
   capacity only drops below 2×10⁻⁵ S/cm, and then it collapses (to 4 %) rather than stopping at 40–80 %.
   **So the lost capacity in these cells is not explained by ion transport in the gel.** The lab notes point to the
   other causes: the cells never reached 4.3 V on charge (charge passed 240 mAh/g, more than the cathode can hold, which
   means side reactions), the clamping pressure differed between cells, and the gel was not spread evenly. The model
   does not include any of these.

8. **How much rests on D ∝ σ.** Letting the salt diffusivity follow D = D_ref (σ/σ_ref)^α (`scripts/d_exponent.py`;
   1C, 2 mAh/cm², 20 µm) gives σ₉₀ = 0.04, 0.05, 0.50 and 1.55 mS/cm for α = 0, 0.5, 1 and 1.5. The answer is a switch,
   not a slope: when D falls more slowly than σ (α ≤ 0.5) the salt never runs out and only the ohmic limit, 0.04–0.05
   mS/cm, remains; when it falls as fast or faster (α ≥ 1) salt depletion sets a ten- to thirty-fold stricter limit.
   So measuring D (or t₊) in the real gel is the single most useful experiment for this question.

9. **Lithium inventory.** The model has no lithium loss, but a simple count shows what an anode-free cell needs: with
   no excess lithium, capacity after n cycles is CE^n, so keeping 80 % after 100 cycles needs CE ≥ 99.78 % (99.93 % for
   300 cycles). At CE = 99 % the cell reaches 80 % after 22 cycles; at the ~75 % first-cycle efficiency of my lab cells it
   would lose a quarter of its capacity in the first cycle. For the anode-free design the gel's effect on coulombic
   efficiency matters more than its conductivity.

![rates](figures/fig2_rates.png)
![what limits](figures/fig6_what_limits.png)
![scenarios](figures/fig3_scenarios.png)
![charge](figures/fig4_charge_1C.png)

## The model

| part | equations | file |
|---|---|---|
| NMC811 particles | Fick's law in spheres, finite volumes, implicit Euler | `afree/model.py` |
| electrolyte in gel and cathode pores | concentrated-solution mass balance with t₊, Bruggeman ε^1.5 in the cathode | `afree/model.py` |
| current distribution | Ohm's law in solid and electrolyte with the diffusion potential, Butler–Volmer, Newton at every step | `afree/model.py` |
| Li on Cu | Butler–Volmer, planar; Sand-limit detection | `afree/model.py` |
| parameters and sources | NMC811 from Chen et al. 2020; liquid reference from Nyman et al. 2008 | `afree/params.py` |
| parameter study (374 runs) | conductivity × gel thickness × C-rate, scenarios, charge | `scripts/study.py` |
| figures and numbers | | `scripts/figures.py` → `results/summary.json` |

Time stepping splits each step into a current-distribution solve and a linear transport update; steps that would make the
salt negative or change it by >15 % are rejected and halved, and a run that reaches a state with no current distribution is
repeated with finer steps. Runs whose first time step already finds no current distribution are counted as "cut-off at t = 0" (56 runs, all at ≤ 3 µS/cm; one of them, 3 µS/cm with a 5 µm gel at 1C, actually starts at 3.27 V, which does not change any result).

## Validation

| check | result | reference |
|---|---|---|
| constant flux into a sphere, surface concentration | 0.04 % (40 shells); ≤ 4 % at early times with the 10 shells used | series solution (roots of tan λ = λ) |
| cell resistance at t = 0, σ_gel = 0.05 / 0.5 / 5 mS/cm | 2.8 % / 0.7 % / 0.09 % | Euler–Tobias / Newman porous-electrode formula + gel + Li kinetics |
| Sand time for plating through a 600 µm gel | 0.005 % | π D (c₀F)² / 4(i(1−t₊))² |
| steady salt gradient in the gel | < 1 % | (1−t₊) I / F D |
| Li conservation over a 1C discharge | 2×10⁻¹⁴ | ∫I dt / F |
| 1C capacity, grid and time step ×1, ×2, ×4 | 0.944 / 0.946 / 0.946 | convergence |

![validation](figures/fig5_validation.png)

## Limits

* **Gel transport is reduced to two numbers.** Salt diffusivity is tied to conductivity,
  D_gel = D_ref (σ_gel/σ_ref)^α, with α = 1 in the main results; result 8 shows how the conclusions change with α.
  Measuring D (e.g. restricted diffusion) and t₊ in the real gel would remove this assumption.
* One NMC811 data set (Chen et al. 2020), extended above x = 0.95 by an ideal-solution term. This tail decides where slow
  discharges end (particles fill to x ≈ 1, hence 1.06 × nominal at C/10); capacities are therefore given relative to the same
  cell with a non-limiting electrolyte, which removes most of this dependence.
* "Anode-free" here means lithium plated on Cu without an excess: lithium inventory, coulombic efficiency, SEI and dead lithium
  are not modelled, so the model describes transport, not cycle life or first-cycle loss.
* Planar lithium, no SEI growth, no dead lithium, no first-cycle loss, no temperature effects, no pressure.
* The comparison with the lab cells (result 7) uses the loading and rate from the lab sheet, but the gel conductivity of those cells was not measured; the model is run over the range measured on other membranes. It is a consistency check, not a fit.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                       # 9 checks, ~15 s
python scripts/validate.py      # validation numbers and figure
python scripts/study.py         # 374 simulations, ~30 min on 2 cores
python scripts/figures.py
python scripts/ohmic_only.py    # control: salt diffusivity kept at the liquid value
python scripts/d_exponent.py    # sigma90 for D ~ sigma^alpha, alpha = 0...1.5 (~5 min)
python scripts/compare_gpe24.py  # model vs. lab cells GPE24
```

## References

Doyle, Fuller & Newman, J. Electrochem. Soc. 140, 1526 (1993) · Newman & Tobias, J. Electrochem. Soc. 109, 1183 (1962) ·
Euler & Nonnenmacher, Electrochim. Acta 2, 268 (1960) · Sand, Philos. Mag. 1, 45 (1901) · Chen et al., J. Electrochem. Soc. 167, 080534 (2020) ·
Nyman et al., Electrochim. Acta 53, 6356 (2008) · Crank, *The Mathematics of Diffusion* (1975).

## How to cite

Zinovev A. *How conductive must a gel electrolyte be? A from-scratch P2D model of an anode-free cell* (2026).
https://github.com/zinovev-av/anode-free-gel-model
