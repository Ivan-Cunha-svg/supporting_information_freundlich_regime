# Supporting information — code

*The Freundlich regime: a Tauberian characterization and an identification protocol*

Every number in Sections 10–11 and the analytical checks of Sections 3–7 can be regenerated with the scripts below. Each script writes a `*_output.txt` file next to itself, and the outputs of the version delivered here are included.

Requirements: Python ≥ 3.10, numpy, scipy, matplotlib, mpmath. Run each script from this folder, e.g. `python3 sec10_simulation.py`.

| Script | Manuscript | What it does | Runtime |
|---|---|---|---|
| `verify_theory.py` | Sections 3–7, Appendices A–D | Numerical checks of K_F for the step, Langmuir, Hill and Tóth kernels (Eqs. 10–13); the Lerch form of the exact Langmuir coverage (Eq. 100); Φ/(AE₀θ) → E₀ (Theorem 5.1); ∂Q_st/∂ln θ = −E₀ and Λ(T) (Eqs. 42, 45). It also checks the integral quantities in the Myers/Everett convention. | ~10 s |
| `sec10_simulation.py` | Section 10, Table 1 | Monte Carlo assessment of the identification protocol (see below). | ~2 s |
| `nist_carbon_blacks.py`, `sec11_1_carbon_blacks.py` | Section 11.1, Table 5 (first two rows) | N₂ at 77 K on carbon black EC N991 and on graphitized carbon black, from NIST ISODB. Computes the local log-log slope with two estimators and the Henry test q/p. | ~2 s |
| `sec11_2_chars.py` | Section 11.2, Table 2, Figure 2 | N₂ on bone chars: 1/n in the authors' windows, E₀ = RTn, spread of E₀ at common ceilings, and the F test of 1/n ∝ T. | ~2 s |
| `dunne_data.py` | Section 11.3 | Tables 4–23 of Dunne et al. (1996, Part 2), transcribed. | — |
| `sec11_3_dunne_screening.py` | Section 11.3–11.4, Tables 3–4, Figure 3 | Single-temperature screening of the 20 data sets (17 systems), the window dependence, and CO₂/H-ZSM-5. | ~2 s |
| `sec11_3_N2_NaZSM5.py` | Section 11.3 (complement) | N₂/Na-ZSM-5: a near-perfect power law that calorimetry rejects. Includes the exact-model and dual-site checks. | ~1 min |
| `sec11_5_paclitaxel.py` | Section 11.5 | Refit of Kim & Kim (2019): 1/n decreases with T, and the data are far from the dilute window. | <1 s |
| `graphical_abstract/figA.py`, `figB.py` | TOC graphic, summary figure | Graphical abstract and a 4:5 summary figure. | ~3 s |

## What each script reproduces

| Manuscript item | Reproduced values |
|---|---|
| Table 2 (chars) | 1/n, E₀, spreads, F(2,7) = 1.01 (p = 0.41) and F(2,11) = 0.04 (p = 0.96). |
| Table 3 (Dunne screening) | 1/n, E₀(iso) and E₀(cal) of every data set, and the ranges of each group. |
| Table 4 (CO₂/H-ZSM-5) | All entries, including the 6 % and 13 % at n ≤ 0.40 and E₀ = 4.37 / 3.49 kJ/mol for CO₂/Na-ZSM-5 at n ≤ 0.31. |
| Section 11.5 (paclitaxel) | 1/n at each temperature, d(1/n)/dT and the coverage range. |
| Section 11.1 (carbon blacks) | Minimum local log-log slope and the Henry test q/p. The ISODB data are digitized, so both slope estimators are reported: two-point differences (0.02 for the graphitized black, 0.17 for N991) and a 5-point moving window (0.03 and 0.20). |

## Section 10: simulation

`sec10_simulation.py` implements the design of Section 10:

- 9 temperatures over 283–373 K;
- 5 concentrations per temperature, with z ∈ [10⁻⁴, 10⁻²];
- 5 % lognormal noise;
- E₀ = 8 kJ/mol;
- 2000 replicates per system, with a fixed seed;
- calorimetric standard error 0.4 kJ/mol.

The isotherms of the heterogeneous systems use the exact Langmuir-kernel solution (Eq. 100). The script's header lists every system and the implementation of each protocol step:

- In X1, E₀ decreases linearly by 18 % over the temperature range.
- The calorimetric estimate is taken at the central temperature and centred on the slope −∂Q_st/∂ln θ that each system implies. This slope is E₀ for F1 and F2, E₀ − T dE₀/dT for X1, and 0 for X3, whose isosteric heat is flat in ln θ.
- The homogeneous systems use a pre-exponential factor of 0.03 (and 15 kJ/mol for the Hill systems). This affects only their Step 1.

The output reproduces Table 1. The Monte Carlo standard error of a pass rate is about 0.7 percentage points at 90 %.
