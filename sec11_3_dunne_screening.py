#!/usr/bin/env python3
"""
Section 11.3-11.4 -- Dunne et al. (1996, Part 2): single-temperature screening and the
CO2/H-ZSM-5 case.  Reproduces Table 3, Table 4 and Figure 3 of the manuscript.

Route I  (isotherm):    1/n = slope of ln n vs ln P in the window n <= n_max;  E0(iso) = RT n.
Route II (calorimetry): E0(cal) = - slope of Qst vs ln n in the same window (Eq. 81).
Uncertainties: 1 sigma of the fit; for the heat the +-2 % instrumental scale declared by
Dunne et al. is added in quadrature (it cancels in the logarithmic derivative of the isotherm).
The heat of each dose is attributed to the loading at the end of the dose (the n of the table row).

Output: sec11_3_dunne_screening_output.txt, fig3_co2_hzsm5.pdf/.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dunne_data import DATA, TABLE_NO

R = 8.314e-3
HERE = os.path.dirname(os.path.abspath(__file__))
NMAX = 0.68           # mmol/g, low-coverage window of Tables 3 and 4
SCALE = 0.02          # instrumental scale of the heat (2 %)


def ols(x, y):
    A = np.c_[x, np.ones_like(x)]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    se = np.sqrt(r @ r / (len(x) - 2) / ((x - x.mean())**2).sum())
    r2 = 1 - r @ r / ((y - y.mean())**2).sum()
    return c[0], c[1], se, r2


def routes(key, nmax=NMAX):
    P, n, Q = DATA[key].T
    RT = R * (key[2] + 273.15)
    w = n <= nmax
    out = dict(npts=int(w.sum()))
    if w.sum() >= 3:
        b, a0, sb, r2 = ols(np.log(P[w]), np.log(n[w]))
        out.update(inv_n=b, se_inv_n=sb, r2_iso=r2, E_iso=RT / b, se_iso=RT * sb / b**2)
    wq = w & np.isfinite(Q)
    out["nq"] = int(wq.sum())
    if wq.sum() >= 3:
        s, q0, ss, r2q = ols(np.log(n[wq]), Q[wq])
        out.update(E_cal=-s, se_cal_rand=ss, se_cal=np.hypot(ss, SCALE * abs(s)), r2_cal=r2q)
    return out


lines = []
def say(s=""):
    print(s); lines.append(s)


say(f"Dunne et al. (1996), all 20 tables (17 adsorbate/adsorbent pairs), window n <= {NMAX} mmol/g")
say(f"{'Table':>5s} {'system':22s} {'T/C':>5s} {'pts':>4s} {'1/n':>14s} {'R2':>6s} {'E0(iso)':>13s} {'E0(cal)':>13s} {'R2':>6s}")
for key in DATA:
    o = routes(key)
    s = f"{TABLE_NO[key]:5d} {key[0] + '/' + key[1]:22s} {key[2]:5.1f} {o['npts']:4d}"
    if "inv_n" in o:
        s += f" {o['inv_n']:6.3f}+-{o['se_inv_n']:.3f} {o['r2_iso']:6.3f} {o['E_iso']:6.2f}+-{o['se_iso']:.2f}"
    else:
        s += "  (fewer than 3 points in the window)"
    if "E_cal" in o:
        s += f" {o['E_cal']:6.2f}+-{o['se_cal']:.2f} {o['r2_cal']:6.3f}"
    else:
        s += f" {'--':>13s}"
    say(s)

say("\nGroups of Table 3:")
groups = {"Henry regime": [("O2", "NaX"), ("N2", "NaX"), ("Ar", "NaX"), ("CH4", "NaX"), ("C2H6", "NaX"), ("Ar", "Na-ZSM-5")],
          "Flat/small heat << E0(iso)": [("SF6", "NaX"), ("C2H6", "Na-ZSM-5"), ("SF6", "Na-ZSM-5"), ("CH4", "Na-ZSM-5"),
                                         ("N2", "Na-ZSM-5"), ("C2H6", "H-ZSM-5"), ("SF6", "H-ZSM-5"), ("N2", "H-ZSM-5")]}
for g, members in groups.items():
    rs = [routes(k) for k in DATA if k[:2] in members]
    inv = [r["inv_n"] for r in rs]; Ei = [r["E_iso"] for r in rs]; Ec = [r["E_cal"] for r in rs if "E_cal" in r]
    say(f"  {g:28s} 1/n {min(inv):.3f}-{max(inv):.3f}   E0(iso) {min(Ei):.2f}-{max(Ei):.2f}   E0(cal) {min(Ec):+.2f} to {max(Ec):+.2f}")

say("\nWindow dependence (ceiling of the coverage window):")
for key in [("CO2", "Na-ZSM-5", 24.1), ("CO2", "H-ZSM-5", 23.9), ("CO2", "H-ZSM-5", 22.5), ("N2", "Na-ZSM-5", 21.9)]:
    for nmax in (0.68, 0.40, 0.31):
        o = routes(key, nmax)
        if "E_cal" in o and "E_iso" in o:
            d = (o["E_iso"] - o["E_cal"]) / o["E_cal"]
            say(f"  {key[0]}/{key[1]} {key[2]:.1f} C, n <= {nmax:.2f}: E0(iso) = {o['E_iso']:.2f}, E0(cal) = {o['E_cal']:.2f} "
                f"+- {o['se_cal']:.2f}  (difference {100 * d:+.0f} %, {o['nq']} heat points)")

# ------------------------------------------------------------------ Figure 3: CO2 / H-ZSM-5
keys = [("CO2", "H-ZSM-5", 23.9), ("CO2", "H-ZSM-5", 22.5)]
cols = {23.9: "#1f4e9c", 22.5: "#d9622b"}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
for key in keys:
    P, n, Q = DATA[key].T; c = cols[key[2]]; w = n <= NMAX
    o = routes(key)
    ax[0].loglog(P[w], n[w], "o", color=c, ms=5, label=f"{key[2]} °C")
    ax[0].loglog(P[~w], n[~w], "o", mfc="none", color=c, ms=5)
    b, a0, *_ = ols(np.log(P[w]), np.log(n[w]))
    xx = np.array([P[w].min(), P[w].max()]); ax[0].loglog(xx, np.exp(a0) * xx**b, "-", color=c, lw=1)
    wq = np.isfinite(Q)
    ax[1].errorbar(np.log(n[wq]), Q[wq], yerr=SCALE * Q[wq], fmt="o", color=c, ms=4, capsize=2, label=f"{key[2]} °C")
    s, q0, *_ = ols(np.log(n[w & wq]), Q[w & wq])
    xx = np.log(np.array([n[w & wq].min(), n[w & wq].max()])); ax[1].plot(xx, q0 + s * xx, "-", color=c, lw=1)
    ceil = np.linspace(0.30, 0.90, 13)
    Ei, Ec, sEi, sEc = [], [], [], []
    for cmax in ceil:
        r = routes(key, cmax); Ei.append(r["E_iso"]); sEi.append(r["se_iso"]); Ec.append(r["E_cal"]); sEc.append(r["se_cal"])
    ax[2].errorbar(ceil, Ei, yerr=sEi, fmt="-o", color=c, ms=3, capsize=2, label=f"isotherm {key[2]} °C")
    ax[2].errorbar(ceil, Ec, yerr=sEc, fmt="--s", color=c, ms=3, capsize=2, mfc="none", label=f"calorimetry {key[2]} °C")
ax[0].set_xlabel("p (Torr)"); ax[0].set_ylabel("ñ (mmol/g)"); ax[0].set_title("(a) isotherms", fontsize=10); ax[0].legend(frameon=False, fontsize=8)
ax[1].set_xlabel("ln ñ"); ax[1].set_ylabel("$q_{st}$ (kJ/mol)"); ax[1].set_title("(b) calorimetry", fontsize=10); ax[1].legend(frameon=False, fontsize=8)
ax[2].set_xlabel("window ceiling ñ (mmol/g)"); ax[2].set_ylabel("$E_0$ (kJ/mol)"); ax[2].set_title("(c) consilience", fontsize=10); ax[2].set_ylim(2.0, 4.0); ax[2].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
for a in ax:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_co2_hzsm5.pdf")); fig.savefig(os.path.join(HERE, "fig3_co2_hzsm5.png"), dpi=200)
open(os.path.join(HERE, "sec11_3_dunne_screening_output.txt"), "w").write("\n".join(lines) + "\n")
