#!/usr/bin/env python3
"""
Section 11.3 (complement) -- N2 on Na-ZSM-5 (Dunne et al. 1996, Table 17, 21.9 C): the best power
law of the whole set, rejected by calorimetry.  Not a separate table of the manuscript; it backs the
'Flat/small heat << E0(iso)' row of Table 3 and can be cited as a didactic counterexample.

  * isotherm: 1/n and E0(iso) = RTn as the window ceiling is lowered;
  * calorimetry: E0(cal) = -dQst/dln n with the declared sigma_Q = 0.5 kJ/mol;
  * exact model (exponential tail + Langmuir kernel) fitted to the isotherm: predicted shape of Qst;
  * dual-site Langmuir fitted jointly to isotherm and heat (free, and with n_A = 0.5 mmol/g Na+).
Output: sec11_3_N2_NaZSM5_output.txt, figS_N2_NaZSM5.pdf/.png
"""
import os
import numpy as np
import mpmath as mp
from scipy.optimize import least_squares, brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dunne_data import DATA

HERE = os.path.dirname(os.path.abspath(__file__))
P, n, Q = DATA[("N2", "Na-ZSM-5", 21.9)].T
R = 8.314e-3; T = 273.15 + 21.9; RT = R * T; sQ = 0.5
lines = []
def say(s=""):
    print(s); lines.append(s)


def wfit(x, y, s=None):
    A = np.c_[x, np.ones_like(x)]; c = np.linalg.lstsq(A, y, rcond=None)[0]
    s2 = ((y - A @ c)**2).sum() / (len(x) - 2) if s is None else s**2
    return c, np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0])


say("Window scan (first k points)")
ceil, Ei, dEi, Ec, dEc = [], [], [], [], []
for k in range(4, 11):
    (b, _), db = wfit(np.log(P[:k]), np.log(n[:k])); (s, _), ds = wfit(np.log(n[:k]), Q[:k], sQ)
    ceil.append(n[k-1]); Ei.append(RT / b); dEi.append(RT / b**2 * db); Ec.append(-s); dEc.append(ds)
    say(f"  n <= {n[k-1]:.3f}: 1/n = {b:.3f}  E0(iso) = {RT/b:.2f} +- {RT/b**2*db:.2f}   E0(cal) = {-s:.2f} +- {ds:.2f}")
(sh, _), dsh = wfit(np.log(P[:5]), np.log(n[:5] / P[:5]))
say(f"Henry check, slope of ln(n/P) vs ln P (5 most dilute points): {sh:.3f} +- {dsh:.3f}")
say("local log-log slopes: " + " ".join(f"{v:.3f}" for v in np.diff(np.log(n)) / np.diff(np.log(P))))
say("local dQst/dln n:     " + " ".join(f"{v:.2f}" for v in np.diff(Q) / np.diff(np.log(n))))


def theta_exact(z, b):
    f = lambda w: w**(-b - 1) * z * w / (1 + z * w)
    return float(b * mp.quad(f, [1, mp.inf]))


def model(p):
    nm, lP0, b = p
    return np.array([nm * theta_exact(Pi / np.exp(lP0), b) for Pi in P])


res = least_squares(lambda p: np.log(model(p)) - np.log(n), [1.0, np.log(5000), 0.8],
                    bounds=([0.05, np.log(50), 0.3], [20, np.log(1e7), 0.99]))
nm, lP0, b = res.x; E0 = RT / b
say(f"\nExact exponential-tail + Langmuir fit to the isotherm: n_m = {nm:.2f} mmol/g, P0 = {np.exp(lP0):.0f} Torr, "
    f"beta = {b:.3f} (E0 = {E0:.2f} kJ/mol); rms(ln n) = {np.sqrt(np.mean(res.fun**2)):.4f}")
z_of = lambda th, bb: brentq(lambda lz: theta_exact(np.exp(lz), bb) - th, -40, 10)
dT = 0.5; Qm = []
for ni in n:
    th = ni / nm; lz = z_of(th, b); lz2 = z_of(th, R * (T + dT) / E0)
    Qm.append(-RT * lz + T * (R * (T + dT) * lz2 - RT * lz) / dT)
Qm = np.array(Qm); Qm += np.mean(Q - Qm)
say("  predicted Qst shape (offset matched): " + " ".join(f"{v:.2f}" for v in Qm))
say("  measured  Qst:                        " + " ".join(f"{v:.2f}" for v in Q))
say("  -> the model predicts a convex Qst(ln n); the data are concave.")


def dsl(p):
    nA, lbA, nB, lbB, QA, QB = p; bA, bB = np.exp(lbA), np.exp(lbB)
    a = nA * bA * P / (1 + bA * P); c = nB * bB * P / (1 + bB * P)
    da = nA * bA / (1 + bA * P)**2; dc = nB * bB / (1 + bB * P)**2
    return a + c, (QA * da + QB * dc) / (da + dc)


def resid(p):
    m, q = dsl(p); return np.r_[(np.log(m) - np.log(n)) / 0.006, (q - Q) / sQ]


r1 = least_squares(resid, [0.5, np.log(1/300), 3, np.log(1/1e5), 24, 17],
                   bounds=([0.05, -15, 0.1, -20, 15, 5], [3, 0, 30, -3, 35, 30]))
say(f"\nDual-site Langmuir, free: chi2/dof = {np.sum(r1.fun**2)/(20-6):.2f}; Qst fit: " + " ".join(f"{v:.2f}" for v in dsl(r1.x)[1]))
r2 = least_squares(lambda p: resid([0.5, p[0], p[1], p[2], p[3], 17.6]), [np.log(1/2000), 2, np.log(1/1e5), 24],
                   bounds=([-15, 0.1, -20, 15], [0, 30, -3, 35]))
say(f"Dual-site Langmuir, n_A = 0.5 mmol/g (Na+), Q_B = 17.6 kJ/mol (N2/silicalite): chi2/dof = {np.sum(r2.fun**2)/(20-4):.1f}")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
a = ax[0]; a.loglog(P, n, "o", color="#2a78d6"); c = np.polyfit(np.log(P), np.log(n), 1)
a.loglog(P, np.exp(np.polyval(c, np.log(P))), color="0.3", lw=1)
a.set_xlabel("p (Torr)"); a.set_ylabel("n (mmol/g)"); a.set_title(f"(a) isotherm, 21.9 °C: 1/n = {c[0]:.2f}", fontsize=10)
a = ax[1]; a.errorbar(np.log(n), Q, yerr=sQ, fmt="o", color="#eb6834", capsize=2)
x = np.log(n); a.plot(x, Q[0] - Ei[-1] * (x - x[0]), "--", color="#2a78d6", label=f"slope −E₀(iso) = −{Ei[-1]:.1f}")
a.set_xlabel("ln n"); a.set_ylabel("$Q_{st}$ (kJ/mol)"); a.legend(frameon=False, fontsize=8); a.set_title("(b) calorimetric heat", fontsize=10)
a = ax[2]; a.errorbar(ceil, Ei, yerr=dEi, fmt="o-", color="#2a78d6", capsize=2, label="isotherm")
a.errorbar(ceil, Ec, yerr=dEc, fmt="s--", color="#eb6834", capsize=2, label="calorimetry")
a.set_xlabel("window ceiling n (mmol/g)"); a.set_ylabel("$E_0$ (kJ/mol)"); a.legend(frameon=False, fontsize=8); a.set_title("(c) $E_0$ vs window", fontsize=10)
for a in ax:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figS_N2_NaZSM5.pdf")); fig.savefig(os.path.join(HERE, "figS_N2_NaZSM5.png"), dpi=200)
open(os.path.join(HERE, "sec11_3_N2_NaZSM5_output.txt"), "w").write("\n".join(lines) + "\n")
