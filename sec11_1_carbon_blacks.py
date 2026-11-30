#!/usr/bin/env python3
"""
Section 11.1 -- Heterogeneous vs homogeneous: N2 at 77 K on non-graphitized carbon black (EC N991,
Darmstadt & Roy 2001) and on graphitized carbon black (Carbopack F, Kruk et al. 1999, as reproduced by
Darmstadt & Roy).  Data: NIST ISODB (nist_carbon_blacks.py).  Backs the first two rows of Table 5.

  * local log-log slope d ln q / d ln p, with two estimators: two-point differences and a 5-point
    moving least-squares window (the data are digitized, so the two-point estimate is noisier);
  * q/p as the pressure is lowered (Henry: q/p tends to a constant; exponential tail: q/p keeps growing).
Output: sec11_1_carbon_blacks_output.txt, fig_carbon_blacks.pdf/.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nist_carbon_blacks import GRAPHITIZED, N991

HERE = os.path.dirname(os.path.abspath(__file__))
lines = []
def say(s=""):
    print(s); lines.append(s)


def two_point(d):
    x, y = np.log(d[:, 0]), np.log(d[:, 1])
    return np.sqrt(d[1:, 0] * d[:-1, 0]), np.diff(y) / np.diff(x)


def moving(d, half=2):
    x, y = np.log(d[:, 0]), np.log(d[:, 1]); m = []
    for i in range(len(x)):
        a, b = max(0, i - half), min(len(x), i + half + 1)
        m.append(np.polyfit(x[a:b], y[a:b], 1)[0])
    return d[:, 0], np.array(m)


sets = (("N991 (non-graphitized)", N991, "#d9622b"), ("graphitized (Carbopack F)", GRAPHITIZED, "#1f4e9c"))
for name, d, _ in sets:
    p2, s2 = two_point(d); p5, s5 = moving(d)
    say(f"{name}: {len(d)} points, p = {d[0,0]:.1e}-{d[-1,0]:.2f} bar")
    say(f"   minimum local slope: two-point {s2.min():.3f} (at p ~ {p2[s2.argmin()]:.3f} bar); "
        f"5-point window {s5.min():.3f} (at p = {p5[s5.argmin()]:.3f} bar)")
    say(f"   slope of the 5 most dilute points: {np.polyfit(np.log(d[:5,0]), np.log(d[:5,1]), 1)[0]:.3f}")
    say("   q/p for the 6 most dilute points: " + " ".join(f"{v:.0f}" for v in d[:6, 1] / d[:6, 0]))
    say("   maximum local slope (5-point window): " + f"{s5.max():.2f}")
say("\nReading: N991 has no plateau, its local slope never falls below ~0.17-0.20 and q/p keeps growing as p is")
say("lowered (no Henry regime in the window).  The graphitized black completes a monolayer: slope down to ~0.02-0.03,")
say("q/p roughly constant at the lowest pressures (Henry-like), with a supralinear stretch (slope > 1) before the knee.")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
for name, d, c in sets:
    ax[0].loglog(d[:, 0], d[:, 1], "o", ms=4, color=c, label=name)
    p2, s2 = two_point(d); p5, s5 = moving(d)
    ax[1].semilogx(p2, s2, ".", color=c, alpha=0.5); ax[1].semilogx(p5, s5, "-", color=c, lw=1.5, label=name)
    ax[2].loglog(d[:, 0], d[:, 1] / d[:, 0], "o-", ms=3, lw=0.8, color=c, label=name)
ax[0].set_xlabel("p (bar)"); ax[0].set_ylabel("adsorbed amount (ISODB units)"); ax[0].set_title("(a) N$_2$ at 77 K", fontsize=10)
ax[1].axhline(1, color="0.6", lw=0.7, ls=":"); ax[1].set_xlabel("p (bar)"); ax[1].set_ylabel("local slope d ln q / d ln p")
ax[1].set_title("(b) local slope (dots: two-point; line: 5-point)", fontsize=9)
ax[2].set_xlabel("p (bar)"); ax[2].set_ylabel("q / p"); ax[2].set_title("(c) Henry test", fontsize=10)
for a in ax:
    a.legend(frameon=False, fontsize=7); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_carbon_blacks.pdf")); fig.savefig(os.path.join(HERE, "fig_carbon_blacks.png"), dpi=200)
open(os.path.join(HERE, "sec11_1_carbon_blacks_output.txt"), "w").write("\n".join(lines) + "\n")
