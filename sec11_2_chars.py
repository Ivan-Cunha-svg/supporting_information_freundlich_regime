#!/usr/bin/env python3
"""
Section 11.2 -- N2 on bone chars: Freundlich windows and the thermal test of the exponent.
Reproduces Table 2 and Figure 2 of the manuscript.

Data: Lopez-Gonzalez, Carpenter & Deitz, J. Res. NBS 55(1), 11 (1955), Tables 1 (char 2) and 2 (char 27).
  * 1/n: OLS of ln V on ln(p/p0) in the window declared linear by the authors; E0 = RT n.
  * Spread of E0 among temperatures, (E0max - E0min)/E0min, at the common ceilings p/p0 <= 1e-3 and 3e-3.
  * F test of the thermal law through the origin, 1/n_j = (R/E0) T_j (one common E0, free intercepts),
    against free slopes per temperature (pooled points of the declared windows).
Output: sec11_2_chars_output.txt, fig2_char_reanalysis.pdf/.png
"""
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter

R = 8.314e-3  # kJ/(mol K)
HERE = os.path.dirname(os.path.abspath(__file__))

# {T[K]: [(p/p0, V[ml STP/g]), ...]}
char2 = {   # bone char (Table 1)
    69.5: [(6.72e-6, 9.05), (5.33e-5, 11.76), (3.27e-4, 14.80), (5.26e-3, 21.48),
           (1.87e-2, 24.63), (4.18e-2, 27.00), (5.72e-2, 27.96), (9.63e-2, 30.22),
           (0.1215, 31.69), (0.1634, 33.40), (0.2197, 35.95), (0.2725, 38.36),
           (0.3493, 42.15), (0.4401, 47.50), (0.5209, 53.54), (0.6847, 73.90)],
    77.7: [(1.28e-7, 3.60), (2.21e-6, 6.23), (2.05e-5, 8.69), (2.67e-4, 11.16),
           (3.09e-4, 12.60), (6.97e-4, 14.71), (8.30e-4, 15.10), (2.54e-3, 17.96),
           (6.72e-3, 20.39), (1.43e-2, 22.41), (3.63e-2, 24.92), (5.09e-2, 26.11),
           (6.93e-2, 27.30), (9.14e-2, 29.10), (0.1323, 30.41), (0.1785, 32.38),
           (0.3942, 41.70), (0.5822, 53.68)],
    90.0: [(1.63e-7, 3.00), (1.23e-6, 4.25), (5.63e-6, 5.50), (6.33e-5, 7.44),
           (6.22e-4, 11.76), (3.25e-3, 15.77), (0.0157, 20.33), (0.0519, 24.15),
           (0.0937, 26.53), (0.1319, 28.24), (0.1984, 30.83), (0.2811, 34.02),
           (0.3131, 35.15)],
}
char27 = {  # bone char, high density (Table 2)
    72.2: [(3.83e-6, 1.76), (5.53e-5, 2.47), (5.31e-4, 3.42), (8.39e-3, 5.00),
           (0.0272, 5.81), (0.0707, 6.69), (0.0920, 7.03), (0.1396, 7.63),
           (0.1904, 8.27), (0.3496, 10.21), (0.3982, 10.82), (0.5531, 13.23),
           (0.6162, 14.47), (0.6780, 16.25), (0.7774, 20.39), (0.8474, 26.63),
           (0.9212, 39.53), (0.9574, 53.64)],
    77.7: [(1.68e-7, 0.90), (8.31e-7, 1.28), (3.36e-6, 1.60), (2.90e-5, 2.00),
           (3.19e-4, 2.88), (4.67e-4, 3.01), (1.46e-3, 3.68), (4.23e-3, 4.31),
           (0.0153, 5.16), (0.0362, 5.80), (0.0748, 6.48), (0.1481, 7.40),
           (0.2205, 7.80), (0.2945, 8.57), (0.3515, 9.20), (0.4194, 9.96),
           (0.5654, 11.88), (0.7934, 17.69), (0.8724, 22.52)],
    90.0: [(8.05e-8, 0.553), (4.66e-6, 1.28), (1.81e-5, 1.48), (2.64e-5, 1.59),
           (1.11e-4, 1.91), (3.20e-4, 2.19), (6.73e-4, 2.65), (9.87e-4, 2.95),
           (3.34e-3, 3.68), (7.51e-3, 4.23), (0.0116, 4.54), (0.0170, 4.83),
           (0.0232, 5.08), (0.0283, 5.25), (0.0331, 5.38), (0.0383, 5.51),
           (0.0445, 5.65), (0.0597, 5.94), (0.0923, 6.43), (0.1147, 6.69),
           (0.1482, 7.07), (0.1979, 7.60), (0.2972, 8.57), (0.3075, 8.79)],
}
# Ceilings (p/p0) of the ranges that the authors declare linear in log-log
ceil2 = {69.5: 6e-3, 77.7: 5e-4, 90.0: 4e-4}
ceil27 = {72.2: 3e-2, 77.7: 5e-4, 90.0: 4e-4}


def window(data_T, ceil):
    pts = sorted((p, v) for p, v in data_T if p <= ceil)
    return np.log([p for p, v in pts]), np.log([v for p, v in pts])


def fit_window(data_T, ceil):
    x, y = window(data_T, ceil)
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept, np.exp(x.min())


def through_origin_E0(inv_by_T):
    Ts = np.array(sorted(inv_by_T)); inv = np.array([inv_by_T[t] for t in Ts])
    s = np.sum(Ts * inv) / np.sum(Ts * Ts)          # 1/n = s T
    return R / s, s


def f_test(data, ceil):
    """Free slope per temperature vs common slope phi*T_j (intercepts free in both)."""
    Ts = sorted(data); xs, ys = zip(*(window(data[T], ceil[T]) for T in Ts))
    J, N = len(Ts), sum(len(x) for x in xs)
    rss_free = 0.0
    for x, y in zip(xs, ys):
        c = np.polyfit(x, y, 1); rss_free += ((y - np.polyval(c, x))**2).sum()
    A, Y = [], []
    for j, (x, y, T) in enumerate(zip(xs, ys, Ts)):
        for xi, yi in zip(x, y):
            row = np.zeros(J + 1); row[j] = 1.0; row[J] = T * xi; A.append(row); Y.append(yi)
    A, Y = np.array(A), np.array(Y)
    c, *_ = np.linalg.lstsq(A, Y, rcond=None); rss_r = ((Y - A @ c)**2).sum()
    df1, df2 = J - 1, N - 2 * J
    F = ((rss_r - rss_free) / df1) / (rss_free / df2)
    return F, df1, df2, stats.f.sf(F, df1, df2), R / c[J]


def spread(data, cmax):
    E = []
    for T in sorted(data):
        x, y = window(data[T], cmax); E.append(R * T / np.polyfit(x, y, 1)[0])
    E = np.array(E)
    return (E.max() - E.min()) / E.min(), E


lines = []
def say(s=""):
    print(s); lines.append(s)


for name, data, ceil in (("char 2", char2, ceil2), ("char 27", char27, ceil27)):
    say(f"{name}")
    inv = {}
    for T in sorted(data):
        s, _, _ = fit_window(data[T], ceil[T]); inv[T] = s
        say(f"   T = {T:5.1f} K  window p/p0 <= {ceil[T]:.0e}  ({len(window(data[T], ceil[T])[0])} pts):  1/n = {s:.3f}   E0 = RTn = {R*T/s:.2f} kJ/mol")
    E0o, _ = through_origin_E0(inv)
    F, d1, d2, p, E0F = f_test(data, ceil)
    say(f"   through-origin fit of 1/n_j vs T_j: E0 = {E0o:.2f} kJ/mol;  pooled fit: E0 = {E0F:.2f} kJ/mol")
    for cm in (1e-3, 3e-3):
        sp, E = spread(data, cm)
        say(f"   common ceiling p/p0 <= {cm:.0e}: E0 = " + ", ".join(f"{e:.2f}" for e in E) + f"  -> spread {100*sp:.0f} %")
    say(f"   F test (1/n proportional to T): F({d1}, {d2}) = {F:.2f}, p = {p:.2f}\n")

# ------------------------------------------------------------------ Figure 2
rcParams.update({"font.family": "serif", "font.size": 10, "mathtext.fontset": "dejavuserif",
                 "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in"})
col2 = {69.5: "#f5b7b1", 77.7: "#cd6155", 90.0: "#7b241c"}
col27 = {72.2: "#a9cce3", 77.7: "#5499c7", 90.0: "#1a5276"}
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.36, wspace=0.28)
axA, axB, axC = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])


def panel(ax, data, ceil, colors, title):
    inv = {}
    for T in sorted(data):
        c = colors[T]; p = np.array([q for q, v in data[T]]); v = np.array([v for q, v in data[T]])
        ax.plot(p, v, ls="none", marker="o", mfc=c, mec="black", mew=0.5, ms=5, label=f"{T} K", zorder=3)
        s, b, pmin = fit_window(data[T], ceil[T]); inv[T] = s
        xx = np.array([pmin, ceil[T]]); ax.plot(xx, np.exp(b) * xx**s, "-", color=c, lw=1.4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10.0)); ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(5e-8, 1.3); ax.set_ylim(0.4, 90)
    ax.set_xlabel(r"relative pressure $p/p_0$"); ax.set_ylabel(r"$V$ (ml STP/g)")
    ax.set_title(title, fontsize=10); ax.legend(frameon=False, fontsize=8, loc="lower right")
    return inv


inv2 = panel(axA, char2, ceil2, col2, "(a) char 2 (bone char)")
inv27 = panel(axB, char27, ceil27, col27, "(b) char 27 (bone char)")
E27, s27 = through_origin_E0(inv27); E2, s2 = through_origin_E0(inv2)
Tl = np.array([0, 95])
axC.plot(Tl, s27 * Tl, "-", color="#1a5276", lw=1.2, label=f"char 27:  $E_0={E27:.2f}$ kJ/mol")
axC.plot(Tl, s2 * Tl, "--", color="#7b241c", lw=1.2, label=f"char 2:  $E_0\\approx{E2:.1f}$ kJ/mol")
for inv, cols in ((inv27, col27), (inv2, col2)):
    for T in sorted(inv):
        axC.plot(T, inv[T], "o", mfc=cols[T], mec="black", mew=0.6, ms=7)
axC.set_xlim(0, 95); axC.set_ylim(0, 0.185)
axC.set_xlabel(r"temperature $T$ (K)"); axC.set_ylabel(r"$1/n$")
axC.set_title(r"(c) thermal signature:  $1/n = RT/E_0$", fontsize=10); axC.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.savefig(os.path.join(HERE, "fig2_char_reanalysis.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "fig2_char_reanalysis.png"), dpi=150, bbox_inches="tight")
open(os.path.join(HERE, "sec11_2_chars_output.txt"), "w").write("\n".join(lines) + "\n")
