#!/usr/bin/env python3
"""
sec10_simulation.py
Section 10 -- Monte Carlo assessment of the identification protocol (Section 9); Table 1.

Design (Section 10):
  * 9 temperatures, 283-373 K (equally spaced); 5 concentrations per temperature,
    z = C/C0 log-spaced over [1e-4, 1e-2]; C0 = 1 (arbitrary units);
  * multiplicative (lognormal) noise, 5 % relative deviation;
  * heterogeneous systems with spectral width E0 = 8 kJ/mol; isotherms computed with the exact
    exponential-tail solution for the Langmuir kernel (Eq. 100);
  * 2000 replicates per system, fixed seed;
  * calorimetric route: one independent estimate of E0 (standard error 0.4 kJ/mol) at the central
    temperature, centred on the slope -dQst/dln(theta) = R T^2 beta'/beta^2 implied by each system
    (E0 for F1 and F2; E0 - T dE0/dT for X1; 0 for X3, whose isosteric heat is flat in ln(theta)).

Systems:
  H1-H3  Langmuir, K = A exp(E_b/RT), E_b = 10, 15, 20 kJ/mol, A = 0.03
  H4-H5  cooperative Hill, (Kz)^m / (1 + (Kz)^m), m = 2, 3, K = A exp(15 kJ/mol / RT)
  F1     exponential tail, 1/n = RT/E0
  F2     F1 times the slowly varying factor [(1/n) ln(C0/C)]^gamma, gamma = 0.4
  X1     exponential tail with E0 drifting linearly by 18 % over the range, E0(T) = 8 (1 - 0.18 t), t = (T - 283)/90
  X2     1/n decreasing with T (mirror of F1)
  X3     1/n independent of T

Protocol (Section 9.3), alpha = 0.05:
  Step 1  1/n_j from the log-log slope at each temperature; one-sided t test that d(1/n)/dT > 0.
  Step 2  slope of ln(q/C) on the three most dilute points significantly negative at every temperature
          (residual variance pooled from the per-temperature fits).
  Step 3  global fit of Eq. (80) with the gamma*h column; F test of affine-in-T slopes against free slopes;
          E0 = R/phi from Eq. (80).
  Step 4  |E0(iso) - E0(cal)| <= 1.96 sqrt(se_iso^2 + 0.4^2).
Output: sec10_simulation_output.txt
"""
import os
import numpy as np
from scipy import stats

R = 8.314e-3                      # kJ/(mol K)
T = np.linspace(283.0, 373.0, 9)  # K
Z = np.logspace(-4, -2, 5)        # z = C/C0
X = np.log(Z)                     # ln C (C0 = 1)
H = np.log(np.log(1.0 / Z))       # h(C) = ln ln(C0/C), slowly varying column of Eq. (80)
E0 = 8.0                          # kJ/mol
GAMMA = 0.4
SIGMA = 0.05                      # lognormal noise (relative deviation)
SE_CAL = 0.4                      # kJ/mol
A_HOM = 0.03                      # pre-exponential factor of the homogeneous systems
E_HILL = 15.0                     # kJ/mol
ALPHA = 0.05
NREP = 2000
SEED = 20260724
TMID = 0.5 * (T[0] + T[-1])


def theta_exp_langmuir(z, beta):
    """Exact coverage for an exponential tail (E >= 0) with the Langmuir kernel (Eq. 100):
    theta = beta [ pi z^beta / sin(pi beta) - z Phi_L(-z, 1, 1 - beta) ]."""
    z = np.asarray(z, float)[None, :]
    b = np.asarray(beta, float)[:, None]
    k = np.arange(60)[:, None, None]
    lerch = ((-z[None])**k / (k + 1.0 - b[None])).sum(0)
    return b * (np.pi * z**b / np.sin(np.pi * b) - z * lerch)


def systems():
    """{key: (label, type, ln theta [9, 5], calorimetric E0 at each temperature [9])}"""
    RT = R * T
    t = (T - T[0]) / (T[-1] - T[0])
    out = {}
    for key, Eb in (("H1", 10.0), ("H2", 15.0), ("H3", 20.0)):
        K = A_HOM * np.exp(Eb / RT)[:, None]
        out[key] = (f"Langmuir (E_b = {Eb:.0f} kJ/mol)", "homog.", np.log(K * Z / (1 + K * Z)), np.zeros(9))
    for key, m in (("H4", 2), ("H5", 3)):
        K = A_HOM * np.exp(E_HILL / RT)[:, None]
        out[key] = (f"Hill m = {m} (cooperative)", "homog.", np.log((K * Z)**m / (1 + (K * Z)**m)), np.zeros(9))
    beta = RT / E0
    lnth = np.log(theta_exp_langmuir(Z, beta))
    out["F1"] = ("Freundlich pure exp.", "heter.", lnth, np.full(9, E0))
    out["F2"] = ("Freundlich + log (gamma)", "heter.",
                 lnth + GAMMA * np.log(beta[:, None] * np.log(1 / Z)[None, :]), np.full(9, E0))
    E0T, dE0dT = E0 * (1 - 0.18 * t), -E0 * 0.18 / (T[-1] - T[0])
    out["X1"] = ("Heterog., E0 drifts w/ T", "heter.", np.log(theta_exp_langmuir(Z, RT / E0T)), E0T - T * dE0dT)
    bX2 = R * (T[0] + T[-1] - T) / E0
    out["X2"] = ("Heterog., reversed sign", "heter.", np.log(theta_exp_langmuir(Z, bX2)),
                 R * T**2 * (-R / E0) / bX2**2)
    out["X3"] = ("Heterog., flat exponent", "heter.", np.log(theta_exp_langmuir(Z, np.full(9, R * TMID / E0))),
                 np.zeros(9))
    return out


def _design(kind):
    """Design matrices over the 45 points (temperature-major): intercepts a_j, slopes, gamma*h column."""
    nT, nz = len(T), len(Z)
    I = np.kron(np.eye(nT), np.ones((nz, 1)))
    lnC = np.tile(X, nT)[:, None]
    TlnC = (np.repeat(T, nz) * np.tile(X, nT))[:, None]
    slopes = {"free": [I * lnC], "affine": [TlnC, lnC], "eq80": [TlnC]}[kind]
    return np.hstack([I] + slopes + [np.tile(H, nT)[:, None]])


XF, XA, XE = _design("free"), _design("affine"), _design("eq80")
HF, HA, HE = (Xd @ np.linalg.pinv(Xd) for Xd in (XF, XA, XE))
PE = np.linalg.pinv(XE)


def run_protocol(lnq, E0cal, rng):
    """lnq [nrep, 9, 5]; returns cumulative pass arrays for Steps 1-4."""
    nrep, nT, nz = lnq.shape
    # Step 1
    xc = X - X.mean(); Sxx = (xc**2).sum()
    s = (lnq * xc).sum(-1) / Sxx
    res = lnq - lnq.mean(-1, keepdims=True) - s[..., None] * xc
    s2_pool = (res**2).sum((-1, -2)) / (nT * (nz - 2))
    Tc = T - T.mean(); STT = (Tc**2).sum()
    b = (s * Tc).sum(-1) / STT
    rb = s - s.mean(-1, keepdims=True) - b[:, None] * Tc
    p1 = b / np.sqrt((rb**2).sum(-1) / (nT - 2) / STT) > stats.t.ppf(1 - ALPHA, nT - 2)
    # Step 2
    xd = X[:3]; xdc = xd - xd.mean(); Sdd = (xdc**2).sum()
    sd = ((lnq[..., :3] - xd) * xdc).sum(-1) / Sdd
    p2 = (sd / np.sqrt(s2_pool / Sdd)[:, None] < -stats.t.ppf(1 - ALPHA, nT * (nz - 2))).all(-1)
    # Step 3
    Y = lnq.reshape(nrep, -1)
    rss = {k: ((Y - Y @ Hm.T)**2).sum(-1) for k, Hm in (("f", HF), ("a", HA), ("e", HE))}
    rf, ra, re_ = (np.linalg.matrix_rank(M) for M in (XF, XA, XE))
    F = ((rss["a"] - rss["f"]) / (rf - ra)) / (rss["f"] / (Y.shape[1] - rf))
    p3 = stats.f.sf(F, rf - ra, Y.shape[1] - rf) > ALPHA
    phi = (Y @ PE.T)[:, nT]
    se_phi = np.sqrt(rss["e"] / (Y.shape[1] - re_) * np.linalg.pinv(XE.T @ XE)[nT, nT])
    with np.errstate(divide="ignore", invalid="ignore"):
        E_iso, se_iso = R / phi, R * se_phi / phi**2
    # Step 4
    Ecal = E0cal[nT // 2] + SE_CAL * rng.standard_normal(nrep)
    p4 = (np.abs(E_iso - Ecal) <= stats.norm.ppf(1 - ALPHA / 2) * np.sqrt(se_iso**2 + SE_CAL**2)) \
         & np.isfinite(E_iso) & (E_iso > 0)
    c1 = p1; c2 = c1 & p2; c3 = c2 & p3
    return c1, c2, c3, c3 & p4


def simulate():
    rng = np.random.default_rng(SEED)
    rows = []
    for key, (label, typ, lnth, E0cal) in systems().items():
        lnq = lnth[None] + SIGMA * rng.standard_normal((NREP,) + lnth.shape)
        rows.append((key, label, typ) + tuple(100.0 * c.mean() for c in run_protocol(lnq, E0cal, rng)))
    return rows


if __name__ == "__main__":
    rows = simulate()
    out = [f"Table 1: cumulative pass rate (%) per step; {NREP} replicates per system, seed {SEED}",
           f"{'System':4s} {'':28s} {'type':7s} {'Step 1':>7s} {'Step 2':>7s} {'Step 3':>7s} {'Step 4':>7s}"]
    out += [f"{r[0]:4s} {r[1]:28s} {r[2]:7s} {r[3]:7.1f} {r[4]:7.1f} {r[5]:7.1f} {r[6]:7.1f}" for r in rows]
    out.append("Monte Carlo standard error of a pass rate p: sqrt(p(1-p)/2000), e.g. 0.7 at p = 90 %.")
    txt = "\n".join(out); print(txt)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sec10_simulation_output.txt"), "w").write(txt + "\n")
