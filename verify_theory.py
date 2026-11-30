#!/usr/bin/env python3
"""
Numerical checks of the analytical results of Sections 3-7 and Appendices A-D.

  1. Freundlich prefactor K_F = beta M[F](-beta) for the step, Langmuir, Hill and Toth kernels
     (Eqs. 10-13) against direct quadrature of the spectral integral at small z.
  2. Exact coverage for the Langmuir kernel in terms of the Lerch transcendent (Eq. 100) against
     the spectral integral.
  3. Surface potential: Phi/(A E0 theta) -> E0 as z -> 0 for every kernel (Theorem 5.1, Eq. 27).
  4. Isosteric heat: d Qst / d ln(theta) -> -E0 (Eq. 45) and the closed form of Lambda(T) for the
     Langmuir kernel (Eq. 42), by numerical Clausius-Clapeyron.
  5. Integral quantities in the Myers/Everett convention (immersion quantities, reference = bulk
     at equilibrium):  T dPhi/dT|_C - Phi = - A E0 int_0^theta Qst dtheta'  (exact identity),
     and, per mole, g = -E0, h = -E0 - Qst, T s = -Qst in the Freundlich regime.
Units: kJ/mol; A = 1; C0 taken independent of T (Delta H0 = 0) unless stated.
Output: verify_theory_output.txt
"""
import os
import numpy as np
import mpmath as mp
from scipy import integrate, optimize, special

R = 8.314e-3
E0 = 8.0
HERE = os.path.dirname(os.path.abspath(__file__))
lines = []
def say(s=""):
    print(s); lines.append(s)

# kernels written as functions of u = ln x (numerically stable)
KERNELS = {
    "step":      (lambda u: 1.0 if u > 0 else 0.0, lambda b: 1.0),
    "Langmuir":  (lambda u: special.expit(u), lambda b: np.pi * b / np.sin(np.pi * b)),
    "Hill m=2":  (lambda u: special.expit(2 * u), lambda b: np.pi * b / (2 * np.sin(np.pi * b / 2))),
    "Toth k=2":  (lambda u: (1 + np.exp(-2 * u))**-0.5 if u > -300 else 0.0,
                  lambda b: b / 2 * special.beta((1 - b) / 2, 0.5 - (1 - b) / 2)),
}


def theta_num(F, z, T, E0=E0):
    """(1/(A E0)) int_0^inf A e^{-E/E0} F(z e^{E/RT}) dE, written with u = ln z + E/RT:
    theta = beta z^beta int_{ln z}^inf e^{-beta u} F(e^u) du."""
    b = R * T / E0; lz = np.log(z)
    f = lambda u: np.exp(-b * u) * F(u)
    pts = [p for p in (0.0,) if p > lz]
    val = integrate.quad(f, lz, 0.0, limit=400)[0] if lz < 0 else 0.0
    val += integrate.quad(f, max(lz, 0.0), np.inf, limit=400)[0]
    return b * z**b * val


def theta_lerch(z, b):
    if z < 0.5:                                    # fast convergent series
        k = np.arange(80)
        return float(b * (np.pi * z**b / np.sin(np.pi * b) - z * np.sum((-z)**k / (k + 1 - b))))
    return float(mp.re(b * (mp.pi * mp.power(z, b) / mp.sin(mp.pi * b) - z * mp.lerchphi(-z, 1, 1 - b))))


# 1 -----------------------------------------------------------------------------------------
say("1. K_F = beta M[F](-beta): closed form vs quadrature (theta / z^beta at z = 1e-8)")
for T in (250.0, 300.0, 400.0):
    b = R * T / E0
    for name, (F, KF) in KERNELS.items():
        z = 1e-8
        num = theta_num(F, z, T) / z**b
        say(f"   T = {T:5.0f} K  beta = {b:.3f}  {name:9s}  closed {KF(b):.5f}   quadrature {num:.5f}")

# 2 -----------------------------------------------------------------------------------------
say("\n2. Exact Langmuir coverage (Lerch form, Eq. 100) vs spectral integral")
F = KERNELS["Langmuir"][0]
for T in (250.0, 300.0, 400.0):
    b = R * T / E0
    for z in (1e-6, 1e-3, 1e-1, 1.0, 10.0):
        say(f"   beta = {b:.3f}  z = {z:7.0e}  Lerch {theta_lerch(z, b):.8f}   integral {theta_num(F, z, T):.8f}")

# 3 -----------------------------------------------------------------------------------------
say("\n3. Phi/(A E0 theta) -> E0 (Theorem 5.1); Phi = A E0 RT int_0^z theta dln z'")
T = 300.0; b = R * T / E0
for name, (F, KF) in KERNELS.items():
    for z in (1e-6, 1e-3, 1e-2):
        phi = R * T * integrate.quad(lambda lz: theta_num(F, np.exp(lz), T), np.log(z) - 60, np.log(z), limit=200)[0]
        say(f"   {name:9s} z = {z:5.0e}:  Phi/(A E0 theta) = {phi / theta_num(F, z, T):.4f}   (E0 = {E0})")

# 4 -----------------------------------------------------------------------------------------
say("\n4. Isosteric heat, Langmuir kernel: Qst = R T^2 (d ln z / dT)_theta (C0 independent of T)")
def z_at(theta, T):
    b = R * T / E0
    return np.exp(optimize.brentq(lambda lz: theta_lerch(np.exp(lz), b) - theta, -400, 5, xtol=1e-13))
def Qst(theta, T, dT=0.01):
    return R * T**2 * (np.log(z_at(theta, T + dT)) - np.log(z_at(theta, T - dT))) / (2 * dT)
T = 300.0; b = R * T / E0
Lam = E0 * (np.pi * b / np.tan(np.pi * b) - np.log(np.sin(np.pi * b) / (np.pi * b)) - 1)
for th in (1e-4, 1e-3, 1e-2):
    q1, q2 = Qst(th, T), Qst(th * 1.01, T)
    slope = (q2 - q1) / np.log(1.01)
    say(f"   theta = {th:5.0e}:  Qst = {q1:7.3f}   -E0 ln(theta) + Lambda = {-E0*np.log(th) + Lam:7.3f}   dQst/dln(theta) = {slope:7.3f}")

# 5 -----------------------------------------------------------------------------------------
say("\n5. Myers/Everett integral quantities (per site: phi = Phi/(A E0)), Langmuir kernel, T = 300 K")
def phi(z, T):
    b = R * T / E0
    return R * T * integrate.quad(lambda lz: theta_lerch(np.exp(lz), b), np.log(z) - 60, np.log(z), limit=200)[0]
for z in (1e-5, 1e-3):
    th = theta_lerch(z, b)
    dT = 0.01
    dphidT = (phi(z, T + dT) - phi(z, T - dT)) / (2 * dT)
    H_imm = T * dphidT - phi(z, T)                                       # extensive, per A E0
    xg, wg = np.polynomial.legendre.leggauss(60)                     # -int_0^theta Qst dtheta' in v = ln theta'
    v = np.log(th) - 30 * (1 - xg) / 2; wv = 30 * wg / 2
    H_cal = -np.sum(wv * np.exp(v) * np.array([Qst(np.exp(vi), T) for vi in v]))
    q = Qst(th, T)
    say(f"   z = {z:5.0e}, theta = {th:.3e}")
    say(f"      T dPhi/dT - Phi = {H_imm/th:8.4f} per mol   -int Qst dtheta / theta = {H_cal/th:8.4f}   (exact identity)")
    say(f"      g = -Phi/n = {-phi(z, T)/th:7.4f}  (-E0 = {-E0})")
    say(f"      h = {H_imm/th:7.4f}   -E0 - Qst = {-E0 - q:7.4f}")
    say(f"      T s = h - g = {(H_imm + phi(z, T))/th:7.4f}   -Qst = {-q:7.4f}")

open(os.path.join(HERE, "verify_theory_output.txt"), "w").write("\n".join(lines) + "\n")
