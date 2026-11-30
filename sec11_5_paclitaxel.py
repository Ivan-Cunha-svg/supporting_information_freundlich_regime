#!/usr/bin/env python3
"""
Section 11.5 -- Paclitaxel on Sylopute (Kim & Kim, J. Chem. Thermodyn. 130, 104 (2019)).
Refit of the Freundlich exponent on the authors' Table 3 and position of the data relative to the
dilute regime, using the authors' own Langmuir parameters (their Table 4).

Reported by the authors (Table 4): 1/n = 0.5296, 0.5190, 0.5021, 0.4926, 0.4700 at 298-318 K,
i.e. 1/n DECREASES with T (the opposite of the Freundlich thermal law 1/n = RT/E0).
Output: sec11_5_paclitaxel_output.txt
"""
import os
import numpy as np
R = 8.314e-3
HERE = os.path.dirname(os.path.abspath(__file__))

# Table 3 of Kim & Kim (2019): (Ce mg/L, qe mg/g)
data = {
298: [(3419.4,124.3),(10865.9,210.4),(20280.4,302.4),(28561.6,377.3),(36182.1,435.2),(41771.1,457.8),(45173.2,465.6)],
303: [(3346.9,129.1),(10881.9,225.3),(19564.1,321.8),(28139.7,407.8),(35704.1,449.7),(41516.2,467.3),(45122.3,471.3)],
308: [(3058.3,133.2),(9723.9,239.2),(18929.0,341.5),(27717.7,412.4),(35226.2,466.7),(41262.6,493.0),(45071.4,500.6)],
313: [(2895.0,135.9),(9195.3,251.8),(18299.1,353.5),(27301.4,440.4),(34810.0,482.1),(41160.3,499.3),(44745.2,508.7)],
318: [(3187.8,158.7),(8430.3,257.9),(17602.5,380.6),(27051.4,470.1),(33336.3,499.1),(39965.0,518.1),(44510.5,529.1)],
}
# Langmuir parameters reported by the authors (Table 4)
qmax = {298: 500.000, 303: 526.316, 308: 555.556, 313: 588.235, 318: 625.000}
KL = {298: 0.000092, 303: 0.000093, 308: 0.000100, 313: 0.000102, 318: 0.000106}
reported = {298: 0.5296, 303: 0.5190, 308: 0.5021, 313: 0.4926, 318: 0.4700}

lines = []
def say(s=""):
    print(s); lines.append(s)

say("Freundlich refit, ln q = ln KF + (1/n) ln Ce")
say(f"{'T/K':>5s} {'1/n refit':>10s} {'1/n reported':>13s} {'E0=RTn':>8s} {'q/qmax':>13s} {'KL*Ce':>11s}")
inv = []
for T in sorted(data):
    C = np.array([c for c, _ in data[T]]); q = np.array([v for _, v in data[T]])
    b = np.polyfit(np.log(C), np.log(q), 1)[0]; inv.append(b)
    th = q / qmax[T]; x = KL[T] * C
    say(f"{T:5d} {b:10.4f} {reported[T]:13.4f} {R*T/b:8.2f} {th.min():5.2f}-{th.max():5.2f} {x.min():5.2f}-{x.max():5.2f}")
slope = np.polyfit(sorted(data), inv, 1)[0]
say(f"\nd(1/n)/dT = {1e3*slope:.3f} x 1e-3 per K  -> 1/n decreases with T (Step 1 fails).")
say("Coverage q/qmax spans about 0.25-0.93 and KL*Ce about 0.3-4: the data are far from the dilute window.")
open(os.path.join(HERE, "sec11_5_paclitaxel_output.txt"), "w").write("\n".join(lines) + "\n")
