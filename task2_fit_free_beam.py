"""
task2_fit_free_beam.py
TASK 2 - Free beam: fit Eq. (3) to the six beam radii W found in Task 1.

  W(z) = W0 * sqrt(1 + ((z - zw) / z0)^2),     z0 = pi W0^2 / lambda

  z      : distance laser - camera (what we measured)
  zw     : position of the waist (distance from the laser)   -> fit
  W0     : waist radius                                       -> fit
  z0     : Rayleigh range       = pi W0^2 / lambda
  theta0 : divergence (half angle) = lambda / (pi W0)

Input : results_gauss.csv   (made by task1_fit_images.py)
Output: results_task2.txt, task2_params.json, figs/task2_free_beam.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

LAMBDA = 632.8e-9                     # m, He-Ne wavelength
HERE = os.path.dirname(os.path.abspath(__file__))
from common import FIG_DIR, RES_DIR
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------- data
d = np.genfromtxt(os.path.join(RES_DIR, "results_gauss.csv"), delimiter=",",
                  names=True, dtype=None, encoding=None)
d = d[d["set"] == "free"]
z = d["z_mm"] * 1e-3                  # m
W = d["w_um"] * 1e-6                  # m


# ---------------------------------------------------------------- model, Eq. (3)
def W_model(z, W0, zw):
    z0 = np.pi * W0**2 / LAMBDA
    return W0 * np.sqrt(1 + ((z - zw) / z0) ** 2)


# ---------------------------------------------------------------- fit
(W0, zw), _ = curve_fit(W_model, z, W, p0=[250e-6, 0.0])
z0 = np.pi * W0**2 / LAMBDA
theta0 = LAMBDA / (np.pi * W0)
res = W - W_model(z, W0, zw)

# ---------------------------------------------------------------- text output
lines = ["TASK 2 - fit of Eq. (3) to the free beam", ""]
lines.append(f"waist radius     W0     = {W0*1e6:6.1f} um")
lines.append(f"waist position   zw     = {zw*1e3:6.0f} mm  (from the laser)")
lines.append(f"Rayleigh range   z0     = {z0*1e3:6.0f} mm")
lines.append(f"divergence       theta0 = {theta0*1e3:6.3f} mrad (half angle)")
lines.append("")
lines.append(" z [mm]   W meas [um]   W fit [um]   data-fit [um]")
for zi, wi, ri in zip(z, W, res):
    lines.append(f"{zi*1e3:6.0f}   {wi*1e6:10.1f}   {W_model(zi, W0, zw)*1e6:10.1f}"
                 f"   {ri*1e6:+10.1f}")
txt = "\n".join(lines)
print(txt)
with open(os.path.join(RES_DIR, "results_task2.txt"), "w") as fh:
    fh.write(txt + "\n")
# parameters for Task 4 (lengths in mm)
import json
with open(os.path.join(RES_DIR, "task2_params.json"), "w") as fh:
    json.dump({"W0_mm": W0 * 1e3, "zw_mm": zw * 1e3, "z0_mm": z0 * 1e3}, fh, indent=1)

# ---------------------------------------------------------------- figure
zz = np.linspace(-0.25, 0.9, 600)
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.axvspan((zw - z0) * 1e3, (zw + z0) * 1e3, color="C0", alpha=0.08,
           label=r"Rayleigh range $|z-z_w|<z_0$")
ax.plot(zz * 1e3, W_model(zz, W0, zw) * 1e6, "C0-", lw=2, label="fit with Eq. (3)")
ax.plot(z * 1e3, W * 1e6, "ko", ms=6, label="measured $W$ (Task 1)", zorder=5)
ax.plot([zw * 1e3], [W0 * 1e6], "C0D", ms=7)
ax.annotate(fr"waist: $W_0$ = {W0*1e6:.0f} µm" + "\n" + fr"at $z_w$ = {zw*1e3:.0f} mm",
            xy=(zw * 1e3, W0 * 1e6), xytext=(zw * 1e3 - 250, 430),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="C0"))
ax.set_xlabel(r"distance from the laser $z$ [mm]")
ax.set_ylabel(r"beam radius $W$ [µm]")
ax.set_ylim(0, 800)
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "task2_free_beam.png"), dpi=250)
plt.close()
