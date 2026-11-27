"""
task3_lens_beam.py
TASK 3 - Beam after the lens: find the new waist size and position.

Lens at 1000 mm from the laser; camera at 1050 ... 1290 mm.

Step A (one image at a time)
  1. find the beam centre in the image (round 2D Gaussian, common.py)
  2. take the row of pixels through the centre (horizontal line)
  3. fit  I(x) = A exp(-2 (x-x0)^2 / W^2) + B  to this line
     (saturated pixels >= 1020 are not used)
  We use only the horizontal line because at 1290 mm the top of the beam
  is cut by the edge of the sensor; the horizontal line is complete.

Step B (all images together)
  fit Eq. (3)  W(z) = W0' sqrt(1 + ((z - zw')/z0')^2),  z0' = pi W0'^2 / lambda
  -> new waist W0', its position zw', Rayleigh range z0', divergence theta0'

Output: results_task3.txt, task3_params.json, figs/gauss_fits/lens_<z>mm.png, figs/task3_lens_beam.png
"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import common                                  # load_tif, fit_row, line_panel, DATA_DIR

LAMBDA = 632.8e-9          # m
UM = 3.45                  # pixel size [um]
Z_LENS = 1000.0            # lens position [mm]
SAT = 1020                 # saturation level (10-bit)
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR, RES_DIR = common.FIG_DIR, common.RES_DIR
os.makedirs(os.path.join(FIG_DIR, "gauss_fits"), exist_ok=True)


def W_model(z, W0, zw):
    """Eq. (3) with z, zw in mm and W, W0 in um."""
    z0 = np.pi * (W0 * 1e-6) ** 2 / LAMBDA * 1e3
    return W0 * np.sqrt(1 + ((z - zw) / z0) ** 2)


# ---------------------------------------------------------------- Step A
files = glob.glob(os.path.join(common.DATA_DIR, "Gaussian beam with lens", "lens_1m_*mm.tif"))
files = sorted(files, key=lambda s: int(os.path.basename(s).split("_")[-1][:-6]))
z_list, W_list = [], []
print(" z [mm]   W [um]   saturated pixels on the line")
for fn in files:
    z = int(os.path.basename(fn).split("_")[-1][:-6])
    img = common.load_tif(fn)
    f = common.fit_row(img, SAT)
    common.line_panel(img, f, os.path.join(FIG_DIR, "gauss_fits", f"lens_{z}mm.png"))
    z_list.append(z); W_list.append(f["W"] * UM)
    print(f"{z:6d}   {f['W']*UM:7.1f}   {f['n_sat']}")
z = np.array(z_list, float)
W = np.array(W_list)

# ---------------------------------------------------------------- Step B
(W0, zw), _ = curve_fit(W_model, z, W, p0=[30.0, 1110.0])
z0 = np.pi * (W0 * 1e-6) ** 2 / LAMBDA * 1e3        # mm
theta0 = LAMBDA / (np.pi * W0 * 1e-6) * 1e3        # mrad
s_after = zw - Z_LENS

lines = ["TASK 3 - beam after the lens (horizontal line fits)", "",
         " z [mm]   W [um]"]
lines += [f"{zi:6.0f}   {wi:7.1f}" for zi, wi in zip(z, W)]
lines += ["",
          f"new waist radius   W0'     = {W0:6.1f} um",
          f"new waist position zw'     = {zw:7.1f} mm from the laser",
          f"                   s'      = {s_after:6.1f} mm after the lens",
          f"Rayleigh range     z0'     = {z0:6.2f} mm",
          f"divergence         theta0' = {theta0:6.2f} mrad"]
txt = "\n".join(lines)
print(txt)
with open(os.path.join(RES_DIR, "results_task3.txt"), "w") as fh:
    fh.write(txt + "\n")
# parameters for Task 4 (lengths in mm)
import json
with open(os.path.join(RES_DIR, "task3_params.json"), "w") as fh:
    json.dump({"W0_mm": W0 * 1e-3, "zw_mm": zw, "z0_mm": z0, "z_lens_mm": Z_LENS}, fh, indent=1)

# ---------------------------------------------------------------- figure
zz = np.linspace(Z_LENS, 1310, 1500)
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.axvspan(zw - z0, zw + z0, color="C2", alpha=0.15, label=r"Rayleigh range $|z-z_w'|<z_0'$")
ax.plot(zz, W_model(zz, W0, zw), "C2-", lw=2, label="fit with Eq. (3)")
ax.plot(z, W, "ko", ms=6, label="measured $W$", zorder=5)
ax.plot([zw], [W0], "C2D", ms=7, zorder=6)
ax.axvline(Z_LENS, color="C0", lw=2)
ax.text(Z_LENS + 4, 1380, "lens", color="C0", fontsize=9)
ax.annotate(fr"new waist: $W_0'$ = {W0:.1f} µm" + "\n" + fr"at $z_w'$ = {zw:.1f} mm",
            xy=(zw, W0), xytext=(1010, 1000), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="C2"))
ax.set_xlim(990, 1310)
ax.set_ylim(0, 1500)
ax.set_xlabel(r"distance from the laser $z$ [mm]")
ax.set_ylabel(r"beam radius $W$ [µm]")
ax.legend(fontsize=8, loc="upper center")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "task3_lens_beam.png"), dpi=250)
plt.close()
