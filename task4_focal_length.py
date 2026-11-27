"""
task4_focal_length.py
TASK 4 - From the two beams, find the focal length of the lens.

Input beam  (Task 2): waist W0 at zw from the laser, Rayleigh range zR
Output beam (Task 3): new waist W0' at zw' from the laser
Lens at 1000 mm.

  s  = z_lens - zw      distance input waist -> lens   ("object")
  s' = zw' - z_lens     distance lens -> new waist     ("image")

Self's Gaussian lens equations (S. A. Self, Appl. Opt. 22, 658 (1983)):
  (9)   1/(s + zR^2/(s - f)) + 1/s' = 1/f
  (9b)  s' = f + f^2 (s - f) / ((s - f)^2 + zR^2)
  (11)  m  = W0'/W0 = f / sqrt((s - f)^2 + zR^2)

Method 1: f from the position of the new waist (solve 9b for f)
Method 2: f from the size of the new waist     (solve 11 for f)
Check   : ABCD method, q = s + i zR,  1/q' = 1/q - 1/f
Compare : geometric optics 1/s + 1/s' = 1/f

Input : task2_params.json, task3_params.json
Output: results_task4.txt
"""
import os
import json
import numpy as np
from scipy.optimize import brentq

LAMBDA = 632.8e-6                      # mm
HERE = os.path.dirname(os.path.abspath(__file__))
from common import RES_DIR

# ---------------------------------------------------------------- input
p2 = json.load(open(os.path.join(RES_DIR, "task2_params.json")))
p3 = json.load(open(os.path.join(RES_DIR, "task3_params.json")))
W0, zw, zR = p2["W0_mm"], p2["zw_mm"], p2["z0_mm"]
W0p, zwp, zlens = p3["W0_mm"], p3["zw_mm"], p3["z_lens_mm"]

s = zlens - zw            # mm
sp = zwp - zlens          # mm
m = W0p / W0


# ---------------------------------------------------------------- Self's equations
def s_image(f):
    """Eq. (9b): distance lens -> new waist."""
    return f + f**2 * (s - f) / ((s - f) ** 2 + zR**2)


def magnification(f):
    """Eq. (11): W0'/W0."""
    return f / np.sqrt((s - f) ** 2 + zR**2)


# Method 1: position of the new waist.  s_image(f) = s'
# (search below the maximum of s_image, which is at s - f = zR)
f_pos = brentq(lambda f: s_image(f) - sp, 1.0, s - zR)

# Method 2: size of the new waist.  magnification(f) = m  ->  quadratic in f
f_mag = (-m**2 * s + m * np.sqrt(s**2 + (1 - m**2) * zR**2)) / (1 - m**2)

# Geometric optics
f_geo = s * sp / (s + sp)


# ---------------------------------------------------------------- ABCD check
def abcd(f):
    q = s + 1j * zR                    # just before the lens
    qp = 1 / (1 / q - 1 / f)           # just after the lens
    s_new = -qp.real
    zR_new = qp.imag
    W_new = np.sqrt(LAMBDA * zR_new / np.pi)
    return s_new, zR_new, W_new


# ---------------------------------------------------------------- text output
lines = ["TASK 4 - focal length of the lens", "",
         f"input waist  W0  = {W0*1e3:7.1f} um,  zR  = {zR:7.1f} mm,  s  = {s:7.1f} mm",
         f"output waist W0' = {W0p*1e3:7.1f} um,               s' = {sp:7.1f} mm",
         f"magnification m = W0'/W0 = {m:.4f}", "",
         f"Method 1 (position, Eq. 9b) : f = {f_pos:6.1f} mm",
         f"Method 2 (size,     Eq. 11) : f = {f_mag:6.1f} mm",
         f"mean of the two             : f = {(f_pos+f_mag)/2:6.1f} mm",
         f"geometric optics 1/s+1/s'=1/f: f = {f_geo:6.1f} mm", "",
         "ABCD check (q = s + i zR, 1/q' = 1/q - 1/f):",
         "   f [mm]    s' [mm]   zR' [mm]   W0' [um]"]
for f in (f_pos, f_mag):
    sn, zn, wn = abcd(f)
    lines.append(f"  {f:6.1f}   {sn:8.1f}   {zn:8.2f}   {wn*1e3:8.1f}")
lines.append(f"  measured  {sp:8.1f}   {p3['z0_mm']:8.2f}   {W0p*1e3:8.1f}")
txt = "\n".join(lines)
print(txt)
with open(os.path.join(RES_DIR, "results_task4.txt"), "w") as fh:
    fh.write(txt + "\n")
