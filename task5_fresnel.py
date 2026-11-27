"""
task5_fresnel.py
TASK 5 - Fresnel diffraction behind a circular iris: count the rings in each image to get
the Fresnel number N, then find the iris radius a.

Plane-wave model (the iris is lit by a plane wave):
    N = a^2 / (lambda z)          z = distance iris -> camera
    on-axis intensity  I(0) = 4 I0 sin^2(pi N / 2)  -> centre bright for odd N, dark for even N

How N is counted:
    every step N -> N+1 changes the centre bright <-> dark and pushes one ring outwards,
    so  N = (number of bright rings) + (number of dark rings), the centre included.

Steps:
  1) one color channel (R = G = B in these files: the camera is monochrome),
     subtract the median (background)
  2) find the centre of the pattern: the point where pixels at the same distance r
     have the most similar values (best circular symmetry); first with the whole
     pattern, then refined with the inner part only (r < 0.41 mm), because bright
     dust rings in the outer part can pull the centre away
  3) radial profile I(r): mean of all pixels at the same r (2-pixel bins).
     Averaging over the circle removes most of the dust rings.
  4) peaks (bright rings) and valleys (dark rings) of the smoothed profile;
     only peaks/valleys with a depth >= 8% of the maximum are counted
  5) N = bright + dark
  6) a for each image: a = sqrt(N lambda z);  and a straight line N = m (1/z) through
     the origin (least squares), m = a^2/lambda  ->  a = sqrt(m lambda)

Output: results_task5.txt, task5_params.json,
        figs/fresnel/fresnel_<z>cm.png (one panel per image, for the report)
        figs/task5_N_vs_invz.png
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks
from common import list_files, load_bmp_red, LAMBDA, PIX, FIG_DIR, RES_DIR

RMAX = 650          # px, largest radius used for the profile
RIN = 120           # px (0.41 mm), inner region used to refine the centre
BIN = 2.0           # px, bin width of the radial profile
DEPTH = 0.08        # a ring is counted if its depth is >= 8% of the maximum
OUT = os.path.join(FIG_DIR, "fresnel")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------
def radial_profile(img, xc, yc, rmax, binw=BIN):
    """Mean and standard deviation of the pixels in rings of width binw around (xc, yc)."""
    y, x = np.indices(img.shape)
    r = np.hypot(x - xc, y - yc)
    m = r < rmax
    idx = (r[m] / binw).astype(int)
    n = np.bincount(idx)
    s1 = np.bincount(idx, img[m])
    s2 = np.bincount(idx, img[m] ** 2)
    mean = s1 / np.maximum(n, 1)
    sd = np.sqrt(np.clip(s2 / np.maximum(n, 1) - mean**2, 0, None))
    rb = (np.arange(len(n)) + 0.5) * binw
    return rb, mean, sd, n


def find_center(img, rmax=RMAX):
    """Centre = point where the spread of the pixel values on each circle is smallest."""
    sm = gaussian_filter(img, 25)
    y, x = np.indices(img.shape)
    w = np.clip(sm - 0.2 * sm.max(), 0, None)
    xc0, yc0 = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()   # starting point
    small = img[::2, ::2]                                          # x2 smaller: faster

    def cost(p):
        _, _, sd, n = radial_profile(small, p[0] / 2, p[1] / 2, rmax / 2, 1.0)
        return np.sum(sd**2 * n)
    res = minimize(cost, [xc0, yc0], method="Nelder-Mead",
                   options=dict(xatol=0.3, fatol=1e-3, initial_simplex=[
                       [xc0, yc0], [xc0 + 15, yc0], [xc0, yc0 + 15]]))
    xc1, yc1 = res.x

    # Step 2: refine with the inner part only (r < RIN px, full resolution).
    # Bright dust rings in the outer part can pull the centre away from the
    # centre of the inner rings (this happens in the 27 cm image).
    def cost_in(p):
        _, _, sd, n = radial_profile(img, p[0], p[1], RIN, 1.0)
        return np.sum(sd**2 * n)
    res = minimize(cost_in, [xc1, yc1], method="Nelder-Mead",
                   options=dict(xatol=0.3, fatol=1e-3, initial_simplex=[
                       [xc1, yc1], [xc1 + 15, yc1], [xc1, yc1 + 15]]))
    return res.x


def count_rings(r_mm, prof):
    """Bright and dark rings of the smoothed profile. Returns indices and centre type."""
    ps = gaussian_filter1d(prof, 1.5)
    top = ps.max()
    pk, _ = find_peaks(ps, prominence=DEPTH * top)
    dp, _ = find_peaks(-ps, prominence=DEPTH * top)
    pk = pk[r_mm[pk] > 0.03]
    dp = dp[r_mm[dp] > 0.03]
    # the centre itself: bright if it is close to the maximum, dark if it is a minimum
    inner = ps[: len(ps) // 3].max()
    if ps[0] > 0.85 * top:
        centre = "bright"
        pk = np.r_[0, pk]
    elif ps[0] < 0.6 * inner:
        centre = "dark"
        dp = np.r_[0, dp]
    else:
        centre = "unclear"
    return ps, pk.astype(int), dp.astype(int), centre


def panel(img, xc, yc, r_mm, ps, pk, dp, zc, N, path):
    """Report panel: left the image with the counted rings, right the radial profile."""
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, ax = plt.subplots(1, 2, figsize=(4.3, 2.0),
                               gridspec_kw=dict(width_ratios=[1, 1.45]))
        h = 200
        mm = PIX * 1e3
        y1, x1 = int(yc) - h, int(xc) - h
        crop = img[max(0, y1):y1 + 2 * h, max(0, x1):x1 + 2 * h]
        ax[0].imshow(crop, cmap="gray", extent=[-h * mm, h * mm, h * mm, -h * mm])
        for j in pk:
            if r_mm[j] > 0.03:
                ax[0].add_patch(plt.Circle((0, 0), r_mm[j], fill=False, ec="gold",
                                           lw=0.8, ls="--"))
        for j in dp:
            if r_mm[j] > 0.03:
                ax[0].add_patch(plt.Circle((0, 0), r_mm[j], fill=False, ec="deepskyblue",
                                           lw=0.8, ls=":"))
        ax[0].plot(0, 0, "+", ms=6, mew=1.2,
                   color="gold" if 0 in pk else "deepskyblue")
        ax[0].set_xlabel("x [mm]"); ax[0].set_ylabel("y [mm]")
        ax[0].locator_params(nbins=3)

        a = ax[1]
        a.plot(r_mm, ps, "k-", lw=1)
        top = ps.max()
        for k, j in enumerate(pk):
            a.plot(r_mm[j], ps[j], "o", color="gold", mec="k", ms=4.5, mew=0.6)
            a.text(r_mm[j], ps[j] + 0.05 * top, f"B{k+1}", ha="center", fontsize=7)
        for k, j in enumerate(dp):
            a.plot(r_mm[j], ps[j], "o", color="deepskyblue", mec="k", ms=4.5, mew=0.6)
            a.text(r_mm[j], ps[j] - 0.13 * top, f"D{k+1}", ha="center", fontsize=7)
        a.set_xlim(-0.05, 1.0)
        a.set_ylim(-0.2 * top, 1.18 * top)
        a.set_xlabel("distance from the center r [mm]")
        a.set_ylabel("mean counts")
        a.text(0.97, 0.93, f"N = {len(pk)} + {len(dp)} = {N}", transform=a.transAxes,
               ha="right", va="top", fontsize=8)
        plt.tight_layout(pad=0.3, w_pad=0.8)
        plt.savefig(path, dpi=250)
        plt.close()


# ---------------------------------------------------------------------------
def run():
    lines = ["=== Task 5: Fresnel diffraction from a circular iris (plane-wave model) ==="]
    lines.append(f"{'z[cm]':>5s} {'xc[px]':>7s} {'yc[px]':>7s} {'centre':>7s} "
                 f"{'bright':>6s} {'dark':>5s} {'N':>3s} {'a=sqrt(N lam z)[mm]':>20s}"
                 f"   bright rings r[mm] / dark rings r[mm]")
    rows = []
    for zc, f in list_files("Fresnel diffraction", "*.bmp"):
        img = load_bmp_red(f)
        img = img - np.median(img)
        xc, yc = find_center(img)
        rb, mean, sd, n = radial_profile(img, xc, yc, RMAX)
        r_mm = rb * PIX * 1e3
        ps, pk, dp, centre = count_rings(r_mm, mean)
        N = len(pk) + len(dp)
        z = zc / 100
        a_i = np.sqrt(N * LAMBDA * z)
        panel(img, xc, yc, r_mm, ps, pk, dp, zc, N,
              os.path.join(OUT, f"fresnel_{zc:.0f}cm.png"))
        rows.append(dict(z=z, N=N, a=a_i, centre=centre, nb=len(pk), nd=len(dp)))
        lines.append(f"{zc:5.0f} {xc:7.1f} {yc:7.1f} {centre:>7s} {len(pk):6d} {len(dp):5d} "
                     f"{N:3d} {a_i*1e3:20.3f}   "
                     + ", ".join(f"{r_mm[j]:.2f}" for j in pk) + " / "
                     + ", ".join(f"{r_mm[j]:.2f}" for j in dp))

    z = np.array([o["z"] for o in rows])
    N = np.array([o["N"] for o in rows], float)
    a_i = np.array([o["a"] for o in rows])
    x = 1 / z
    m = np.sum(N * x) / np.sum(x * x)            # least squares line through the origin
    a_fit = np.sqrt(m * LAMBDA)
    lines.append("")
    lines.append(f"Mean of a over the 5 images: {a_i.mean()*1e3:.3f} mm "
                 f"(spread: {a_i.min()*1e3:.3f} - {a_i.max()*1e3:.3f} mm, "
                 f"std {a_i.std(ddof=1)*1e3:.3f} mm)")
    lines.append(f"Line N = m (1/z) through the origin: m = {m:.4f} m "
                 f"-> a = sqrt(m lambda) = {a_fit*1e3:.3f} mm, "
                 f"diameter 2a = {2*a_fit*1e3:.2f} mm")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RES_DIR, "results_task5.txt"), "w") as fh:
        fh.write(txt + "\n")
    with open(os.path.join(RES_DIR, "task5_params.json"), "w") as fh:
        json.dump(dict(z_m=z.tolist(), N=N.tolist(), a_each_mm=(a_i * 1e3).tolist(),
                       a_mean_mm=a_i.mean() * 1e3, m_m=m, a_fit_mm=a_fit * 1e3), fh,
                  indent=1)

    # ---- figure: N vs 1/z ----
    with plt.rc_context({"font.size": 9}):
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        xx = np.linspace(0, 11, 50)
        ax.plot(xx, m * xx, "C3-", lw=1.4,
                label=rf"$N = m/z$, $m = {m:.3f}$ m")
        ax.plot(x, N, "ko", ms=5, label="counted $N$")
        for zi, xi, Ni in zip(z, x, N):
            if round(zi * 100) == 90:          # 69 cm and 90 cm are close: label 90 cm on the left
                ax.text(xi - 0.2, Ni + 0.3, f"{zi*100:.0f} cm", fontsize=7, ha="right")
            else:
                ax.text(xi + 0.2, Ni - 0.45, f"{zi*100:.0f} cm", fontsize=7)
        ax.set_xlim(0, 11); ax.set_ylim(0, 8)
        ax.set_xlabel(r"$1/z$ [m$^{-1}$]"); ax.set_ylabel("Fresnel number $N$")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "task5_N_vs_invz.png"), dpi=250)
        plt.close()


if __name__ == "__main__":
    run()
