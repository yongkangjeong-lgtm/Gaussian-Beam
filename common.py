"""
common.py
Shared helpers: image loading, 2D Gaussian fit, Gaussian-beam propagation.

Lab: Gaussian beam and Fresnel diffraction
He-Ne laser (632.8 nm), camera Thorlabs CS165MU (pixel 3.45 um).

HOW TO RUN: keep the .py files in Data/code (next to the image folders
"Gaussian beam", "Gaussian beam with lens", "Fresnel diffraction") and run
    python run_all.py
Figures go to Data/figs, text results to Data/results.
Needed packages: numpy, scipy, matplotlib, pillow.
"""
import os
import re
import glob
import numpy as np
from scipy.optimize import curve_fit
from PIL import Image

# ---------------------------------------------------------------------------
# Constants of the experiment
# ---------------------------------------------------------------------------
LAMBDA = 632.8e-9      # m, He-Ne wavelength
PIX = 3.45e-6          # m, camera pixel size
LENS_POS = 1000.0      # mm, laser-lens distance

HERE = os.path.dirname(os.path.abspath(__file__))     # .../Data/code
# Folder layout:
#   Data/  Gaussian beam/, Gaussian beam with lens/, Fresnel diffraction/  (raw images)
#   Data/code/      all .py files
#   Data/figs/      figures for the report (made by the scripts)
#   Data/results/   text results and parameters (made by the scripts)
ROOT = os.path.dirname(HERE)
DATA_DIR = os.environ.get("GB_DATA", ROOT)
FIG_DIR = os.environ.get("GB_FIGS", os.path.join(ROOT, "figs"))
RES_DIR = os.environ.get("GB_RESULTS", os.path.join(ROOT, "results"))
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------
def list_files(folder, pattern):
    """Return [(distance, path), ...] sorted by distance (number at end of file name)."""
    files = glob.glob(os.path.join(DATA_DIR, folder, pattern))
    if not files:
        raise FileNotFoundError(f"No files {pattern} in {os.path.join(DATA_DIR, folder)}")
    out = []
    for f in files:
        # last "number + unit" in the name, e.g. _478mm, _1097mm, _27cm
        m = re.search(r"_(\d+)(mm|cm)\.", os.path.basename(f))
        out.append((float(m.group(1)), f))
    return sorted(out)


def load_tif(path):
    """Single-channel 16-bit file containing 10-bit values -> float array."""
    return np.array(Image.open(path)).astype(float)


def load_bmp_red(path):
    """8-bit RGB bmp: use only the red channel."""
    return np.array(Image.open(path))[..., 0].astype(float)


# ---------------------------------------------------------------------------
# 2D Gaussian fit
# ---------------------------------------------------------------------------
def gauss2d(coords, A, x0, y0, W, B):
    """
    Round 2D Gaussian beam (lecture notes, Eq. 3.1-12, at a fixed z):
        I = A exp(-2 rho^2 / W^2) + B,   rho^2 = (x - x0)^2 + (y - y0)^2
    W = beam radius (intensity falls to 1/e^2 = 13.5% of the peak),
    B = constant background of the camera.
    """
    x, y = coords
    rho2 = (x - x0) ** 2 + (y - y0) ** 2
    return A * np.exp(-2 * rho2 / W**2) + B


def moments(img):
    """Centroid and second moments of the background-subtracted image (initial guesses)."""
    bg = np.median(img)
    I = np.clip(img - bg, 0, None)
    I[I < 0.05 * I.max()] = 0          # suppress noise below 5% of the peak
    y, x = np.indices(I.shape)
    S = I.sum()
    xc, yc = (I * x).sum() / S, (I * y).sum() / S
    sx = np.sqrt((I * (x - xc) ** 2).sum() / S)
    sy = np.sqrt((I * (y - yc) ** 2).sum() / S)
    return bg, xc, yc, sx, sy


def fit_gaussian_image(img, bin_factor=2, crop_k=3.0, sat_level=1020):
    """
    Fit one image with a round 2D Gaussian (gauss2d).
    - average bin_factor x bin_factor pixels (faster fit)
    - use only a region of +- crop_k * w around the beam
    - skip saturated pixels (10-bit maximum = 1023)
    Returns a dict; all lengths in ORIGINAL pixels.
    """
    bg, xc, yc, sx, sy = moments(img)
    w_guess = 2 * np.sqrt(sx * sy)          # for a Gaussian, w = 2 sigma
    ny, nx = img.shape

    # crop (whole sensor if the beam is bigger)
    half = int(crop_k * w_guess)
    x1, x2 = max(0, int(xc - half)), min(nx, int(xc + half))
    y1, y2 = max(0, int(yc - half)), min(ny, int(yc + half))
    sub = img[y1:y2, x1:x2]

    sat = sub >= sat_level                  # saturated pixels

    # binning (a bin that contains a saturated pixel is excluded from the fit)
    b = bin_factor
    hy, hx = (sub.shape[0] // b) * b, (sub.shape[1] // b) * b
    sub = sub[:hy, :hx].reshape(hy // b, b, hx // b, b).mean(axis=(1, 3))
    sat = sat[:hy, :hx].reshape(hy // b, b, hx // b, b).any(axis=(1, 3))
    yy, xx = np.indices(sub.shape)
    xx = x1 + (xx + 0.5) * b - 0.5        # back to original pixel coordinates
    yy = y1 + (yy + 0.5) * b - 0.5
    good = ~sat
    n_sat = int(sat.sum())

    p0 = [sub.max() - bg, xc, yc, w_guess, bg]
    lo = [0, x1, y1, 1, -50]
    hi = [20000, x2, y2, 5 * nx, 1023]
    popt, pcov = curve_fit(gauss2d, (xx[good], yy[good]), sub[good],
                           p0=p0, bounds=(lo, hi), maxfev=20000)
    perr = np.sqrt(np.diag(pcov))
    A, x0, y0, w, B = popt

    # relative RMS of the residuals (how far the real profile is from a Gaussian)
    model = gauss2d((xx[good], yy[good]), *popt)
    rel_rms = np.sqrt(np.mean((sub[good] - model) ** 2)) / A

    return dict(A=A, x0=x0, y0=y0, w=w, B=B, dw_fit=perr[3], perr=perr,
                rel_rms=rel_rms, n_sat=n_sat, crop=(x1, x2, y1, y2), popt=popt)


def touches_edge(res, shape, k=1.5):
    """True if the beam (centre +- k*w) goes outside the sensor (clipped beam)."""
    ny, nx = shape
    r = k * res["w"]
    return (res["x0"] - r < 0 or res["x0"] + r > nx or
            res["y0"] - r < 0 or res["y0"] + r > ny)


# ---------------------------------------------------------------------------
# Gaussian beam propagation
# ---------------------------------------------------------------------------
def w_of_z(z, w0, z0, lam=LAMBDA, M2=1.0):
    """w(z) = w0 sqrt(1 + ((z-z0)/zR)^2),  zR = pi w0^2 / (M^2 lambda).  (SI units)"""
    zR = np.pi * w0**2 / (M2 * lam)
    return w0 * np.sqrt(1 + ((z - z0) / zR) ** 2)


# ---------------------------------------------------------------- horizontal line fit
# Used in Task 1 and Task 3: the beam radius W is found from the horizontal line of
# pixels through the beam centre, as in the ThorCam profile tool.

def gauss1d(x, A, x0, W, B):
    """1D Gaussian with background: I(x) = A exp(-2 (x-x0)^2 / W^2) + B"""
    return A * np.exp(-2 * (x - x0) ** 2 / W ** 2) + B


def fit_row(img, sat_level=1020):
    """
    1. find the beam centre with the round 2D fit (only to know where the beam is)
    2. take the row of pixels through this centre
    3. fit gauss1d to this row (saturated pixels >= sat_level are not used)
    Returns lengths in pixels.
    """
    r = fit_gaussian_image(img)
    iy = int(round(r["y0"]))
    row = img[iy, :].astype(float)
    x = np.arange(row.size)
    good = row < sat_level
    p, _ = curve_fit(gauss1d, x[good], row[good],
                     p0=[r["A"], r["x0"], r["w"], r["B"]], maxfev=20000)
    A, x0, W, B = p
    return dict(A=A, x0=x0, W=abs(W), B=B, iy=iy, row=row, good=good,
                crop=r["crop"], n_sat=int((~good).sum()))


def line_panel(img, f, path, um=PIX * 1e6):
    """Report panel: left image with the line, right profile along the line + fit."""
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, ax = plt.subplots(1, 2, figsize=(4.3, 2.0),
                               gridspec_kw=dict(width_ratios=[1, 1.45]))
        x1, x2, y1, y2 = f["crop"]
        ax[0].imshow(img[y1:y2, x1:x2], cmap="gray", vmin=0, vmax=1023,
                     extent=[x1 * um, x2 * um, y2 * um, y1 * um])
        ax[0].axhline(f["iy"] * um, color="tab:blue", ls="--", lw=1)
        ax[0].set_xlabel("x [µm]"); ax[0].set_ylabel("y [µm]")
        ax[0].locator_params(nbins=4)

        half = max(3 * f["W"], 15)
        xs = np.arange(max(0, int(f["x0"] - half)), min(img.shape[1], int(f["x0"] + half)))
        a = ax[1]
        a.plot(xs * um, f["row"][xs], ".", ms=1.5, color="0.45")
        bad = xs[~f["good"][xs]]
        if bad.size:
            a.plot(bad * um, f["row"][bad], "x", ms=3, color="C1")
        xf = np.linspace(xs[0], xs[-1], 600)
        a.plot(xf * um, gauss1d(xf, f["A"], f["x0"], f["W"], f["B"]), "r-", lw=1.3)
        lev = f["B"] + f["A"] * np.exp(-2)
        xc, W = f["x0"] * um, f["W"] * um
        a.axhline(lev, color="C4", ls="--", lw=0.8)
        a.axvline(xc, color="0.6", ls=":", lw=0.8)
        a.annotate("", xy=(xc + W, lev), xytext=(xc, lev),
                   arrowprops=dict(arrowstyle="->", color="C4", lw=1.3))
        a.text(xc + W / 2, lev + 0.05 * (f["A"] + f["B"]), "W", ha="center",
               color="C4", fontsize=8)
        a.set_xlabel("length along the line [µm]")
        a.set_ylabel("counts")
        a.locator_params(axis="x", nbins=5)
        for sp in a.spines.values():
            sp.set_edgecolor("tab:blue")
        plt.tight_layout(pad=0.3, w_pad=0.8)
        plt.savefig(path, dpi=250)
        plt.close()
