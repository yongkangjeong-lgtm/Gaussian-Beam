"""
task1_fit_images.py
TASK 1 - Beam radius W of every image of the free beam (folder "Gaussian beam").

For each image:
  1. find the beam centre
  2. take the horizontal line of pixels through the centre
  3. fit  I(x) = A exp(-2 (x - x0)^2 / W^2) + B  to this line
     (saturated pixels >= 1020 are not used)
W is the 1/e^2 (13.5 %) intensity radius.

Output:
  results_gauss.csv                    : W for every image (used by Task 2)
  figs/gauss_fits/free_<z>mm.png       : image with the line + profile and fit
"""
import os
from common import list_files, load_tif, fit_row, line_panel, PIX, FIG_DIR, RES_DIR

UM = PIX * 1e6     # micrometres per pixel


def run():
    os.makedirs(os.path.join(FIG_DIR, "gauss_fits"), exist_ok=True)
    rows = []
    for z, fn in list_files("Gaussian beam", "gauss_*.tif"):
        img = load_tif(fn)
        f = fit_row(img)
        line_panel(img, f, os.path.join(FIG_DIR, "gauss_fits", f"free_{z:.0f}mm.png"))
        rows.append((z, f))

    print(f"{'z[mm]':>6s} {'W[um]':>8s} {'saturated pixels on the line':>30s}")
    with open(os.path.join(RES_DIR, "results_gauss.csv"), "w") as fh:
        fh.write("set,z_mm,w_um,x0_px,row_px,peak,bg,n_sat_line\n")
        for z, f in rows:
            print(f"{z:6.0f} {f['W']*UM:8.1f} {f['n_sat']:30d}")
            fh.write(f"free,{z:.0f},{f['W']*UM:.2f},{f['x0']:.2f},{f['iy']},"
                     f"{f['A']:.1f},{f['B']:.2f},{f['n_sat']}\n")
    return rows


if __name__ == "__main__":
    run()
