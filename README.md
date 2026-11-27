# Gaussian beam and Fresnel diffraction – analysis code

| File | What it does |
|---|---|
| `common.py` | Shared helpers: loads the images, fits Gaussians, makes the figure panels. |
| `task1_fit_images.py` | Task 1: beam radius *W* of each free-beam image (Gaussian fit on a horizontal line through the beam center). |
| `task2_fit_free_beam.py` | Task 2: fits *W(z)* of the free beam → waist size and position, Rayleigh range, divergence. |
| `task3_lens_beam.py` | Task 3: beam radius of each image after the lens and fit of *W(z)* → new waist size and position. |
| `task4_focal_length.py` | Task 4: focal length of the lens from the two beams (Self's equations, checked with ABCD). |
| `task5_fresnel.py` | Task 5: counts the rings of the Fresnel diffraction patterns → Fresnel number *N* → iris radius *a*. |
| `run_all.py` | Runs Tasks 1–5 in order. |
