"""
run_all.py
Runs the whole analysis in order (Tasks 1-5).

Folder layout:
    Data/Gaussian beam/, Data/Gaussian beam with lens/, Data/Fresnel diffraction/  (images)
    Data/code/      <- this file and the other .py files
    Data/figs/      figures for the report (made here)
    Data/results/   text results and parameters (made here)

Run from anywhere:
    python Data/code/run_all.py
Needed packages: numpy, scipy, matplotlib, pillow.
"""
import os
import sys
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

for script in ["task1_fit_images.py", "task2_fit_free_beam.py", "task3_lens_beam.py",
               "task4_focal_length.py", "task5_fresnel.py"]:
    print(f"\n########## {script} ##########")
    runpy.run_path(os.path.join(HERE, script), run_name="__main__")
