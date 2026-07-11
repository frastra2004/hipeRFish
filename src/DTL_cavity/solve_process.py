from DTL_solver import DTL_solver
from plotter import plot_functions
import meshio
import matplotlib.pyplot as plt

import argparse
mesh_file="src/DTL_cavity/dtl_shape_new.msh"
def parse_args():
    p = argparse.ArgumentParser(description="Solve mesh")
    p.add_argument("E_field_0", type=float, help="Average electric field (V/m)")
    p.add_argument("n_modes", type = int, help = "number of modes to compute")
    p.add_argument("with_H_field", type = bool, help = r"returns the full complex $H_{\theta}$ if True")
    return p.parse_args()

args = parse_args()
print("presolver")
freqs, E, H_full = DTL_solver(mesh_file=mesh_file, E_field_0= args.E_field_0, n_modes= args.n_modes, with_H_field=True)

plot = plot_functions(mesh_file=mesh_file, E_fields=E, mode_index= 0, freqs=freqs)
print("postsolver")
plot.field_lines()