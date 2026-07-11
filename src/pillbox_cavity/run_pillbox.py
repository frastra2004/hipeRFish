from gen_pillbox import pillbox
import meshio
import matplotlib.pyplot as plt

import argparse

def parse_args():
    p = argparse.ArgumentParser(description="Run fenics job from GUI")
    p.add_argument("R", type=float, help="R (m)")
    p.add_argument("L", type=float, help="L (m)")
    return p.parse_args()

args = parse_args()

pb= pillbox(L = args.L, R = args.R)

pb.generate()


# read with meshio
msh_filename2= 'src/pillbox_cavity/pillbox_shape_new.msh'
mesh = meshio.read(msh_filename2)

# Extract points and triangular cells
points = mesh.points[:, :2]   # (x,y) but represents (z,r)
cells = None
for cell_block in mesh.cells:
    if cell_block.type == "triangle":
        cells = cell_block.data
        break


if cells is None:
    raise RuntimeError("No triangular cells found in mesh.")

print("Nodes:", points.shape[0], "Triangles:", cells.shape[0])

plt.triplot(points[:,0], points[:,1], cells, lw=0.5)
plt.gca().set_aspect('equal')
plt.xlabel('z (m)')
plt.ylabel('r (m)')
plt.title('2D axisymmetric mesh (z,r)')
plt.show()
