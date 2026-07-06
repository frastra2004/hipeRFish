import gmsh
import meshio
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, LinearTriInterpolator


class plot_functions():

    def __init__(self, mesh_file, E_fields, mode_index, freqs):
        self.mesh_file = mesh_file
        self.E_fields = E_fields    
        self.mode_index = mode_index
        self.freqs = freqs

        mesh = meshio.read(self.mesh_file)
        
        points = mesh.points[:, :2].copy()   # (z,r)
        cells = None
        for cb in mesh.cells:
            if cb.type == "triangle":
                cells = cb.data.copy()
                break
        if cells is None:
            raise RuntimeError("No triangles found in mesh.")

        print("Mesh: nodes =", points.shape[0], "triangles =", cells.shape[0])

        # --- start from your variables ---
        # mesh = meshio.read('/path/to/ell_shape_new.msh')
        # points = mesh.points[:, :2].copy()
        # cells = ... (triangle block)
        n_points = points.shape[0]

        
        self.points = points
        self.cells = cells

    def field_lines(self):
        points = self.points
        cells = self.cells
        Ez_plot = self.E_fields[0]
        Er_plot = self.E_fields[1]
        mode_index = self.mode_index 
        freqs = self.freqs
        triang = Triangulation(points[:, 0], points[:, 1], cells)
        nx = 300
        ny = 300
        z_min, z_max = points[:, 0].min(), points[:, 0].max()
        r_min, r_max = points[:, 1].min(), points[:, 1].max()
        z_grid = np.linspace(z_min, z_max, nx)
        r_grid = np.linspace(r_min, r_max, ny)
        Z, R = np.meshgrid(z_grid, r_grid)

        finder = triang.get_trifinder()
        tri_ids = finder(Z, R)
        n_total = tri_ids.size
        n_inside = np.count_nonzero(tri_ids != -1)
        print(f'Grid points: total={n_total}, inside mesh={n_inside}, outside={n_total-n_inside}')
        if n_inside == 0:
            raise RuntimeError('No grid points fall inside the triangulation hull. Reduce grid extent or refine mesh.')

        interp_Ez = LinearTriInterpolator(triang, Ez_plot)
        interp_Er = LinearTriInterpolator(triang, Er_plot)

        Ez_grid = np.zeros_like(Z, dtype=float)
        Er_grid = np.zeros_like(Z, dtype=float)
        pts_x = Z[tri_ids != -1].ravel()
        pts_y = R[tri_ids != -1].ravel()
        vals_Ez = interp_Ez(pts_x, pts_y)
        vals_Er = interp_Er(pts_x, pts_y)

        def _to_float_arr(v):
            if hasattr(v, 'mask'):
                arr = np.array(v.filled(np.nan), dtype=float)
            else:
                arr = np.array(v, dtype=float)
            return arr

        vals_Ez = _to_float_arr(vals_Ez)
        vals_Er = _to_float_arr(vals_Er)
        inside_idx_flat = np.flatnonzero(tri_ids.ravel() != -1)
        Ez_grid_flat = Ez_grid.ravel()
        Er_grid_flat = Er_grid.ravel()
        Ez_grid_flat[inside_idx_flat] = vals_Ez
        Er_grid_flat[inside_idx_flat] = vals_Er
        Ez_grid = np.nan_to_num(Ez_grid_flat.reshape(Ez_grid.shape), nan=0.0)
        Er_grid = np.nan_to_num(Er_grid_flat.reshape(Er_grid.shape), nan=0.0)

        seed_nx = 20
        seed_ny = 20
        seed_z = np.linspace(z_min + 1e-6, z_max - 1e-6, seed_nx)
        seed_r = np.linspace(r_min + 1e-6, r_max - 1e-6, seed_ny)
        SZ, SR = np.meshgrid(seed_z, seed_r)
        seed_tri_ids = finder(SZ, SR)
        seed_points = np.column_stack((SZ[seed_tri_ids != -1].ravel(), SR[seed_tri_ids != -1].ravel()))
        print(f'Seeding {seed_points.shape[0]} streamlines (inside mesh).')

        plt.figure(figsize=(8, 6))
        plt.triplot(points[:, 0], points[:, 1], cells, lw=0.5, alpha=0.5)
        plt.gca().set_aspect('equal')
        plt.streamplot(
            z_grid,
            r_grid,
            Ez_grid,
            Er_grid,
            density=1.6,
            linewidth=0.9,
            arrowsize=1.0,
            color='black',
            start_points=seed_points if seed_points.size > 0 else None
        )
        plt.title(f'Electric field lines (imaginary-part mode shape) — mode {mode_index+1}, f={freqs[mode_index]/1e6:.3f} MHz')
        plt.xlabel('z (m)')
        plt.ylabel('r (m)')
        plt.gca().set_aspect('equal')
        plt.xlim(z_min, z_max)
        plt.ylim(r_min, r_max)
        plt.show()

    def E_r_magnitude(self):
        points = self.points
        cells = self.cells
        Er_plot = self.E_fields[1]
        mode_index = self.mode_index 
        freqs = self.freqs
        z_min, z_max = points[:, 0].min(), points[:, 0].max()
        r_min, r_max = points[:, 1].min(), points[:, 1].max()
        plt.figure(figsize=(8,6))
        plt.triplot(points[:, 0], points[:, 1], cells, lw=0.5, alpha=0.5)
        plt.gca().set_aspect('equal')
        plt.tripcolor(points[:,0], points[:,1], cells, np.abs(Er_plot), shading='gouraud')
        plt.title(f'Total electric field — mode {mode_index+1}, f={freqs[mode_index]/1e6:.3f} MHz')
        plt.xlabel('z (m)')
        plt.ylabel('r (m)')
        plt.gca().set_aspect('equal')
        plt.xlim(z_min, z_max)
        plt.ylim(r_min, r_max)
        plt.show()

    def E_z_magnitude(self):
        points = self.points
        cells = self.cells
        Ez_plot = self.E_fields[0]  
        mode_index = self.mode_index 
        freqs = self.freqs
        z_min, z_max = points[:, 0].min(), points[:, 0].max()
        r_min, r_max = points[:, 1].min(), points[:, 1].max()
        plt.figure(figsize=(8,6))
        plt.triplot(points[:, 0], points[:, 1], cells, lw=0.5, alpha=0.5)
        plt.gca().set_aspect('equal')
        plt.tripcolor(points[:,0], points[:,1], cells, np.abs(Ez_plot), shading='gouraud')
        plt.title(f'Total electric field — mode {mode_index+1}, f={freqs[mode_index]/1e6:.3f} MHz')
        plt.xlabel('z (m)')
        plt.ylabel('r (m)')
        plt.gca().set_aspect('equal')
        plt.xlim(z_min, z_max)
        plt.ylim(r_min, r_max)
        plt.show()
    
    def E_on_axis(self):
        points = self.points
        cells = self.cells
        Ez_plot = self.E_fields[0]
        Er_plot = self.E_fields[1]
        mode_index = self.mode_index 
        freqs = self.freqs

        axis_points = np.where(np.isclose(points[:, 1], 0.0,atol=0.0009))
        axis_idx = axis_points[0]          # actual indices
        print(axis_idx)
        Ez_on_axis = np.abs(Ez_plot[axis_idx])  # values at those indices
        E_r_on_axis = np.abs(Er_plot[axis_idx])
        plt.figure(figsize=(8,6))
        plt.scatter(points[axis_idx,0],Ez_on_axis, c='r', label = 'E_z on axis')
        plt.scatter(points[axis_idx,0],E_r_on_axis, c='g', label = 'E_r on axis')
        plt.xlabel('z (m)')
        plt.ylabel('Field magnitude (arb)')
        plt.legend()
        plt.title(f'Field on axis — mode {mode_index+1}, f={freqs[mode_index]/1e6:.3f} MHz')
        plt.show()
    
    def E_on_arbitrary_line(self):
        print('not yet implemented')

    def points_on_mesh(self, chosen_points):
        points = self.points
        cells = self.cells
        plt.figure(figsize=(8,6))
        plt.triplot(points[:, 0], points[:, 1], cells, lw=0.5, alpha=0.5)
        plt.scatter(points[chosen_points,0], points[chosen_points,1], c='r', s= 1.5)
        plt.gca().set_aspect('equal')
        



