import gmsh
import meshio
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def E_on_axis(mesh_file, E_fields):

    mesh = meshio.read(mesh_file)
    
    points = mesh.points[:, :2].copy()   # (z,r)
    cells = None
    for cb in mesh.cells:
        if cb.type == "triangle":
            cells = cb.data.copy()
            break
    if cells is None:
        raise RuntimeError("No triangles found in mesh.")

    Ez_plot = E_fields[0]
    Er_plot = E_fields[1]

    axis_points = np.where(np.isclose(points[:, 1], 0.0,atol=0.0009))
    axis_idx = axis_points[0]          # actual indices
    E_z_on_axis = np.abs(Ez_plot[axis_idx])  # values at those indices
    E_r_on_axis = np.abs(Er_plot[axis_idx])

    return E_r_on_axis, E_z_on_axis

def H_on_surface(mesh_file, H_field):
    mesh = meshio.read(mesh_file)
    points = mesh.points[:, :2].copy()   # (z,r)
    cells = None
    for cb in mesh.cells:
        if cb.type == "triangle":
            cells = cb.data.copy()
            break
    if cells is None:
        raise RuntimeError("No triangles found in mesh.")
    n_points = points.shape[0]
    # mapping tag -> name if available
    tag_to_name = {}
    if getattr(mesh, "field_data", None):
        for name, arr in mesh.field_data.items():
            # arr usually [dim, tag] or [tag]
            tag = int(arr[1]) if len(arr) > 1 else int(arr[0])
            tag_to_name[tag] = name

    # prepare outputs
    is_on_boundary = np.zeros(n_points, dtype=bool)
    # For storing physical group names per node (set because node may be in multiple groups)
    node_phys_names = [set() for _ in range(n_points)]

    # helper to attach a physical tag -> name to a node
    def attach_tag_to_node(node_idx, tag):
        if tag is None:
            return
        try:
            tag_int = int(tag)
        except:
            return
        name = tag_to_name.get(tag_int, None)
        if name is not None:
            node_phys_names[node_idx].add(name)
        else:
            # fallback: store tag string if name not available
            node_phys_names[node_idx].add(f"tag_{tag_int}")


    # 2) Check for explicit 1D boundary elements (lines / segments)
    one_d_types = {"line", "line3", "segment", "bar", "edge"}
    found_1d = False
    for idx, cb in enumerate(mesh.cells):
        ctype = cb.type.lower()
        if ctype in one_d_types:
            found_1d = True
            edges = cb.data  # shape (m, 2) or (m, 3) for higher-order; take first two nodes for topology
            phys_blocks = mesh.cell_data.get("gmsh:physical", None)
            phys_for_block = phys_blocks[idx] if (phys_blocks is not None and idx < len(phys_blocks)) else None
            for j, ent in enumerate(edges):
                # some line element types may be shape (m,2) or (m,3) (with mid nodes); take unique endpoints
                # endpoints = (ent[0], ent[-1]) to be robust
                n0 = int(ent[0]); n1 = int(ent[-1])
                is_on_boundary[n0] = True
                is_on_boundary[n1] = True
                if phys_for_block is not None:
                    tag = phys_for_block[j]
                    attach_tag_to_node(n0, tag)
                    attach_tag_to_node(n1, tag)

    boundary_pts_idx = np.where(is_on_boundary)[0]
    boundary_pts = points[boundary_pts_idx,:]
    boundary_H = H_field[boundary_pts_idx]

    big_arr = np.stack((boundary_pts_idx,boundary_pts[:,0],boundary_pts[:,1],boundary_H)).T
    
    big_arr = big_arr[np.argsort(big_arr[:,1])]
    boundary_H = big_arr[:,3]
    boundary_pts = big_arr[:,(1,2)]

    
    return boundary_H.astype(np.float64), boundary_pts.astype(np.float64), big_arr[:,0].astype(np.int64)




