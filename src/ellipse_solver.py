import meshio
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation, LinearTriInterpolator


def ellipse_solver(mesh_file, E_field_0, n_modes, with_H_field=False):
    '''
    Parameters:
    ----------
    mesh_file : str
        Path to the mesh file
    E_field_0 : float
        Initial electric field value
    n_modes : int
        Number of modes to solve for
    with_H_field : bool, optional
        Whether to return magnetic field values as well

    Returns:
    --------
    freqs : numpy.ndarray
        Array of frequencies
    E_total : numpy.ndarray
        Array of electric field values
    H_nodes : numpy.ndarray, optional
        Array of magnetic field values (if with_H_field=True)
    '''
    mesh = meshio.read(mesh_file)
    points = mesh.points[:, :2].copy()   # (z,r)
    cells = None
    for cb in mesh.cells:
        if cb.type == "triangle":
            cells = cb.data.copy()
            break
    if cells is None:
        raise RuntimeError("No triangles found in mesh.")

    #print("Mesh: nodes =", points.shape[0], "triangles =", cells.shape[0])

    # --- start from your variables ---
    # mesh = meshio.read('/path/to/ell_shape_new.msh')
    # points = mesh.points[:, :2].copy()
    # cells = ... (triangle block)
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

    # 1) Check for explicit vertex / point cell blocks (0D)
    vertex_types = {"vertex", "point", "points"}
    found_any = False
    for idx, cb in enumerate(mesh.cells):
        ctype = cb.type.lower()
        if ctype in vertex_types:
            found_any = True
            node_indices = cb.data.flatten()
            # corresponding cell_data arrays (if present) are in mesh.cell_data["gmsh:physical"]
            phys_blocks = mesh.cell_data.get("gmsh:physical", None)
            phys_for_block = None
            if phys_blocks is not None and idx < len(phys_blocks):
                phys_for_block = phys_blocks[idx]
            for i, node in enumerate(node_indices):
                is_on_boundary[int(node)] = True
                if phys_for_block is not None:
                    tag = phys_for_block[i]
                    attach_tag_to_node(int(node), tag)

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

    # 3) Fallback: if no explicit 1D or vertex blocks, find boundary from triangle connectivity
    if not found_any and not found_1d:
        # build edge counts from triangles
        # triangles are in `cells` variable you already extracted (Ntri x 3)
        tri = cells.astype(np.int64)
        # produce canonical ordered edges (min,max) for counting
        e01 = np.vstack([tri[:,0], tri[:,1]]).T
        e12 = np.vstack([tri[:,1], tri[:,2]]).T
        e20 = np.vstack([tri[:,2], tri[:,0]]).T
        all_edges = np.vstack([e01, e12, e20])
        # canonicalize
        mins = np.minimum(all_edges[:,0], all_edges[:,1])
        maxs = np.maximum(all_edges[:,0], all_edges[:,1])
        can_edges = np.vstack([mins, maxs]).T
        # count unique edges
        # view as structured to use numpy unique
        dtype = np.dtype([('a', can_edges.dtype), ('b', can_edges.dtype)])
        can_edges_view = can_edges.view(dtype)
        uniq, counts = np.unique(can_edges_view, return_counts=True)
        # edges that appear once are boundary edges
        boundary_mask = counts == 1
        boundary_edges = np.vstack([uniq['a'][boundary_mask], uniq['b'][boundary_mask]]).T
        # mark nodes on these edges
        for e in boundary_edges:
            n0, n1 = int(e[0]), int(e[1])
            is_on_boundary[n0] = True
            is_on_boundary[n1] = True
        # Note: triangle-only meshes rarely contain gmsh:physical tags for edges in meshio output.
        # If the original .msh had physical groups for boundary lines but meshio didn't write line cells,
        # prefer reading via the gmsh Python API for robust retrieval of physical point groups.

    # summary
    num_boundary = int(is_on_boundary.sum())
    #print(f"Total points: {n_points}; boundary points: {num_boundary}")

    L = np.max(points[:,0])

    # Cell 3 - assemble A and M for the axisymmetric TM H_phi eigenproblem
    # PDE for H_phi:
    #   d2H/dz2 + d2H/dr2 + (1/r) dH/dr - H/r^2 + k^2 H = 0
    # Weak form:
    #   int r * grad(H)·grad(v) dA + int (1/r) * H * v dA + int_boundary n_r * H * v ds
    #       = k^2 * int r * H * v dA
    # where the boundary term applies on PEC walls, and H_phi = 0 only on the axis.
    n_nodes = points.shape[0]
    n_tris = cells.shape[0]

    tri_centroid = np.zeros((n_tris, 2))
    tri_area = np.zeros(n_tris)
    tri_grads = np.zeros((n_tris, 3, 2))  # grad phi_j = [d/dz, d/dr]

    for t_idx, tri in enumerate(cells):
        coords = points[tri]
        tri_centroid[t_idx] = coords.mean(axis=0)
        x1, y1 = coords[0]
        x2, y2 = coords[1]
        x3, y3 = coords[2]
        tri_area[t_idx] = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

        A_loc = np.array([
            [1.0, coords[0, 0], coords[0, 1]],
            [1.0, coords[1, 0], coords[1, 1]],
            [1.0, coords[2, 0], coords[2, 1]],
        ])
        invA = np.linalg.inv(A_loc)
        for local_j in range(3):
            coef = invA[:, local_j]
            tri_grads[t_idx, local_j, 0] = coef[1]
            tri_grads[t_idx, local_j, 1] = coef[2]

    # Build boundary edges from triangle connectivity.
    edge_to_tri = {}
    for t_idx, tri in enumerate(cells):
        local_edges = [(0, 1), (1, 2), (2, 0)]
        for a, b in local_edges:
            i = int(tri[a])
            j = int(tri[b])
            key = tuple(sorted((i, j)))
            edge_to_tri.setdefault(key, []).append(t_idx)
    boundary_edges = [edge for edge, owners in edge_to_tri.items() if len(owners) == 1]

    rowA = []
    colA = []
    dataA = []
    rowM = []
    colM = []
    dataM = []

    shape_mass = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=float) / 12.0
    edge_mass = np.array([[2, 1], [1, 2]], dtype=float) / 6.0

    for t_idx, tri in enumerate(cells):
        area = tri_area[t_idx]
        r_c = max(tri_centroid[t_idx, 1], 1e-12)
        grads = tri_grads[t_idx]

        M_loc = area * r_c * shape_mass
        K_grad = np.zeros((3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                K_grad[i, j] = area * r_c * float(grads[i] @ grads[j])

        # Extra azimuthal term from the vector Laplacian.
        K_az = area * (1.0 / r_c) * shape_mass
        A_loc = K_grad + K_az

        for i_local, i_global in enumerate(tri):
            for j_local, j_global in enumerate(tri):
                rowA.append(int(i_global)); colA.append(int(j_global)); dataA.append(A_loc[i_local, j_local])
                rowM.append(int(i_global)); colM.append(int(j_global)); dataM.append(M_loc[i_local, j_local])

    # Robin term on the metal wall: int n_r * H * v ds.
    # Axis edges are excluded and enforced separately with H_phi = 0.
    axis_tol = max(1e-10, 0.5 * np.min(np.diff(np.unique(np.round(points[:,1], 12))))) if points.shape[0] > 1 else 1e-10
    robin_edges = []
    for edge in boundary_edges:
        i, j = edge
        p0 = points[i]
        p1 = points[j]
        if abs(p0[1]) < 1e-9 and abs(p1[1]) < 1e-9:
            continue

        owner = edge_to_tri[edge][0]
        centroid = tri_centroid[owner]
        midpoint = 0.5 * (p0 + p1)
        tangent = p1 - p0
        length = np.linalg.norm(tangent)
        if length <= 0:
            continue

        n1 = np.array([tangent[1], -tangent[0]], dtype=float) / length
        n2 = -n1
        outward_hint = midpoint - centroid
        normal = n1 if np.dot(n1, outward_hint) > np.dot(n2, outward_hint) else n2
        n_r = normal[1]

        r_m = max(midpoint[1], 1e-12)
        A_edge = n_r * length * edge_mass
        globals_edge = [i, j]
        for a_local, a_global in enumerate(globals_edge):
            for b_local, b_global in enumerate(globals_edge):
                rowA.append(int(a_global)); colA.append(int(b_global)); dataA.append(A_edge[a_local, b_local])
        robin_edges.append((i, j, n_r, r_m, length))

    A_mat = sp.coo_matrix((dataA, (rowA, colA)), shape=(n_nodes, n_nodes)).tocsr()
    M_mat = sp.coo_matrix((dataM, (rowM, colM)), shape=(n_nodes, n_nodes)).tocsr()

    #print("Assembled matrices: A nnz =", A_mat.nnz, ", M nnz =", M_mat.nnz)
    #print("Boundary edges =", len(boundary_edges), ", Robin wall edges =", len(robin_edges))

    # Cell 4 - identify Dirichlet nodes
    # For the H_phi formulation, only the symmetry axis r = 0 is Dirichlet.
    axis_nodes = np.where(np.isclose(points[:,1], 0.0, atol=1e-9))[0]
    aperture_nodes = np.where(np.isclose(points[:,0],0.0, atol= 1e-9))[0]
    exit_nodes = np.where(np.isclose(points[:,0], L, atol= 1e-9))[0]

    dirichlet_nodes = np.union1d(axis_nodes,aperture_nodes) 
    dirichlet_nodes = np.union1d(dirichlet_nodes,exit_nodes)
    dirichlet_mask = np.zeros(n_nodes, dtype=bool)
    dirichlet_mask[dirichlet_nodes] = True
    #print("Axis/Dirichlet nodes:", dirichlet_nodes.size)

    free_idx = np.where(~dirichlet_mask)[0]
    n_free = free_idx.size
    #print("Free DOFs:", n_free)

    perm = np.concatenate((free_idx, dirichlet_nodes))
    invperm = np.zeros_like(perm)
    invperm[perm] = np.arange(n_nodes)

    A_perm = A_mat[perm,:][:,perm].tocsr()
    M_perm = M_mat[perm,:][:,perm].tocsr()
    A_red = A_perm[:n_free, :n_free].tocsr()
    M_red = M_perm[:n_free, :n_free].tocsr()

    # Cell 5 - eigen solve
    k_eigs = n_modes  # number of eigenpairs
    c = 299792458.0

    # Solve the reduced generalized eigenproblem A_red h = lambda M_red h.
    # sigma = 0 targets the lowest positive eigenvalues without depending on the driven solve cell.
    vals, vecs = spla.eigsh(A_red, k=min(k_eigs, n_free - 2), M=M_red, sigma=0.0, which='LM', tol=1e-9, maxiter=8000)

    idx = np.argsort(np.real(vals))
    vals = np.maximum(np.real(vals[idx]), 0.0)
    vecs = vecs[:, idx]

    kvals = np.sqrt(vals)
    freqs = kvals * c / (2*np.pi)
    #print("Frequencies (MHz):", freqs/1e6)


    mode_index =0
    H_free = vecs[:, mode_index].astype(np.complex128)
    H_full = np.zeros(n_nodes, dtype=np.complex128)
    H_full[free_idx] = H_free

    if np.max(np.abs(H_full)) > 0:
        H_full = H_full / np.max(np.abs(H_full))

    # Cell 7 - compute gradients, reconstruct E fields, and plot field lines


    # Compute nodal gradients from the selected H_phi mode.
    n_tri = cells.shape[0]
    tri_gradH = np.zeros((n_tri, 2), dtype=np.complex128)
    for t_idx, tri in enumerate(cells):
        grads = tri_grads[t_idx]
        H_local = H_full[tri]
        tri_gradH[t_idx, :] = H_local @ grads

    gradH_nodes = np.zeros((n_nodes, 2), dtype=np.complex128)
    area_accum = np.zeros(n_nodes, dtype=float)
    for t_idx, tri in enumerate(cells):
        a = tri_area[t_idx]
        for ni in tri:
            gradH_nodes[ni] += tri_gradH[t_idx] * a
            area_accum[ni] += a
    nonzero = area_accum > 0
    gradH_nodes[nonzero] /= area_accum[nonzero][:, None]
    gradH_nodes[~nonzero] = 0.0

    dH_dz = gradH_nodes[:, 0]
    dH_dr = gradH_nodes[:, 1]

    eps0 = 8.8541878128e-12
    omega = 2*np.pi * freqs[mode_index]
    prefactor = 1.0 / (1j * omega * eps0)

    H_nodes = H_full
    r_nodes = points[:, 1]
    r_safe = np.maximum(r_nodes, 1e-12)

    E_r_nodes = -prefactor * dH_dz
    E_z_nodes =  prefactor * (dH_dr + H_nodes / r_safe)

    Ez_plot = E_z_nodes.imag
    Er_plot = E_r_nodes.imag

    E_total = [Ez_plot,Er_plot]
    if with_H_field==True:
        return freqs, E_total, H_nodes
    
    else:
        return  freqs, E_total
