"""Non-destructive filling of small boundary cycles (tiny pinholes) in dense GLB meshes.

Unlike a global non-manifold edge removal pass, this keeps every original face,
vertex position and vertex colour, and only adds triangle fans inside closed
boundary loops whose perimeter is small relative to the model.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def fill_small_holes(positions, faces, colors_raw, color_acc, normals=None,
                     max_edges=128, max_diag_fraction=0.05):
    """Fill small simple boundary cycles with a vertex-coloured centre fan.

    Returns (positions, faces, colors_raw, normals_or_None, stats).
    Existing vertices keep their order; new centre vertices are appended.
    """
    t0 = time.monotonic()
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    colors_raw = np.asarray(colors_raw)
    V, F = len(positions), len(faces)
    stats = {
        "hole_fill_method": "small_boundary_cycle_fan",
        "boundary_edges_in": 0,
        "boundary_cycles_simple": 0,
        "boundary_cycles_filled": 0,
        "boundary_edges_filled": 0,
        "added_vertices": 0,
        "added_faces": 0,
        "outer_boundary_cycles_skipped": 0,
        "max_cycle_edges": int(max_edges),
        "max_cycle_diag_fraction": float(max_diag_fraction),
    }
    if F == 0 or V == 0:
        stats["hole_fill_seconds"] = round(time.monotonic() - t0, 3)
        return positions, faces, colors_raw, normals, stats

    # Boundary edges: unordered vertex pairs that occur in exactly one triangle.
    u = faces.reshape(-1)
    v = faces[:, [1, 2, 0]].reshape(-1)
    lo = np.minimum(u, v).astype(np.uint64)
    hi = np.maximum(u, v).astype(np.uint64)
    keys = (lo << np.uint64(32)) | hi
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    bmask = cnt[inv] == 1
    B = int(bmask.sum())
    stats["boundary_edges_in"] = B
    if B == 0:
        stats["hole_fill_seconds"] = round(time.monotonic() - t0, 3)
        return positions, faces, colors_raw, normals, stats

    bu, bv = u[bmask], v[bmask]
    bkeys = keys[bmask]
    # Boundary half-edges sorted by unordered edge key, for fan orientation.
    b_order = np.argsort(bkeys, kind="stable")
    bkeys_sorted = bkeys[b_order]
    bu_sorted, bv_sorted = bu[b_order], bv[b_order]
    bf_sorted = np.repeat(np.arange(F, dtype=np.int64), 3)[bmask][b_order]
    # For each boundary edge, direction into its existing face interior.
    tri = faces[bf_sorted]
    tp = positions[tri].astype(np.float64)
    fn = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
    fn_len = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(fn_len[:, None], 1e-30)
    fn[fn_len <= 1e-30] = 0.0
    edge_vec = positions[bv_sorted].astype(np.float64) - positions[bu_sorted].astype(np.float64)
    inside_dir = np.cross(fn, edge_vec)
    uniq, binv = np.unique(np.r_[bu, bv], return_inverse=True)
    nb = len(uniq)
    a, b = binv[:B], binv[B:]

    # Boundary graph (undirected) in CSR-like arrays.
    deg = np.bincount(a, minlength=nb) + np.bincount(b, minlength=nb)
    src = np.r_[a, b]
    dst = np.r_[b, a]
    nbr_order = np.argsort(src, kind="stable")
    nbrs = dst[nbr_order]
    offsets = np.r_[0, np.cumsum(np.bincount(src, minlength=nb))]

    graph = coo_matrix((np.ones(2 * B, dtype=np.uint8), (src, dst)), shape=(nb, nb))
    ncomp, lab = connected_components(graph, directed=False)
    comp_edges = np.bincount(lab[a], minlength=ncomp)
    comp_verts = np.bincount(lab, minlength=ncomp)
    comp_bad = np.bincount(lab, weights=(deg != 2).astype(np.int64), minlength=ncomp)
    # A simple cycle: at least 3 edges, every vertex has boundary degree exactly 2.
    is_simple_cycle = (comp_edges >= 3) & (comp_edges == comp_verts) & (comp_bad == 0)
    stats["boundary_cycles_simple"] = int(is_simple_cycle.sum())
    candidates = np.flatnonzero(is_simple_cycle)
    if len(candidates) == 0:
        stats["hole_fill_seconds"] = round(time.monotonic() - t0, 3)
        return positions, faces, colors_raw, normals, stats

    vorder = np.argsort(lab, kind="stable")
    vstarts = np.r_[0, np.cumsum(comp_verts)]
    scale = float(np.linalg.norm(positions.max(0) - positions.min(0)))
    max_diag = max_diag_fraction * scale

    # Decode colours once for averaging the new centre vertices.
    ct = color_acc["componentType"]
    if ct == 5126:
        color_dec = colors_raw.astype(np.float64)
        color_denom = 1.0
    else:
        color_denom = float(np.iinfo(colors_raw.dtype).max)
        color_dec = colors_raw.astype(np.float64) / color_denom

    new_pos, new_col, new_nor, new_faces = [], [], [], []
    filled_edges = 0
    next_id = V
    largest = 0
    skipped_outer = 0
    for comp in candidates:
        n = int(comp_edges[comp])
        if n > max_edges:
            continue
        verts_compact = vorder[vstarts[comp]:vstarts[comp + 1]]
        orig_verts = uniq[verts_compact]
        pts = positions[orig_verts]
        diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        if diag > max_diag:
            continue
        # Walk the degree-2 cycle.
        seq = [int(verts_compact[0])]
        prev = -1
        cur = seq[0]
        ok = True
        for _ in range(n - 1):
            s, e = offsets[cur], offsets[cur + 1]
            if e - s != 2:
                ok = False
                break
            n0, n1 = int(nbrs[s]), int(nbrs[s + 1])
            nxt = n1 if n0 == prev else n0
            if nxt in seq:  # premature loop: malformed cycle
                ok = False
                break
            seq.append(nxt)
            prev, cur = cur, nxt
        if not ok or len(seq) != n:
            continue
        s, e = offsets[cur], offsets[cur + 1]
        if e - s != 2 or seq[0] not in (int(nbrs[s]), int(nbrs[s + 1])):
            continue
        cyc = uniq[np.asarray(seq, dtype=np.int64)]
        # Fan triangles around the centre. Each fan face is oriented opposite
        # to the existing face on its boundary edge, so it is already consistent
        # even when winding repair is disabled; repair_winding resolves the rest.
        cyc_next = np.roll(cyc, -1)
        lo_c = np.minimum(cyc, cyc_next).astype(np.uint64)
        hi_c = np.maximum(cyc, cyc_next).astype(np.uint64)
        pair_keys = (lo_c << np.uint64(32)) | hi_c
        at = np.searchsorted(bkeys_sorted, pair_keys)
        if np.any(at >= len(bkeys_sorted)) or not np.array_equal(bkeys_sorted[at], pair_keys):
            continue
        cyc_pos = positions[cyc].astype(np.float64)
        center64 = cyc_pos.mean(0)
        # True holes lie on the opposite side of their boundary edges from the
        # existing faces. An outer border of an open sheet has the centroid on
        # the face side; capping it would duplicate/cover the sheet, so skip.
        mids = 0.5 * (cyc_pos + positions[np.roll(cyc, -1)].astype(np.float64))
        if float(np.einsum("ij,ij->i", center64 - mids, inside_dir[at]).mean()) > 0.0:
            skipped_outer += 1
            continue
        same_dir = (bu_sorted[at] == cyc) & (bv_sorted[at] == cyc_next)
        center = center64.astype(np.float32)
        center_col = np.clip(color_dec[cyc].mean(0), 0.0, 1.0)
        center_id = next_id
        next_id += 1
        new_pos.append(center)
        if ct == 5126:
            new_col.append(center_col.astype(np.float32))
        else:
            new_col.append(np.rint(center_col * color_denom).astype(colors_raw.dtype))
        if normals is not None:
            nmean = normals[cyc].astype(np.float64).mean(0)
            nl = float(np.linalg.norm(nmean))
            new_nor.append((nmean / nl).astype(np.float32) if nl > 1e-12 else np.zeros(3, np.float32))
        fan = np.empty((n, 3), dtype=np.int64)
        fan[:, 0] = np.where(same_dir, cyc_next, cyc)
        fan[:, 1] = np.where(same_dir, cyc, cyc_next)
        fan[:, 2] = center_id
        new_faces.append(fan)
        filled_edges += n
        largest = max(largest, n)

    if not new_faces:
        stats["outer_boundary_cycles_skipped"] = int(skipped_outer)
        stats["hole_fill_seconds"] = round(time.monotonic() - t0, 3)
        return positions, faces, colors_raw, normals, stats

    all_faces = np.vstack([faces] + new_faces)
    all_pos = np.vstack([positions, np.asarray(new_pos, dtype=np.float32)])
    all_col = np.vstack([colors_raw, np.asarray(new_col, dtype=colors_raw.dtype)])
    all_nor = None
    if normals is not None:
        all_nor = np.vstack([normals.astype(np.float32, copy=False), np.asarray(new_nor, dtype=np.float32)])
    stats.update({
        "boundary_cycles_filled": int(len(new_faces)),
        "boundary_edges_filled": int(filled_edges),
        "added_vertices": int(len(new_pos)),
        "added_faces": int(len(all_faces) - F),
        "outer_boundary_cycles_skipped": int(skipped_outer),
        "largest_cycle_edges_filled": int(largest),
        "hole_fill_seconds": round(time.monotonic() - t0, 3),
    })
    return all_pos, all_faces, all_col, all_nor, stats
