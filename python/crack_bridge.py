"""Conservative filling of small open/branched boundary cracks by bridging existing boundary vertices.

Context: after inconsistent winding is repaired and small *simple closed* boundary loops are filled
(hole_fill.py), many tiny dark pinholes/slits remain where the outer sheet ends in non-simple
boundary chains (open chains, branched chains, or chains meeting non-manifold junctions). Simply
capping every chain with a fan to its own centroid does not close these gaps and can disturb the
global winding repair when done before it.

This module runs *after* winding repair. It never changes existing vertices, colours, normals or
faces; it only appends small triangles that bridge an eligible boundary edge to the nearest
boundary vertex lying across the missing side of the crack on the same surface layer:
  * eligible boundary edges belong to non-simple boundary components (not simple closed loops /
    outer borders already handled/rejected by hole_fill.py) with at most max_component_edges
    edges and a bounding-box diagonal at most max_component_diag_fraction of the model diagonal;
  * the partner vertex must be within radius_fraction * model_diagonal of the edge midpoint, lie
    on the opposite side of the boundary edge from its incident face, lie within
    depth_fraction * model_diagonal of the local tangent plane (same surface layer, not a
    recessed background layer), and have a smooth normal aligned with the edge's smooth normal
    (normal_dot).
Each pass is deterministic and uses only existing boundary vertices, so no new vertices are created.
A second pass can close small gaps left beside the first-pass bridges.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _boundary_edges(idx):
    """Return boundary edges (u, v, adjacent_face) in a deterministic order."""
    F = len(idx)
    faces = np.repeat(np.arange(F, dtype=np.int64), 3)
    u = idx.reshape(-1).astype(np.int64)
    v = idx[:, [1, 2, 0]].reshape(-1).astype(np.int64)
    lo = np.minimum(u, v).astype(np.uint64)
    hi = np.maximum(u, v).astype(np.uint64)
    keys = (lo << np.uint64(32)) | hi
    order = np.argsort(keys, kind="stable")
    skeys = keys[order]
    starts = np.flatnonzero(np.r_[True, skeys[1:] != skeys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    single = (ends - starts) == 1
    pos = order[starts[single]]
    return u[pos], v[pos], faces[pos], int(single.sum())


def _boundary_components(P, bu, bv):
    """Connected components of the undirected boundary graph, with edge/vertex counts and bbox diagonal."""
    B = len(bu)
    uniq, binv = np.unique(np.r_[bu, bv], return_inverse=True)
    a = binv[:B].astype(np.int64)
    b = binv[B:].astype(np.int64)
    nb = len(uniq)
    deg = np.bincount(a, minlength=nb) + np.bincount(b, minlength=nb)
    graph = coo_matrix((np.ones(2 * B, dtype=np.uint8), (np.r_[a, b], np.r_[b, a])), shape=(nb, nb))
    nc, lab = connected_components(graph, directed=False)
    ce = np.bincount(lab[a], minlength=nc)
    cv = np.bincount(lab, minlength=nc)
    bad = np.bincount(lab, weights=(deg != 2).astype(np.int64), minlength=nc)
    simple = (ce >= 3) & (ce == cv) & (bad == 0)
    pts = P[uniq]
    mins = np.full((nc, 3), np.inf)
    maxs = np.full((nc, 3), -np.inf)
    np.minimum.at(mins, lab, pts)
    np.maximum.at(maxs, lab, pts)
    diag = np.linalg.norm(maxs - mins, axis=1)
    return dict(uniq=uniq, lab=lab, ce=ce, simple=simple, diag=diag, edge_comp=lab[a])


def bridge_small_cracks(positions, normals, idx,
                        max_component_edges=16,
                        max_component_diag_fraction=0.012,
                        radius_fraction=0.0030,
                        depth_fraction=0.0025,
                        normal_dot=0.3,
                        passes=2):
    """Append bounded bridge triangles across small non-simple boundary cracks.

    Parameters are fractions of the model bounding-box diagonal (except max_component_edges,
    normal_dot and passes). Returns (new_idx, stats); positions/normals are read-only inputs.
    """
    if int(max_component_edges) < 1:
        raise ValueError("max_component_edges must be at least 1")
    if not (0.0 < max_component_diag_fraction <= 1.0):
        raise ValueError("max_component_diag_fraction must be in (0, 1]")
    if not (0.0 < radius_fraction <= 1.0):
        raise ValueError("radius_fraction must be in (0, 1]")
    if not (0.0 < depth_fraction <= 1.0):
        raise ValueError("depth_fraction must be in (0, 1]")
    if not (-1.01 <= normal_dot <= 1.0):
        raise ValueError("normal_dot must be in [-1, 1]")
    if int(passes) < 1:
        raise ValueError("passes must be at least 1")

    t0 = time.monotonic()
    P = np.asarray(positions, dtype=np.float64)
    N = np.asarray(normals, dtype=np.float64)
    nlen = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.maximum(nlen, 1e-30)
    out_idx = np.asarray(idx, dtype=np.int64).copy()
    scale = float(np.linalg.norm(P.max(0) - P.min(0)))
    area_tol = max(scale * scale * 1e-12, 1e-30)
    radius = float(radius_fraction) * scale
    depth_tol = float(depth_fraction) * scale
    added_tri_keys = set()
    stats = {
        "method": "boundary_edge_to_opposite_lip_vertex_bridge",
        "max_component_edges": int(max_component_edges),
        "max_component_diag_fraction": float(max_component_diag_fraction),
        "radius_fraction": float(radius_fraction),
        "depth_fraction": float(depth_fraction),
        "normal_dot": float(normal_dot),
        "passes_requested": int(passes),
        "passes_run": 0,
        "passes": [],
        "added_faces": 0,
    }

    for pass_i in range(int(passes)):
        F = len(out_idx)
        bu, bv, bf, B = _boundary_edges(out_idx)
        if B == 0:
            break
        bc = _boundary_components(P, bu, bv)
        elig_comp = ((~bc["simple"])
                     & (bc["ce"] >= 1)
                     & (bc["ce"] <= int(max_component_edges))
                     & (bc["diag"] <= float(max_component_diag_fraction) * scale))
        be_elig = elig_comp[bc["edge_comp"]]
        E = int(be_elig.sum())
        pstats = {
            "pass": pass_i + 1,
            "faces_in": int(F),
            "boundary_edges_in": int(B),
            "eligible_components": int(elig_comp.sum()),
            "eligible_edges": E,
            "bridged_edges": 0,
            "no_partner": 0,
            "degenerate": 0,
            "duplicate_skipped": 0,
            "added_faces": 0,
        }
        if E == 0:
            stats["passes"].append(pstats)
            stats["passes_run"] = pass_i + 1
            break

        a_e = bu[be_elig].astype(np.int64)
        b_e = bv[be_elig].astype(np.int64)
        f_e = bf[be_elig].astype(np.int64)
        tri = out_idx[f_e]
        tp = P[tri]
        fn = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
        fn_len = np.linalg.norm(fn, axis=1)
        fn = fn / np.maximum(fn_len[:, None], 1e-30)
        ns = N[a_e] + N[b_e]
        ns_len = np.linalg.norm(ns, axis=1)
        ns = ns / np.maximum(ns_len[:, None], 1e-30)
        flip = np.einsum("ij,ij->i", fn, ns) < 0.0
        fn[flip] *= -1.0
        ev = P[b_e] - P[a_e]
        outside = -np.cross(fn, ev)
        out_len = np.linalg.norm(outside, axis=1)
        outside = outside / np.maximum(out_len[:, None], 1e-30)
        mid = 0.5 * (P[a_e] + P[b_e])
        valid_edge = (fn_len > 1e-30) & (ns_len > 1e-12) & (out_len > 1e-30)

        # KD-tree over boundary vertices only (positions of bc['uniq']).
        bverts = bc["uniq"]
        tree = cKDTree(P[bverts])
        cand_lists = tree.query_ball_point(mid, r=radius)
        lens = np.fromiter((len(c) for c in cand_lists), dtype=np.int64, count=E)
        total = int(lens.sum())
        if total:
            cand_flat = np.fromiter((v for lst in cand_lists for v in lst), dtype=np.int64, count=total)
            pair_edge = np.repeat(np.arange(E, dtype=np.int64), lens)
            wv = bverts[cand_flat]
            d = P[wv] - mid[pair_edge]
            dist = np.linalg.norm(d, axis=1)
            side = np.einsum("ij,ij->i", d, outside[pair_edge])
            depth = np.abs(np.einsum("ij,ij->i", d, ns[pair_edge]))
            ndot = np.einsum("ij,ij->i", N[wv], ns[pair_edge])
            in_tri = np.zeros(total, dtype=bool)
            for c in range(3):
                in_tri |= wv == tri[pair_edge, c]
            ok = ((wv != a_e[pair_edge]) & (wv != b_e[pair_edge]) & ~in_tri
                  & (dist > 1e-12) & (side >= 0.25 * dist) & (depth <= depth_tol)
                  & (ndot >= float(normal_dot)) & valid_edge[pair_edge])
            if np.any(ok):
                pe = pair_edge[ok]
                dd = dist[ok]
                ww = wv[ok]
                # deterministic: per edge choose smallest distance, tie-break by smallest vertex id
                order = np.lexsort((ww, dd, pe))
                pe_s = pe[order]
                first = np.r_[True, pe_s[1:] != pe_s[:-1]]
                chosen_edge = pe_s[first]
                chosen_w = ww[order][first]
            else:
                chosen_edge = np.empty(0, dtype=np.int64)
                chosen_w = np.empty(0, dtype=np.int64)
        else:
            chosen_edge = np.empty(0, dtype=np.int64)
            chosen_w = np.empty(0, dtype=np.int64)

        pstats["no_partner"] = E - int(len(chosen_edge))
        new_faces = []
        for ei, w in zip(chosen_edge.tolist(), chosen_w.tolist()):
            a = int(a_e[ei]); b = int(b_e[ei])
            cr = np.cross(P[b] - P[a], P[w] - P[a])
            area = float(np.linalg.norm(cr))
            if area <= area_tol:
                pstats["degenerate"] += 1
                continue
            key = (a, b, w) if a < b < w else tuple(sorted((a, b, w)))
            if key in added_tri_keys:
                pstats["duplicate_skipped"] += 1
                continue
            added_tri_keys.add(key)
            if float(cr @ ns[ei]) < 0.0:
                new_faces.append((b, a, w))
            else:
                new_faces.append((a, b, w))
        pstats["bridged_edges"] = int(len(chosen_edge))
        pstats["added_faces"] = int(len(new_faces))
        if new_faces:
            out_idx = np.vstack([out_idx, np.asarray(new_faces, dtype=np.int64)])
        stats["passes"].append(pstats)
        stats["passes_run"] = pass_i + 1
        stats["added_faces"] += int(len(new_faces))
        if not new_faces:
            break

    stats["seconds"] = round(time.monotonic() - t0, 3)
    return out_idx, stats
