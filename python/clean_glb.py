"""Repair inconsistent triangle winding in TRELLIS.2 GLBs and recompute smooth normals.

Why: adjacent triangles in the raw export can point opposite ways. Area-weighted
smooth normals then oscillate, showing dark rectangular flecks in Blender Solid
and rendered views even though the mesh has no holes.

Usage:
    python clean_glb.py input.glb output.glb

The input is never modified. Vertex positions and raw colour values are preserved.
The tool accepts only the simple mesh layout written by TRELLIS.2's SaveGLB
(one indexed triangle primitive with POSITION, NORMAL, COLOR_0 and no embedded
textures, skins, animation, morph targets or extensions); unsupported files are
rejected before any output is written.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
DTYPES = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5124: "<i4", 5125: "<u4", 5126: "<f4"}
UNSIGNED = {5121, 5123, 5125}
INT_LIMITS = {5120: (-128, 127), 5121: (0, 255), 5122: (-32768, 32767), 5123: (0, 65535), 5124: (-2147483648, 2147483647), 5125: (0, 4294967295), 5126: None}
SUPPORTED_ATTRS = frozenset({"POSITION", "NORMAL", "COLOR_0"})
UNSUPPORTED_TOP_LEVEL = ("textures", "images", "samplers", "skins", "animations", "cameras")


class GlbError(ValueError):
    pass

WRITER_ID = "clean_glb.py/crack-bridge-v4"


def read_glb(path: Path):
    raw = path.read_bytes()
    if len(raw) < 20:
        raise GlbError("Truncated GLB: file is shorter than the 20-byte header plus first chunk header")
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise GlbError("Not a GLB 2.0 file")
    if length != len(raw):
        raise GlbError(f"GLB header length {length} does not match file size {len(raw)}")
    chunks = []
    pos = 12
    while pos < length:
        if pos + 8 > length:
            raise GlbError("Truncated GLB chunk header")
        size, kind = struct.unpack_from("<II", raw, pos)
        if size % 4 or size > length - pos - 8:
            raise GlbError("GLB chunk is unaligned or extends beyond the file")
        chunks.append((kind, raw[pos + 8:pos + 8 + size]))
        pos += 8 + size
    if pos != length or not chunks or chunks[0][0] != 0x4E4F534A:
        raise GlbError("GLB must begin with a JSON chunk and end exactly at the declared length")
    js = chunks[0][1].rstrip(b" \t\r\n\0").decode("utf-8")
    try:
        doc = json.loads(js)
    except json.JSONDecodeError as exc:
        raise GlbError(f"Invalid GLB JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise GlbError("GLB JSON root must be an object")
    bins = [data for kind, data in chunks if kind == 0x004E4942]
    if len(bins) > 1:
        raise GlbError("GLB has more than one BIN chunk")
    binary = bins[0] if bins else b""
    return doc, binary


def validate_document(doc, binary):
    asset = doc.get("asset")
    if not isinstance(asset, dict) or not str(asset.get("version", "")).startswith("2."):
        raise GlbError("GLB asset.version must be 2.x")
    for key in ("extensionsUsed", "extensionsRequired"):
        if doc.get(key):
            raise GlbError(f"Unsupported GLB {key}: refusing to discard extensions")
    for key in UNSUPPORTED_TOP_LEVEL:
        if doc.get(key):
            raise GlbError(f"Unsupported GLB data '{key}': refusing to discard embedded assets")
    buffers = doc.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1:
        raise GlbError("Expected exactly one embedded GLB buffer")
    buf = buffers[0]
    if "uri" in buf:
        raise GlbError("External buffer URIs are not supported")
    declared = buf.get("byteLength")
    if not isinstance(declared, int) or declared < 0 or not binary or len(binary) < declared or len(binary) - declared >= 4:
        raise GlbError("GLB BIN chunk is missing, truncated, or larger than the declared buffer length")
    if not isinstance(doc.get("bufferViews"), list) or not isinstance(doc.get("accessors"), list):
        raise GlbError("GLB lacks bufferViews or accessors")
    meshes = doc.get("meshes")
    if not isinstance(meshes, list) or len(meshes) != 1 or not isinstance(meshes[0], dict):
        raise GlbError("Expected exactly one mesh")
    prims = meshes[0].get("primitives")
    if not isinstance(prims, list) or len(prims) != 1 or not isinstance(prims[0], dict):
        raise GlbError("Expected exactly one mesh primitive")
    prim = prims[0]
    if prim.get("mode", 4) != 4:
        raise GlbError("Only TRIANGLES primitives (mode 4) are supported")
    if "indices" not in prim:
        raise GlbError("Primitive must be indexed")
    attrs = prim.get("attributes")
    if not isinstance(attrs, dict) or set(attrs) != SUPPORTED_ATTRS:
        raise GlbError("Primitive must have exactly POSITION, NORMAL and COLOR_0 attributes")
    for forbidden in ("targets", "extensions"):
        if prim.get(forbidden):
            raise GlbError(f"Primitive.{forbidden} is unsupported; refusing to discard it")
    return prim


def _checked_accessor(doc, binary, index):
    if not isinstance(index, int) or not 0 <= index < len(doc["accessors"]):
        raise GlbError(f"Accessor index {index!r} is out of range")
    acc = doc["accessors"][index]
    if not isinstance(acc, dict) or "bufferView" not in acc:
        raise GlbError("Accessor has no bufferView (implicit/sparse accessors are unsupported)")
    if acc.get("sparse") is not None:
        raise GlbError("Sparse accessors are unsupported")
    if acc.get("type") not in COMPONENTS:
        raise GlbError(f"Unknown accessor type {acc.get('type')!r}")
    ct = acc.get("componentType")
    if ct not in DTYPES:
        raise GlbError(f"Unknown accessor componentType {ct!r}")
    if ct == 5126 and acc.get("normalized"):
        raise GlbError("Float accessor cannot be marked normalized")
    count = acc.get("count")
    if not isinstance(count, int) or count < 0:
        raise GlbError("Accessor count must be a non-negative integer")
    view_i = acc["bufferView"]
    views = doc["bufferViews"]
    if not isinstance(view_i, int) or not 0 <= view_i < len(views):
        raise GlbError("Accessor bufferView is out of range")
    view = views[view_i]
    if not isinstance(view, dict) or view.get("buffer", 0) != 0:
        raise GlbError("Only accessors in embedded buffer 0 are supported")
    byte_offset = acc.get("byteOffset", 0)
    view_offset = view.get("byteOffset", 0)
    view_length = view.get("byteLength")
    if not all(isinstance(x, int) and x >= 0 for x in (byte_offset, view_offset, view_length)):
        raise GlbError("Invalid accessor/bufferView byte offsets")
    if "byteStride" in view and view["byteStride"] is not None:
        stride = view["byteStride"]
    else:
        stride = 0
    width = COMPONENTS[acc["type"]]
    dtype = np.dtype(DTYPES[ct])
    row_bytes = dtype.itemsize * width
    if stride == 0:
        stride = row_bytes
    if stride < row_bytes:
        raise GlbError("bufferView byteStride is smaller than one element")
    if count == 0:
        return np.empty((0, width) if width > 1 else (0,), dtype=dtype), acc
    end = byte_offset + (count - 1) * stride + row_bytes
    if view_offset + view_length > len(binary) or end > view_length:
        raise GlbError("Accessor reads beyond its bufferView or the BIN chunk")
    start = view_offset + byte_offset
    if stride == row_bytes:
        arr = np.frombuffer(binary, dtype=dtype, count=count * width, offset=start).reshape(count, width) if width > 1 else np.frombuffer(binary, dtype=dtype, count=count, offset=start)
    else:
        arr = np.ndarray((count, width), dtype=dtype, buffer=binary, offset=start, strides=(stride, dtype.itemsize))
    return np.array(arr, copy=True), acc


def read_accessor(doc, binary, index):
    return _checked_accessor(doc, binary, index)[0]


def _normalized_colors(raw, acc):
    """Raw colour values as float32 in the glTF interpretation, only for validation/statistics."""
    if acc.get("componentType") == 5126:
        out = raw.astype(np.float32)
        if not np.isfinite(out).all():
            raise GlbError("COLOR_0 contains non-finite values")
        return out
    ct = acc["componentType"]
    lo, hi = INT_LIMITS[ct]
    if not len(raw):
        return raw.astype(np.float32)
    actual_lo, actual_hi = int(raw.min()), int(raw.max())
    if actual_lo < lo or actual_hi > hi:
        raise GlbError("COLOR_0 integers exceed component range")
    if not acc.get("normalized", False):
        return raw.astype(np.float32)
    if ct in (5121, 5123, 5125):
        return (raw.astype(np.float32) / hi)
    # signed normalized: clamp to [-1, 1] per glTF 2.0
    return np.clip(raw.astype(np.float32) / hi, -1.0, 1.0)


def welding_groups(positions, tolerance):
    """Quantized position groups, matching ComfyUI's MeshSmoothNormals weld for tolerance=1e-5."""
    p = positions.astype(np.float64)
    lo = p.min(0)
    span = max(float((p.max(0) - lo).max()), 1e-30)
    q = np.round((p - lo) / (span * tolerance)).astype(np.int64)
    _, group = np.unique(q, axis=0, return_inverse=True)
    return group, int(group.max()) + 1


def smooth_normals_welded(tri, positions, old_normals, welded, fallback):
    faces = positions[tri]
    fn = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]).astype(np.float64)
    group, groups = welded
    acc = np.zeros((groups, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(acc, group[tri[:, k]], fn)
    normals = acc[group]
    lens = np.linalg.norm(normals, axis=1)
    out = np.zeros_like(normals)
    good = lens > 1e-20
    out[good] = normals[good] / lens[good, None]
    if not np.all(good):
        fallback = fallback.astype(np.float64)
        fl = np.linalg.norm(fallback, axis=1)
        use_fb = (~good) & (fl > 1e-20)
        out[use_fb] = fallback[use_fb] / fl[use_fb, None]
        still = ~good & ~use_fb
        if np.any(still):
            # Deterministic nonzero fallback for isolated/cancelled vertices.
            out[still] = (0.0, 1.0, 0.0)
    if not np.isfinite(out).all():
        raise RuntimeError("Normal computation produced non-finite values")
    return out.astype(np.float32)


def count_conflicts(idx, parity_map=None):
    """Count shared-edge pairs that wind the same direction, using a collision-free sort."""
    F = len(idx)
    if F == 0:
        return {"shared_edge_conflicts": 0, "nonmanifold_edges": 0, "boundary_edges": 0}
    u = idx.reshape(-1).astype(np.int64)
    v = idx[:, [1, 2, 0]].reshape(-1).astype(np.int64)
    lo, hi = np.minimum(u, v).astype(np.uint64), np.maximum(u, v).astype(np.uint64)
    # Vertex indices were validated < 2^32, so an unordered pair fits in 64 bits.
    keys = (lo << np.uint64(32)) | hi
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    direction = u < v
    order = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.arange(len(order), dtype=np.int64) - np.repeat(starts, counts)
    family = order[rank > 0]
    ref = order[np.repeat(starts, counts)[rank > 0]]
    same = direction[family] == direction[ref]
    return {
        "shared_edge_conflicts": int(np.sum(same)),
        "shared_edge_pairs": int(np.sum(counts * (counts - 1) // 2)),
        "nonmanifold_edges": int(np.sum(counts > 2)),
        "boundary_edges": int(np.sum(counts == 1)),
    }


def repair_winding(idx, positions, old_normals, weld_tol=1e-5, enforce_relative=True):
    """Solve a consistent winding per sheet via a maximum-priority spanning forest."""
    idx = idx.copy()
    F = len(idx)
    u64 = idx.reshape(-1).astype(np.uint64)
    v64 = idx[:, [1, 2, 0]].reshape(-1).astype(np.uint64)
    faces = np.repeat(np.arange(F, dtype=np.int64), 3)
    lo, hi = np.minimum(u64, v64), np.maximum(u64, v64)
    keys = (lo << np.uint64(32)) | hi  # each index < 2^32
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    incidence = counts[inverse]  # indexed in original half-edge order
    order = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.arange(len(order), dtype=np.int64) - np.repeat(starts, counts)
    link = rank > 0  # every non-first occurrence in each edge group
    occ = order[link]
    ref = order[np.repeat(starts, counts)[link]]
    fa, fb = faces[ref], faces[occ]
    parity = ((u64[ref] < v64[ref]) == (u64[occ] < v64[occ])).astype(np.uint8)
    mult = incidence[occ]
    valid = fa != fb
    fa, fb, parity, mult = fa[valid], fb[valid], parity[valid], mult[valid]

    # One constraint per unordered face pair. If parallel shared edges exist,
    # retain the strongest (mult==2) and report discarded alternatives.
    fmin, fmax = np.minimum(fa, fb), np.maximum(fa, fb)
    pkeys = (fmin.astype(np.uint64) << np.uint64(32)) | fmax.astype(np.uint64)
    _, p_inverse = np.unique(pkeys, return_inverse=True)
    # Sort by pair id, preferring mult==2 on ties; take first per group. This is
    # vectorized so millions of unique shared edges do not loop in Python.
    porder = np.lexsort((mult != 2, p_inverse))
    pgroups = p_inverse[porder]
    first_per_pair = np.r_[True, pgroups[1:] != pgroups[:-1]]
    chosen = porder[first_per_pair]
    parallel_dropped = len(fa) - len(chosen)
    fa, fb, parity = fmin[chosen], fmax[chosen], parity[chosen]
    weight = np.where(mult[chosen] == 2, 1.0, 2.0).astype(np.float32)

    # adjacency for components and maximum-priority spanning forest
    pair_csr = csr_matrix((np.ones(len(fa) * 2, dtype=np.float32), (np.r_[fa, fb], np.r_[fb, fa])), shape=(F, F))
    ncomp, labels = connected_components(pair_csr, directed=False)
    if enforce_relative:
        weighted = csr_matrix((np.r_[weight, weight], (np.r_[fa, fb], np.r_[fb, fa])), shape=(F, F))
        tree = minimum_spanning_tree(weighted)
        tree = (tree + tree.T).tocsr()
        roots = np.unique(labels, return_index=True)[1].astype(np.int64)
        V = F + 1
        froot = np.full(len(roots), F, dtype=np.int64)
        tr = tree.nonzero()
        rows = np.r_[tr[0], roots, froot]
        cols = np.r_[tr[1], froot, roots]
        graph = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(V, V))
        bfs_order, raw_parent = breadth_first_order(graph, F, directed=True, return_predecessors=True)
        if len(bfs_order) != V:
            raise RuntimeError("Spanning forest did not reach every triangle")
        parent = raw_parent.astype(np.int64).copy()
        parent[parent < 0] = F
        parent[F] = F

        # directed parity lookup for tree edges
        da, db = np.r_[fa, fb].astype(np.uint64), np.r_[fb, fa].astype(np.uint64)
        dkeys = (da << np.uint64(32)) | db
        dpar = np.r_[parity, parity]
        dsort = np.argsort(dkeys, kind="stable")
        d_sorted, dpar_sorted = dkeys[dsort], dpar[dsort]
        node = np.arange(F, dtype=np.uint64)
        nonroot = parent[:F] != F
        lookup = (node[nonroot] << np.uint64(32)) | parent[:F][nonroot].astype(np.uint64)
        at = np.searchsorted(d_sorted, lookup)
        if np.any(at >= len(d_sorted)) or not np.array_equal(d_sorted[at], lookup):
            raise RuntimeError("Tree edge missing from orientation constraints")
        relative = np.zeros(V, dtype=np.uint8)
        relative[:F][nonroot] = dpar_sorted[at]
        relative[F] = 0

        chain = parent.copy()
        while True:
            leap = chain[chain]
            relative = relative ^ relative[chain]
            if np.array_equal(leap, chain):
                break
            chain = leap
        flip = relative[:F].astype(bool)
    else:
        flip = np.zeros(F, dtype=bool)
    conflicts_mask = (parity ^ flip[fa] ^ flip[fb]) != 0
    conflicts = int(np.sum(conflicts_mask))

    relative_idx = idx.copy()
    relative_idx[flip] = relative_idx[flip][:, [0, 2, 1]]

    # Closed manifold components get signed-volume outward orientation; open or
    # non-manifold components keep the sign preferred by the source normal field.
    bad_face = np.any(incidence.reshape(F, 3) != 2, axis=1)
    bad_components = set(labels[bad_face].tolist())
    bad_components.update(labels[fa[conflicts_mask]].tolist())
    bad_components.update(labels[fb[conflicts_mask]].tolist())
    closed = np.ones(ncomp, dtype=bool)
    if bad_components:
        closed[np.fromiter(bad_components, dtype=np.int64)] = False

    p0 = positions[relative_idx[:, 0]].astype(np.float64)
    p1 = positions[relative_idx[:, 1]].astype(np.float64)
    p2 = positions[relative_idx[:, 2]].astype(np.float64)
    cross = np.cross(p1 - p0, p2 - p0)
    face_norm = cross
    areas = np.linalg.norm(face_norm, axis=1)
    align_face = np.einsum(
        "ij,ij->i", face_norm,
        (old_normals[relative_idx[:, 0]] + old_normals[relative_idx[:, 1]] + old_normals[relative_idx[:, 2]]).astype(np.float64),
    )
    align_sum = np.bincount(labels, weights=align_face, minlength=ncomp)
    abs_align = np.bincount(labels, weights=np.abs(align_face), minlength=ncomp)

    # signed volume per component (centered for numerical conditioning)
    fcenter = (p0 + p1 + p2) / 3.0
    fcounts = np.maximum(np.bincount(labels, minlength=ncomp), 1)
    centers = np.stack([np.bincount(labels, weights=fcenter[:, k], minlength=ncomp) / fcounts for k in range(3)], axis=1)
    c0, c1, c2 = p0 - centers[labels], p1 - centers[labels], p2 - centers[labels]
    vol6 = np.einsum("ij,ij->i", c0, np.cross(c1, c2))
    volume = np.bincount(labels, weights=vol6, minlength=ncomp)

    global_flip = np.zeros(ncomp, dtype=bool)
    # Closed orientable manifold: positive signed volume means outward.
    cidx = np.flatnonzero(closed)
    vol_scale = np.bincount(labels, weights=areas * np.linalg.norm(centers[labels] - centers.mean(0), axis=1), minlength=ncomp)
    strong_volume = closed & (np.abs(volume) > 1e-8 * np.maximum(vol_scale, 1e-30))
    global_flip[strong_volume] = volume[strong_volume] < 0
    # Open/non-manifold or numerically degenerate closed components: source normals.
    fallback_mask = ~strong_volume
    global_flip[fallback_mask] = align_sum[fallback_mask] < 0
    ambiguous = fallback_mask & (abs_align <= 1e-12 * np.maximum(np.abs(align_sum), 1e-30))

    outward_flip = global_flip[labels]
    out = relative_idx.copy()
    out[outward_flip] = out[outward_flip][:, [0, 2, 1]]
    welded = welding_groups(positions, weld_tol)
    normals = smooth_normals_welded(out, positions, old_normals, welded, old_normals)
    return out, normals, welded, {
        "components": int(ncomp),
        "oriented_triangles_relative": int(flip.sum()),
        "components_sign_adjusted": int(global_flip.sum()),
        "closed_components_oriented_by_volume": int(np.sum(strong_volume)),
        "open_components_oriented_by_source_normals": int(np.sum(fallback_mask)),
        "ambiguous_components": int(np.sum(ambiguous)),
        "parallel_constraints_dropped": int(parallel_dropped),
        "constraint_conflicts_before_polish": conflicts,
    }


def split_crease_normals(idx, positions, colors_raw, crease_angle):
    """Official-style crease-aware smooth normals: split vertices along sharp or
    non-manifold junctions so normals never average across separate surface sheets."""
    F = len(idx)
    p = positions.astype(np.float64)
    fn = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    unit = fn / np.maximum(area[:, None], 1e-30)
    u = idx.reshape(-1).astype(np.uint64)
    v = idx[:, [1, 2, 0]].reshape(-1).astype(np.uint64)
    faces = np.repeat(np.arange(F), 3)
    keys = (np.minimum(u, v) << np.uint64(32)) | np.maximum(u, v)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    count_sorted = counts[inverse[order]]
    selected = order[count_sorted == 2]
    if len(selected) % 2:
        raise RuntimeError("Shared-edge pairing failed during crease normal split")
    fa, fb = faces[selected[0::2]], faces[selected[1::2]]
    dots = np.einsum("ij,ij->i", unit[fa], unit[fb])
    keep = dots >= math.cos(math.radians(crease_angle))
    sa, sb = fa[keep], fb[keep]
    graph = csr_matrix(
        (np.ones(len(sa) * 2, dtype=np.uint8), (np.r_[sa, sb], np.r_[sb, sa])), shape=(F, F)
    )
    ngroups, group = connected_components(graph, directed=False)
    corners = idx.reshape(-1)
    corner_group = np.repeat(group, 3).astype(np.uint64)
    key = corners.astype(np.uint64) * np.uint64(ngroups) + corner_group
    _, first, inverse_new = np.unique(key, return_index=True, return_inverse=True)
    remap = corners[first]
    new_idx = inverse_new.reshape(-1, 3).astype(np.int64)
    acc = np.zeros((len(first), 3), dtype=np.float64)
    for k in range(3):
        np.add.at(acc, new_idx[:, k], fn)
    lens = np.linalg.norm(acc, axis=1)
    new_normals = np.zeros_like(acc)
    good = lens > 1e-20
    new_normals[good] = acc[good] / lens[good, None]
    if not np.all(good):
        # Fall back to the geometric normal of one adjacent triangle per split vertex.
        flat_vertices = new_idx.reshape(-1)
        flat_faces = np.repeat(np.arange(F), 3)
        order_v = np.argsort(flat_vertices, kind="stable")
        vsorted = flat_vertices[order_v]
        starts = np.r_[0, np.flatnonzero(vsorted[1:] != vsorted[:-1]) + 1]
        first_face = flat_faces[order_v[starts]]
        still = ~good
        new_normals[still] = unit[first_face[still]]
    if not np.isfinite(new_normals).all():
        raise RuntimeError("Crease-split normal computation produced non-finite normals")
    stats = {
        "crease_angle": float(crease_angle),
        "smoothing_groups": int(ngroups),
        "vertices_after_normal_split": int(len(first)),
    }
    return positions[remap], new_normals.astype(np.float32), colors_raw[remap], new_idx, stats


def polish_faces(idx, positions, normals, welded, fallback_normals, max_iterations):
    """Optional heuristic: turn faces whose geometric normal opposes the smooth field.
    Returns new idx/normals and explicit before/after diagnostics. No in-place mutation."""
    def opposing_count(cur_idx, cur_normals):
        p0 = positions[cur_idx[:, 0]].astype(np.float64)
        p1 = positions[cur_idx[:, 1]].astype(np.float64)
        p2 = positions[cur_idx[:, 2]].astype(np.float64)
        cross = np.cross(p1 - p0, p2 - p0)
        vn = (cur_normals[cur_idx[:, 0]] + cur_normals[cur_idx[:, 1]] + cur_normals[cur_idx[:, 2]]).astype(np.float64)
        return np.einsum("ij,ij->i", cross, vn) < 0

    if max_iterations <= 0:
        return idx, normals, {
            "polish_iterations": 0,
            "faces_polished": 0,
            "polish_converged": bool(not np.any(opposing_count(idx, normals))),
            "faces_opposing_smooth_normals": int(np.sum(opposing_count(idx, normals))),
        }
    idx = idx.copy()
    total_flips = 0
    converged = False
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        bad = opposing_count(idx, normals)
        count = int(np.sum(bad))
        if count == 0:
            converged = True
            break
        idx[bad] = idx[bad][:, [0, 2, 1]]
        total_flips += count
        normals = smooth_normals_welded(idx, positions, fallback_normals, welded, fallback_normals)
    remaining = int(np.sum(opposing_count(idx, normals)))
    if remaining == 0:
        converged = True
    return idx, normals, {
        "polish_iterations": iterations,
        "faces_polished": total_flips,
        "polish_converged": bool(converged),
        "faces_opposing_smooth_normals": remaining,
    }


def _geometry_first_mask(idx, positions):
    """First-occurrence mask for triangles with identical vertex positions.

    Vertex indices are ignored so this also catches coincident triangles at duplicate
    vertex records. Removal is opt-in because some meshes intentionally overlap parts.
    """
    p = np.ascontiguousarray(positions, dtype=np.float32)
    if not len(p):
        return np.ones(len(idx), dtype=bool), 0
    rows = p.view(np.dtype((np.void, p.dtype.itemsize * 3))).ravel()
    _, pos_id = np.unique(rows, return_inverse=True)
    geom_idx = pos_id[idx]
    sorted_geom = np.sort(geom_idx, axis=1)
    _, first, counts = np.unique(sorted_geom, axis=0, return_index=True, return_counts=True)
    mask = np.zeros(len(idx), dtype=bool)
    mask[first] = True
    return mask, int(np.sum(counts - 1))


def clean(doc, binary, repair_orientation=True, polish_iterations=0, remove_geometric_duplicates=False, weld_tolerance=1e-5, crease_angle=30.0, consistency_threshold=0.002, fill_holes=True, max_hole_edges=128, max_hole_diagonal=0.05,
          bridge_cracks=True, bridge_max_edges=16, bridge_max_diagonal=0.012, bridge_radius=0.0030, bridge_depth=0.0025, bridge_normal_dot=0.3, bridge_passes=2):
    if not (0.0 < crease_angle <= 180.0):
        raise ValueError("crease_angle must be in (0, 180]")
    if consistency_threshold < 0.0:
        raise ValueError("consistency_threshold must be non-negative")
    if int(max_hole_edges) < 3:
        raise ValueError("max_hole_edges must be at least 3")
    if not (0.0 < max_hole_diagonal <= 1.0):
        raise ValueError("max_hole_diagonal must be in (0, 1]")
    if int(bridge_max_edges) < 1:
        raise ValueError("bridge_max_edges must be at least 1")
    if not (0.0 < bridge_max_diagonal <= 1.0):
        raise ValueError("bridge_max_diagonal must be in (0, 1]")
    if not (0.0 < bridge_radius <= 1.0):
        raise ValueError("bridge_radius must be in (0, 1]")
    if not (0.0 < bridge_depth <= 1.0):
        raise ValueError("bridge_depth must be in (0, 1]")
    if not (-1.0 <= bridge_normal_dot <= 1.0):
        raise ValueError("bridge_normal_dot must be in [-1, 1]")
    if int(bridge_passes) < 1:
        raise ValueError("bridge_passes must be at least 1")
    prim = validate_document(doc, binary)
    attrs = prim["attributes"]
    positions_raw, pos_acc = _checked_accessor(doc, binary, attrs["POSITION"])
    normals_raw, norm_acc = _checked_accessor(doc, binary, attrs["NORMAL"])
    colors_raw, color_acc = _checked_accessor(doc, binary, attrs["COLOR_0"])
    if pos_acc["type"] != "VEC3" or norm_acc["type"] != "VEC3" or color_acc["type"] not in ("VEC3", "VEC4"):
        raise GlbError("POSITION/NORMAL must be VEC3 and COLOR_0 must be VEC3 or VEC4")
    if pos_acc["componentType"] != 5126 or norm_acc["componentType"] != 5126:
        raise GlbError("POSITION and NORMAL must use float32 components")
    if color_acc["componentType"] == 5126 and not np.isfinite(colors_raw).all():
        raise GlbError("COLOR_0 contains non-finite values")
    if color_acc["componentType"] != 5126:
        _normalized_colors(colors_raw, color_acc)  # validates integer bounds
    if positions_raw.shape[0] != normals_raw.shape[0] or positions_raw.shape[0] != colors_raw.shape[0]:
        raise GlbError("Position, normal and color accessor counts must match")
    input_vertices = positions_raw.shape[0]
    if not np.isfinite(positions_raw).all():
        raise GlbError("POSITION contains non-finite values")
    if not np.isfinite(normals_raw).all():
        raise GlbError("NORMAL contains non-finite values")
    positions = positions_raw.astype(np.float32)
    normals = normals_raw.astype(np.float32)
    idx_raw, idx_acc = _checked_accessor(doc, binary, prim["indices"])
    if idx_acc["type"] != "SCALAR" or idx_acc["componentType"] not in UNSIGNED:
        raise GlbError("Indices must be an unsigned integer SCALAR accessor")
    if idx_raw.size % 3 != 0:
        raise GlbError("Index count is not divisible by 3")
    if idx_raw.size == 0:
        raise GlbError("Mesh has no triangles")
    idx = idx_raw.astype(np.int64).reshape(-1, 3)
    if idx.min() < 0 or idx.max() >= input_vertices:
        raise GlbError("Mesh index is outside POSITION bounds")
    # raw colors kept in original compact encoding; conversion only for validation above
    colors = colors_raw.copy()
    original_faces = len(idx)
    if WRITER_ID in doc.get("asset", {}).get("generator", ""):
        nlen = np.linalg.norm(normals, axis=1)
        if np.isfinite(normals).all() and np.all(np.abs(nlen - 1.0) <= 1e-4):
            final_conflicts = count_conflicts(idx)
            stats = {
                "already_cleaned": True,
                "input_faces": int(original_faces),
                "input_vertices": int(input_vertices),
                "output_faces": int(original_faces),
                "output_vertices": int(input_vertices),
                "oriented_triangles_relative": 0,
                "components_sign_adjusted": 0,
                "faces_polished": 0,
                "final_conflicts": final_conflicts,
                "remaining_edge_conflicts": final_conflicts["shared_edge_conflicts"],
                "normal_min_length": float(nlen.min()) if len(nlen) else 0.0,
                "normal_max_length": float(nlen.max()) if len(nlen) else 0.0,
            }
            return positions, normals, colors, idx.astype(np.uint32 if len(positions) > 65535 else np.uint16), stats, color_acc

    # Scale-aware degeneracy test in float64
    p64 = positions.astype(np.float64)
    tri_p = p64[idx]
    area_cross = np.cross(tri_p[:, 1] - tri_p[:, 0], tri_p[:, 2] - tri_p[:, 0])
    area2 = np.linalg.norm(area_cross, axis=1)
    extent = p64.max(0) - p64.min(0)
    scale = float(np.linalg.norm(extent))
    area_tol = max(scale * scale * 1e-12, 1e-30)
    degenerate = (idx[:, 0] == idx[:, 1]) | (idx[:, 1] == idx[:, 2]) | (idx[:, 0] == idx[:, 2])
    degenerate |= (~np.isfinite(area2)) | (area2 <= area_tol)
    keep = ~degenerate

    # Exact duplicate faces by original vertex indices; geometric duplicates are
    # detected independently by position and removed only with the explicit flag.
    sorted_idx = np.sort(idx, axis=1)
    _, first_dup = np.unique(sorted_idx, axis=0, return_index=True)
    dup_mask = np.zeros(len(idx), dtype=bool)
    dup_mask[first_dup] = True
    index_duplicates = ~dup_mask
    base_keep = (~degenerate) & dup_mask
    geometric_removed = 0
    if remove_geometric_duplicates:
        geom_keep, total_geom_duplicates = _geometry_first_mask(idx, positions)
        geometric_removed = int(np.sum(base_keep & ~geom_keep))
        keep = base_keep & geom_keep
    else:
        keep = base_keep
    if not np.any(keep):
        raise GlbError("All triangles are degenerate or duplicate; no mesh remains")
    geom_duplicate_count = geometric_removed
    idx = idx[keep]
    input_kept_faces = len(idx)

    used, remap = np.unique(idx.reshape(-1), return_inverse=True)
    idx = remap.reshape(-1, 3).astype(np.int64)
    positions = positions[used]
    normals = normals[used]
    colors = colors[used]
    stats = {
        "input_faces": int(original_faces),
        "input_vertices": int(input_vertices),
        "degenerate_faces_removed": int(np.sum(degenerate)),
        "index_duplicate_faces_removed": int(np.sum(index_duplicates & ~degenerate)),
        "geometric_duplicate_faces_removed": int(geom_duplicate_count),
        "unused_vertices_removed": int(input_vertices - len(used)),
    }

    if fill_holes:
        from hole_fill import fill_small_holes
        positions, idx, colors, normals, fill_stats = fill_small_holes(
            positions, idx, colors, color_acc, normals=normals,
            max_edges=max_hole_edges, max_diag_fraction=max_hole_diagonal,
        )
        stats["hole_fill"] = fill_stats
    if len(idx) == 0:
        raise GlbError("No triangles remain after cleanup")
    input_kept_faces = len(idx)
    initial_conflicts = count_conflicts(idx)
    stats.update({
        "output_faces": int(len(idx)),
        "output_vertices": int(len(positions)),
        "initial_conflicts": initial_conflicts,
    })
    conflict_ratio = initial_conflicts["shared_edge_conflicts"] / max(initial_conflicts["shared_edge_pairs"], 1)
    already_consistent = bool(repair_orientation and conflict_ratio <= consistency_threshold)
    stats["conflict_ratio_before"] = float(conflict_ratio)
    stats["winding_repaired"] = bool(repair_orientation and not already_consistent)
    if repair_orientation:
        idx, normals, welded, rep_stats = repair_winding(
            idx, positions, normals, weld_tolerance, enforce_relative=not already_consistent
        )
        stats.update(rep_stats)
        if already_consistent:
            stats["preserved_already_consistent_relative_winding"] = True
        stats["conflicts_before_polish"] = count_conflicts(idx)
        idx, normals, pol_stats = polish_faces(idx, positions, normals, welded, normals, polish_iterations)
        stats.update(pol_stats)
    else:
        normals = normals.copy()
    if bridge_cracks and repair_orientation:
        from crack_bridge import bridge_small_cracks
        before_faces = len(idx)
        idx, bridge_stats = bridge_small_cracks(
            positions, normals, idx,
            max_component_edges=bridge_max_edges,
            max_component_diag_fraction=bridge_max_diagonal,
            radius_fraction=bridge_radius,
            depth_fraction=bridge_depth,
            normal_dot=bridge_normal_dot,
            passes=bridge_passes,
        )
        bridge_stats["faces_before"] = int(before_faces)
        bridge_stats["faces_added"] = int(len(idx) - before_faces)
        stats["crack_bridge"] = bridge_stats
        input_kept_faces = len(idx)
    # Measure final winding conflicts before normal-group vertex splitting; splitting
    # changes vertex indices but never geometric face orientation.
    stats["final_conflicts"] = count_conflicts(idx)
    stats["remaining_edge_conflicts"] = stats["final_conflicts"]["shared_edge_conflicts"]
    if repair_orientation and crease_angle < 180.0:
        positions, normals, colors, idx, split_stats = split_crease_normals(idx, positions, colors, crease_angle)
        stats.update(split_stats)
        stats["output_vertices"] = int(len(positions))
    else:
        stats["crease_angle"] = float(crease_angle)
        stats["smoothing_groups"] = 1
    # Final independent validation/diagnostics
    if len(idx) != input_kept_faces:
        raise RuntimeError("Internal error: triangle count changed unexpectedly")
    if len(positions) != len(normals) or len(positions) != len(colors):
        raise RuntimeError("Internal error: attribute counts differ")
    norm_len = np.linalg.norm(normals, axis=1)
    if not np.isfinite(normals).all() or np.any(np.abs(norm_len - 1.0) > 1e-4):
        raise RuntimeError("Normal validation failed")
    stats["normal_min_length"] = float(norm_len.min()) if len(norm_len) else 0.0
    stats["normal_max_length"] = float(norm_len.max()) if len(norm_len) else 0.0
    stats["output_faces"] = int(len(idx))
    stats["output_vertices"] = int(len(positions))
    return positions, normals, colors, idx.astype(np.uint32 if len(positions) > 65535 else np.uint16), stats, color_acc


def write_glb(path: Path, source_doc, positions, normals, colors_raw, color_acc, idx, mark_generator=True):
    doc = copy.deepcopy(source_doc)
    prim = doc["meshes"][0]["primitives"][0]
    chunks = []

    def add(raw_bytes, count, type_, component, target=None, normalized=False, minmax=False, arr_for_minmax=None):
        raw = bytes(raw_bytes)
        pad = (-len(raw)) % 4
        views = doc["bufferViews"]
        views.append({"buffer": 0, "byteOffset": sum(len(c) for c in chunks), "byteLength": len(raw)})
        if target:
            views[-1]["target"] = target
        accs = doc["accessors"]
        acc = {"bufferView": len(views) - 1, "componentType": component, "count": int(count), "type": type_}
        if normalized:
            acc["normalized"] = True
        if minmax:
            if arr_for_minmax is None:
                raise ValueError("minmax requires array")
            acc["min"] = np.asarray(arr_for_minmax).min(axis=0).tolist()
            acc["max"] = np.asarray(arr_for_minmax).max(axis=0).tolist()
        accs.append(acc)
        chunks.append(raw + b"\0" * pad)
        return len(accs) - 1

    doc["bufferViews"] = []
    doc["accessors"] = []
    # Color encoding is preserved exactly (component type, normalized flag, VEC3/VEC4).
    color_ct = color_acc["componentType"]
    color_type = color_acc["type"]
    color_norm = bool(color_acc.get("normalized", False))
    color_dtype = np.dtype(DTYPES[color_ct])
    color_raw_out = np.ascontiguousarray(colors_raw.astype(color_dtype, copy=False))
    pos_id = add(positions.astype(np.float32).tobytes(), len(positions), "VEC3", 5126, 34962, arr_for_minmax=positions.astype(np.float32), minmax=True)
    norm_id = add(normals.astype(np.float32).tobytes(), len(normals), "VEC3", 5126, 34962)
    color_id = add(color_raw_out.tobytes(), len(color_raw_out), color_type, color_ct, 34962, normalized=color_norm)
    if len(positions) <= 65535:
        ind_arr = idx.astype(np.uint16)
        ind_ct = 5123
    else:
        ind_arr = idx.astype(np.uint32)
        ind_ct = 5125
    idx_id = add(ind_arr.reshape(-1).tobytes(), ind_arr.size, "SCALAR", ind_ct, 34963)
    prim["attributes"] = {"POSITION": pos_id, "NORMAL": norm_id, "COLOR_0": color_id}
    prim["indices"] = idx_id
    prim["mode"] = 4
    doc["buffers"] = [{"byteLength": 0}]
    binary = b"".join(chunks)
    doc["buffers"][0]["byteLength"] = len(binary)
    gen = doc.get("asset", {}).get("generator", "")
    if mark_generator and WRITER_ID not in gen:
        doc.setdefault("asset", {})["generator"] = f"{gen}; {WRITER_ID}" if gen else WRITER_ID
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    binary += b"\0" * ((-len(binary)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    with path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(binary), 0x004E4942))
        f.write(binary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--no-reorient", action="store_true", help="Only validate/compact; keep winding and source normals")
    ap.add_argument("--polish", type=int, default=0, metavar="N", help="Experimental: up to N normal-guided face flips (default 0)")
    ap.add_argument("--remove-geometric-duplicates", action="store_true", help="Also remove coincident triangles with different vertex indices")
    ap.add_argument("--weld-tolerance", type=float, default=1e-5, help="Position weld tolerance as fraction of largest bounding-box side (default 1e-5, matching ComfyUI)")
    ap.add_argument("--crease-angle", type=float, default=30.0, help="Hard-crease / non-manifold split angle in degrees (0,180]; 180 disables (default 30)")
    ap.add_argument("--consistency-threshold", type=float, default=0.002, help="Preserve input winding when fewer than this fraction of shared-edge pairs conflict (default 0.002)")
    ap.add_argument("--no-hole-fill", action="store_true", help="Skip filling small closed boundary loops")
    ap.add_argument("--max-hole-edges", type=int, default=128, help="Fill closed boundary loops with at most this many edges (default 128)")
    ap.add_argument("--max-hole-diagonal", type=float, default=0.05, help="Fill only loops whose bounding-box diagonal is at most this fraction of the model diagonal (default 0.05)")
    ap.add_argument("--no-crack-bridge", action="store_true", help="Skip bridging small open/branched boundary cracks after winding repair")
    ap.add_argument("--bridge-max-edges", type=int, default=16, help="Bridge only non-simple boundary components with at most this many edges (default 16)")
    ap.add_argument("--bridge-max-diagonal", type=float, default=0.012, help="Bridge components whose bounding-box diagonal is at most this fraction of the model diagonal (default 0.012)")
    ap.add_argument("--bridge-radius", type=float, default=0.0030, help="Max bridge span across a crack, as a fraction of the model diagonal (default 0.0030)")
    ap.add_argument("--bridge-depth", type=float, default=0.0025, help="Max tangential-plane depth difference for a bridge partner, as a fraction of the model diagonal (default 0.0025)")
    ap.add_argument("--bridge-normal-dot", type=float, default=0.3, help="Minimum smooth-normal alignment between an edge and its bridge partner (default 0.3)")
    ap.add_argument("--bridge-passes", type=int, default=2, help="Number of bridge passes (default 2)")
    args = ap.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise SystemExit("Choose a different output path; input is never overwritten")
    if args.polish < 0:
        raise SystemExit("--polish must be non-negative")
    if args.weld_tolerance <= 0:
        raise SystemExit("--weld-tolerance must be positive")
    if not 0.0 < args.crease_angle <= 180.0:
        raise SystemExit("--crease-angle must be in (0, 180]")
    if args.consistency_threshold < 0:
        raise SystemExit("--consistency-threshold must be non-negative")
    if args.max_hole_edges < 3:
        raise SystemExit("--max-hole-edges must be at least 3")
    if not 0.0 < args.max_hole_diagonal <= 1.0:
        raise SystemExit("--max-hole-diagonal must be in (0, 1]")
    if args.bridge_max_edges < 1:
        raise SystemExit("--bridge-max-edges must be at least 1")
    if not 0.0 < args.bridge_max_diagonal <= 1.0:
        raise SystemExit("--bridge-max-diagonal must be in (0, 1]")
    if not 0.0 < args.bridge_radius <= 1.0:
        raise SystemExit("--bridge-radius must be in (0, 1]")
    if not 0.0 < args.bridge_depth <= 1.0:
        raise SystemExit("--bridge-depth must be in (0, 1]")
    if not -1.0 <= args.bridge_normal_dot <= 1.0:
        raise SystemExit("--bridge-normal-dot must be in [-1, 1]")
    if args.bridge_passes < 1:
        raise SystemExit("--bridge-passes must be at least 1")
    doc, binary = read_glb(args.input)
    positions, normals, colors, idx, stats, color_acc = clean(
        doc, binary, not args.no_reorient, args.polish, args.remove_geometric_duplicates,
        args.weld_tolerance, args.crease_angle, args.consistency_threshold,
        not args.no_hole_fill, args.max_hole_edges, args.max_hole_diagonal,
        not args.no_crack_bridge, args.bridge_max_edges, args.bridge_max_diagonal,
        args.bridge_radius, args.bridge_depth, args.bridge_normal_dot, args.bridge_passes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_glb(args.output, doc, positions, normals, colors, color_acc, idx)
    print(json.dumps({"output": str(args.output.resolve()), **stats}, indent=2))


if __name__ == "__main__":
    main()
