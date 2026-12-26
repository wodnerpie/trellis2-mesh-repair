"""Regression tests for the native trellis_clean executable.

The geometry fixtures and expectations mirror the Python reference suite.
Run:  python tests/test_native.py --exe bin/gcc/trellis_clean.exe
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import clean_glb as c  # noqa: E402
from test_clean_glb import (  # noqa: E402
    PLANE_POS, PLANE_N, PLANE_CCW, CUBE_POS, CUBE_FACES, face_normal, write_mesh,
)

EXE = os.environ.get("NATIVE_EXE", str(ROOT / "bin" / "msvc" / "trellis_clean.exe"))


def patch_glb_json(path, fn):
    raw = path.read_bytes()
    magic, ver, total = struct.unpack_from("<4sII", raw, 0)
    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    doc = json.loads(raw[20:20 + jlen].decode("utf-8").rstrip("\x00 "))
    fn(doc)
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    rest = raw[20 + jlen:]
    out = bytearray()
    out += b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js) + len(rest))
    out += struct.pack("<I4s", len(js), b"JSON") + js + rest
    path.write_bytes(bytes(out))


def run_native(inp, outp, *args, stats_out=None):
    inp = Path(inp)
    outp = Path(outp)
    if stats_out is None:
        stats_out = outp.with_suffix(".stats.json")
    cmd = [EXE, str(inp), str(outp), *map(str, args), "--quiet", "--stats", str(stats_out)]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    stats = None
    if cp.returncode == 0 and Path(stats_out).exists():
        stats = json.loads(Path(stats_out).read_text(encoding="utf-8"))
    return cp, stats


def read_out(path):
    doc, binary = c.read_glb(Path(path))
    prim = c.validate_document(doc, binary)
    attrs = prim["attributes"]
    pos, _ = c._checked_accessor(doc, binary, attrs["POSITION"])
    nor, _ = c._checked_accessor(doc, binary, attrs["NORMAL"])
    col, cacc = c._checked_accessor(doc, binary, attrs["COLOR_0"])
    idx, iacc = c._checked_accessor(doc, binary, prim["indices"])
    return doc, binary, pos, nor, col, cacc, idx.reshape(-1, 3).astype(np.int64), iacc


class NativeCleanTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def clean_v4(self, inp, *args, tag="out"):
        out = self.dir / f"{tag}.glb"
        cp, st = run_native(inp, out, "--profile", "v4", "--fast", "1", *args)
        self.assertEqual(cp.returncode, 0, msg=cp.stderr)
        return out, st

    def clean_enh(self, inp, *args, tag="out"):
        out = self.dir / f"{tag}.glb"
        cp, st = run_native(inp, out, "--profile", "enhanced", "--fast", "1", *args)
        self.assertEqual(cp.returncode, 0, msg=cp.stderr)
        return out, st

    @staticmethod
    def welded_topology(pos, idx):
        """Per-position edge-connected face-fan counts and non-manifold edge count."""
        from collections import defaultdict
        keys = [p.tobytes() for p in pos]
        uniq = {}
        for k in keys:
            uniq.setdefault(k, len(uniq))
        g = [uniq[k] for k in keys]
        nf = len(idx)
        parent = list(range(nf))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        edge_faces = defaultdict(list)
        inc = defaultdict(set)
        for fi, f in enumerate(idx):
            for v in f:
                inc[g[int(v)]].add(fi)
            for k in range(3):
                a, b = g[int(f[k])], g[int(f[(k + 1) % 3])]
                edge_faces[(min(a, b), max(a, b))].append(fi)
        for fl in edge_faces.values():
            r0 = find(fl[0])
            for fj in fl[1:]:
                rj = find(fj)
                if rj != r0:
                    parent[rj] = r0
        fans = {gv: len({find(fi) for fi in fs}) for gv, fs in inc.items()}
        nm_edges = sum(1 for fl in edge_faces.values() if len(fl) > 2)
        return fans, nm_edges

    def assert_no_vertex_link_regressions(self, inp_pos, inp_idx, out_pos, out_idx):
        in_fans, in_nm = self.welded_topology(inp_pos, inp_idx)
        out_fans, out_nm = self.welded_topology(out_pos, out_idx)
        in_keys = [p.tobytes() for p in inp_pos]
        out_keys = [p.tobytes() for p in out_pos]
        in_uniq = {}
        for k in in_keys:
            in_uniq.setdefault(k, len(in_uniq))
        out_uniq = {}
        for k in out_keys:
            out_uniq.setdefault(k, len(out_uniq))
        for k, gi in in_uniq.items():
            go = out_uniq.get(k)
            self.assertIsNotNone(go, msg="existing vertex position disappeared")
            self.assertLessEqual(out_fans.get(go, 0), in_fans.get(gi, 0), msg="existing vertex gained disconnected face fans")
        for k, go in out_uniq.items():
            if k not in in_uniq:
                self.assertEqual(out_fans.get(go, 0), 1, msg="new vertex has a disconnected/non-manifold fan")
        self.assertLessEqual(out_nm, in_nm)

    def test_plane_clean_no_flips(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge", "--no-reorient")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        self.assertEqual(st["winding"]["oriented_triangles_relative"], 0)
        self.assertEqual(st["winding"]["components_sign_adjusted"], 0)
        self.assertEqual(st["final_conflicts"]["shared_edge_conflicts"], 0)
        self.assertEqual(idx.tolist(), PLANE_CCW.astype(np.int64).tolist())
        self.assertTrue(np.allclose(nor[:, 2], 1.0))

    def test_plane_reversed_triangle_repaired(self):
        rev = PLANE_CCW.copy()
        rev[1] = rev[1][[0, 2, 1]]
        p = write_mesh(self.dir / "rev.glb", PLANE_POS, rev, PLANE_N)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        self.assertEqual(st["final_conflicts"]["shared_edge_conflicts"], 0)
        self.assertGreater(st["winding"]["oriented_triangles_relative"], 0)
        for f in idx:
            self.assertGreater(face_normal(pos, f)[2], 0)

    def test_closed_cube_outward(self):
        p = write_mesh(self.dir / "cube.glb", CUBE_POS, CUBE_FACES)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        self.assertEqual(st["winding"]["closed_components_oriented_by_volume"], 1)
        self.assertEqual(st["final_conflicts"]["shared_edge_conflicts"], 0)
        center = pos.mean(0)
        for f in idx:
            n = face_normal(pos, f)
            self.assertGreater(np.dot(n, pos[f].mean(0) - center), 0)
        self.assertTrue(np.allclose(np.linalg.norm(nor, axis=1), 1))
        self.assertEqual(len(pos), 24)  # six hard faces split at the 30 degree threshold

    def test_cube_idempotent(self):
        p = write_mesh(self.dir / "cube.glb", CUBE_POS, CUBE_FACES)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge", tag="once")
        out2, st2 = self.clean_v4(out, "--no-hole-fill", "--no-crack-bridge", tag="twice")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        _, _, pos2, nor2, col2, _, idx2, _ = read_out(out2)
        self.assertTrue(np.array_equal(pos, pos2))
        self.assertTrue(np.allclose(nor, nor2, atol=1e-6))
        self.assertTrue(np.array_equal(idx, idx2))
        self.assertEqual(st2["winding"]["oriented_triangles_relative"], 0)
        self.assertEqual(st2["final_conflicts"]["shared_edge_conflicts"], 0)

    def test_crease_180_keeps_single_vertex_group(self):
        p = write_mesh(self.dir / "cube.glb", CUBE_POS, CUBE_FACES)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge", "--crease-angle", "180")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        self.assertEqual(len(pos), 8)
        self.assertEqual(st["smoothing_groups"], 1)
        self.assertTrue(np.allclose(np.linalg.norm(nor, axis=1), 1))

    def test_inverted_cube_flipped_outward(self):
        inward = CUBE_FACES[:, ::-1].copy()
        p = write_mesh(self.dir / "cube_in.glb", CUBE_POS, inward)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        center = pos.mean(0)
        for f in idx:
            self.assertGreater(np.dot(face_normal(pos, f), pos[f].mean(0) - center), 0)
        self.assertEqual(st["winding"]["closed_components_oriented_by_volume"], 1)

    def test_empty_mesh_rejected(self):
        p = write_mesh(self.dir / "empty.glb", PLANE_POS, np.zeros((0, 3), np.uint32), PLANE_N)
        cp, _ = run_native(p, self.dir / "o.glb", "--profile", "v4")
        self.assertNotEqual(cp.returncode, 0)

    def test_all_degenerate_rejected(self):
        p = write_mesh(self.dir / "deg.glb", PLANE_POS, np.array([[0, 0, 1]], np.uint32), PLANE_N)
        cp, _ = run_native(p, self.dir / "o.glb", "--profile", "v4")
        self.assertNotEqual(cp.returncode, 0)

    def test_truncated_glb_rejected(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        bad = self.dir / "bad.glb"
        bad.write_bytes(p.read_bytes()[:-2])
        cp, _ = run_native(bad, self.dir / "o.glb", "--profile", "v4")
        self.assertNotEqual(cp.returncode, 0)

    def test_unsupported_attribute_rejected(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)

        def add_attr(doc):
            doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = 0

        patch_glb_json(p, add_attr)
        cp, _ = run_native(p, self.dir / "o.glb", "--profile", "v4")
        self.assertNotEqual(cp.returncode, 0)

    def test_unsupported_texture_rejected(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        patch_glb_json(p, lambda doc: doc.__setitem__("images", [{"uri": "texture.png"}]))
        cp, _ = run_native(p, self.dir / "o.glb", "--profile", "v4")
        self.assertNotEqual(cp.returncode, 0)

    def test_nonfinite_position_rejected(self):
        pos = PLANE_POS.copy()
        pos[0, 0] = np.nan
        p = write_mesh(self.dir / "nan.glb", pos, PLANE_CCW, PLANE_N)
        cp, _ = run_native(p, self.dir / "o.glb", "--profile", "v4")
        self.assertNotEqual(cp.returncode, 0)

    def test_compact_colors_preserved(self):
        colors = np.array([[255, 0, 10], [200, 100, 50], [30, 60, 90], [1, 2, 3]], np.uint8)
        p = write_mesh(self.dir / "col.glb", PLANE_POS, PLANE_CCW, PLANE_N, colors, 5121, "VEC3", True)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge")
        doc, binary, pos, nor, col, cacc, idx, iacc = read_out(out)
        acc = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
        self.assertEqual(acc["componentType"], 5121)
        self.assertTrue(acc.get("normalized", False))
        raw = c.read_accessor(doc, binary, doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"])
        self.assertEqual(raw.dtype, np.uint8)
        self.assertTrue(np.array_equal(raw, colors))
        idx_acc = doc["accessors"][doc["meshes"][0]["primitives"][0]["indices"]]
        self.assertEqual(idx_acc["componentType"], 5123)

    def test_geometric_duplicate_removal(self):
        pos = np.vstack([PLANE_POS, PLANE_POS])
        idx = np.vstack([PLANE_CCW, PLANE_CCW + 4])
        normals = np.vstack([PLANE_N, PLANE_N])
        p = write_mesh(self.dir / "geomdup.glb", pos, idx, normals)
        out, st = self.clean_v4(p, "--remove-geometric-duplicates", "--no-hole-fill", "--no-crack-bridge")
        _, _, out_pos, nor, col, _, out_idx, _ = read_out(out)
        self.assertEqual(len(out_idx), 2)
        self.assertEqual(st["geometric_duplicate_faces_removed"], 2)

    def test_idempotent(self):
        rev = PLANE_CCW.copy()
        rev[1] = rev[1][[0, 2, 1]]
        p = write_mesh(self.dir / "rev.glb", PLANE_POS, rev, PLANE_N)
        out, st = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge", tag="once")
        out2, st2 = self.clean_v4(out, "--no-hole-fill", "--no-crack-bridge", tag="twice")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        _, _, pos2, nor2, col2, _, idx2, _ = read_out(out2)
        self.assertTrue(np.array_equal(idx, idx2))
        self.assertTrue(np.array_equal(pos, pos2))
        self.assertTrue(np.allclose(nor, nor2, atol=1e-6))
        self.assertEqual(st2["winding"]["oriented_triangles_relative"], 0)
        self.assertEqual(st2["winding"]["components_sign_adjusted"], 0)

    def test_hole_fill_closes_open_cube(self):
        faces = CUBE_FACES[:-2].copy()
        p = write_mesh(self.dir / "cube_open.glb", CUBE_POS, faces)
        out, st = self.clean_v4(p, "--max-hole-diagonal", "1.0", "--no-crack-bridge")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        hf = st["hole_fill"]
        self.assertEqual(hf["boundary_cycles_filled"], 1)
        self.assertEqual(hf["added_vertices"], 1)
        self.assertEqual(hf["added_faces"], 4)
        self.assertTrue(np.allclose(np.linalg.norm(nor, axis=1), 1))
        self.assertEqual(st["final_conflicts"]["shared_edge_conflicts"], 0)
        self.assertEqual(st["final_conflicts"]["boundary_edges"], 0)
        self.assertEqual(len(idx), 14)

    def test_hole_fill_keeps_nonmanifold_fan_faces(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], np.float32)
        faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], np.uint32)
        p = write_mesh(self.dir / "fan.glb", pos, faces)
        out, st = self.clean_v4(p, "--no-crack-bridge")
        _, _, out_pos, nor, col, _, idx, _ = read_out(out)
        self.assertEqual(st["hole_fill"]["added_faces"], 0)
        self.assertEqual(len(idx), 3)
        self.assertEqual(st["final_conflicts"]["nonmanifold_edges"], 1)

    def test_hole_fill_preserves_compact_colors(self):
        faces = CUBE_FACES[:-2].copy()
        colors = np.arange(8 * 4, dtype=np.uint8).reshape(8, 4) * 5
        p = write_mesh(self.dir / "cube_open_col.glb", CUBE_POS, faces, colors=colors,
                       color_component=5121, color_type="VEC4", normalized=True)
        out, st = self.clean_v4(p, "--max-hole-diagonal", "1.0", "--crease-angle", "180", "--no-crack-bridge")
        doc, binary, pos, nor, col, cacc, idx, iacc = read_out(out)
        self.assertEqual(col.dtype, np.uint8)
        self.assertEqual(col.shape, (9, 4))
        self.assertTrue(np.array_equal(col[:8], colors))
        expected = np.rint(colors[[0, 3, 4, 7]].astype(np.float64).mean(0)).astype(np.uint8)
        self.assertTrue(np.array_equal(col[8], expected))

    def test_hole_fill_thresholds_and_orientation(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        out, st = self.clean_v4(p, "--max-hole-diagonal", "1.0", "--no-crack-bridge", tag="o1")
        self.assertEqual(st["hole_fill"]["added_faces"], 0)
        self.assertEqual(st["hole_fill"]["outer_boundary_cycles_skipped"], 1)

        cube_n = (CUBE_POS - CUBE_POS.mean(0)).astype(np.float32)
        cube_n /= np.linalg.norm(cube_n, axis=1, keepdims=True)
        open_faces = CUBE_FACES[:-2].astype(np.int64)
        p = write_mesh(self.dir / "cube_open.glb", CUBE_POS, open_faces, cube_n)
        out3, st3 = self.clean_v4(p, "--max-hole-edges", "3", "--max-hole-diagonal", "1.0", "--no-crack-bridge", tag="e3")
        self.assertEqual(st3["hole_fill"]["added_faces"], 0)
        out4, st4 = self.clean_v4(p, "--max-hole-diagonal", "0.01", "--no-crack-bridge", tag="d001")
        self.assertEqual(st4["hole_fill"]["added_faces"], 0)
        out5, st5 = self.clean_v4(p, "--max-hole-diagonal", "1.0", "--crease-angle", "180", "--no-crack-bridge", tag="full")
        _, _, new_pos, new_nor, _, _, new_faces, _ = read_out(out5)
        hf = st5["hole_fill"]
        self.assertEqual(hf["boundary_cycles_filled"], 1)
        self.assertEqual(hf["added_vertices"], 1)
        self.assertEqual(hf["added_faces"], 4)
        self.assertEqual(len(new_pos), 9)
        self.assertTrue(np.allclose(np.linalg.norm(new_nor, axis=1), 1))
        center = CUBE_POS.mean(0)
        # All final faces (original + fan) must be outward after winding repair.
        for f in new_faces:
            self.assertGreater(np.dot(face_normal(new_pos, f), new_pos[f].mean(0) - center), 0)

    def test_hole_fill_preserves_existing_arrays(self):
        faces = CUBE_FACES[:-2].astype(np.int64)
        col = (np.arange(8 * 3, dtype=np.float32).reshape(8, 3) / 24.0)
        nor = np.tile([0.0, 0.0, 1.0], (8, 1)).astype(np.float32)
        p = write_mesh(self.dir / "cube_open_arr.glb", CUBE_POS, faces, nor, col)
        out, st = self.clean_v4(p, "--max-hole-diagonal", "1.0", "--crease-angle", "180",
                                "--no-reorient", "--no-crack-bridge")
        _, _, pos, onor, ocol, _, idx, _ = read_out(out)
        self.assertEqual(st["hole_fill"]["boundary_cycles_filled"], 1)
        self.assertEqual(len(pos), 9)
        self.assertTrue(np.array_equal(pos[:8], CUBE_POS))
        self.assertTrue(np.array_equal(ocol[:8], col))
        self.assertTrue(np.array_equal(onor[:8], nor))
        self.assertTrue(np.array_equal(idx[:len(faces)], faces))
        self.assertEqual(len(idx), len(faces) + 4)

    def test_hole_fill_skips_single_triangle_island(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        faces = np.array([[0, 1, 2]], np.uint32)
        p = write_mesh(self.dir / "tri.glb", pos, faces)
        out, st = self.clean_v4(p, "--max-hole-diagonal", "1.0", "--no-crack-bridge")
        self.assertEqual(st["hole_fill"]["boundary_cycles_simple"], 1)
        self.assertEqual(st["hole_fill"]["added_faces"], 0)
        self.assertEqual(st["hole_fill"]["outer_boundary_cycles_skipped"], 1)

    GRID_POS = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0],
                         [0, 2, 0], [1, 2, 0], [2, 2, 0]], np.float32)
    GRID_FACES = np.array([[1, 4, 5], [1, 5, 2], [3, 6, 7], [3, 7, 4]], np.uint32)
    GRID_NOR = np.tile([0.0, 0.0, 1.0], (9, 1)).astype(np.float32)

    @staticmethod
    def tri_pos_keys(pos, idx):
        rows = []
        for f in idx:
            rows.append(tuple(sorted(pos[v].tobytes() for v in f)))
        return rows

    def test_crack_bridge_closes_pinched_hole_chain(self):
        p = write_mesh(self.dir / "crack.glb", self.GRID_POS, self.GRID_FACES, self.GRID_NOR)
        args = ["--no-hole-fill", "--no-reorient", "--crease-angle", "180",
                "--bridge-max-edges", "16", "--bridge-max-diagonal", "1.0",
                "--bridge-radius", "0.5", "--bridge-depth", "0.3", "--bridge-normal-dot", "0.3", "--bridge-passes", "2"]
        out, st = self.clean_v4(p, *args, tag="b1")
        out2, st2 = self.clean_v4(p, *args, tag="b2")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        self.assertGreater(st["crack_bridge"]["added_faces"], 0)
        self.assertEqual(len(idx), len(self.GRID_FACES) + st["crack_bridge"]["added_faces"])
        # Preprocess drops the two unused grid vertices; all original triangles must survive as geometry.
        out_keys = self.tri_pos_keys(pos, idx)
        self.assertEqual(len(set(out_keys)), len(idx))  # no duplicate triangles across passes
        in_keys = self.tri_pos_keys(self.GRID_POS, self.GRID_FACES)
        for k in in_keys:
            self.assertIn(k, out_keys)
        used = np.unique(self.GRID_FACES)
        self.assertTrue(np.array_equal(np.sort(pos, axis=0), np.sort(self.GRID_POS[used], axis=0)))
        self.assertTrue(np.allclose(nor, np.tile([0.0, 0.0, 1.0], (len(pos), 1))))
        self.assertEqual(out.read_bytes(), out2.read_bytes())
        self.assertEqual(st["crack_bridge"]["added_faces"], st2["crack_bridge"]["added_faces"])

    def test_crack_bridge_respects_radius_depth_and_normals(self):
        p = write_mesh(self.dir / "crack.glb", self.GRID_POS, self.GRID_FACES, self.GRID_NOR)
        base = ["--no-hole-fill", "--no-reorient", "--crease-angle", "180", "--bridge-max-diagonal", "1.0"]
        out, st = self.clean_v4(p, *base, "--bridge-radius", "0.01", "--bridge-depth", "0.3", "--bridge-passes", "1", tag="small")
        self.assertEqual(st["crack_bridge"]["added_faces"], 0)
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        self.assertEqual(sorted(self.tri_pos_keys(pos, idx)), sorted(self.tri_pos_keys(self.GRID_POS, self.GRID_FACES)))

        flipped = self.GRID_NOR.copy()
        flipped[[3, 6, 7]] *= -1.0
        pf = write_mesh(self.dir / "crack_flip.glb", self.GRID_POS, self.GRID_FACES, flipped)
        out_f, st_f = self.clean_v4(pf, *base, "--bridge-radius", "0.5", "--bridge-depth", "0.3",
                                    "--bridge-normal-dot", "0.9", "--bridge-passes", "1", tag="flip")
        out_a, st_a = self.clean_v4(p, *base, "--bridge-radius", "0.5", "--bridge-depth", "0.3",
                                    "--bridge-normal-dot", "0.9", "--bridge-passes", "1", tag="aligned")
        self.assertLessEqual(st_f["crack_bridge"]["added_faces"], st_a["crack_bridge"]["added_faces"])

    def test_clean_bridges_cracks_and_can_be_disabled(self):
        p = write_mesh(self.dir / "crack.glb", self.GRID_POS, self.GRID_FACES)
        args = ["--no-hole-fill", "--crease-angle", "180", "--bridge-max-diagonal", "1.0",
                "--bridge-radius", "0.5", "--bridge-depth", "0.3", "--bridge-passes", "2"]
        out_on, st_on = self.clean_v4(p, *args, tag="on")
        self.assertGreater(st_on["crack_bridge"]["added_faces"], 0)
        self.assertEqual(st_on["output_faces"], len(self.GRID_FACES) + st_on["crack_bridge"]["added_faces"])
        out_off, st_off = self.clean_v4(p, "--no-hole-fill", "--no-crack-bridge", tag="off")
        self.assertEqual(st_off["crack_bridge"]["added_faces"], 0)
        self.assertEqual(st_off["output_faces"], len(self.GRID_FACES))
        for bad in (["--bridge-radius", "0.0"], ["--bridge-depth", "2.0"], ["--bridge-passes", "0"]):
            cp, _ = run_native(p, self.dir / "bad.glb", "--profile", "v4", *bad)
            self.assertNotEqual(cp.returncode, 0, msg=f"expected rejection for {bad}")

    def test_keep_original_normals_when_no_reorient(self):
        rev = PLANE_CCW.copy()
        rev[1] = rev[1][[0, 2, 1]]
        n = np.tile([0, 0, -1], (4, 1)).astype(np.float32)
        p = write_mesh(self.dir / "rev2.glb", PLANE_POS, rev, n)
        out, st = self.clean_v4(p, "--no-reorient", "--no-hole-fill", "--no-crack-bridge", "--crease-angle", "180")
        _, _, pos, nor, col, _, idx, _ = read_out(out)
        self.assertTrue(np.array_equal(nor, n))
        self.assertTrue(np.array_equal(idx, rev.astype(np.int64)))


    # ---- enhanced Stage-3 vertex-link / coordinated-patch regressions ----
    VL_BRIDGE_ARGS = ["--no-hole-fill", "--crease-angle", "180", "--bridge-max-edges", "16",
                      "--bridge-max-diagonal", "1.0", "--bridge-radius", "0.5", "--bridge-depth", "0.3",
                      "--bridge-normal-dot", "0.3", "--bridge-passes", "2"]

    @staticmethod
    def _vl_fixture_bystander():
        # Two-row open strip (non-simple boundary via a branch triangle at a far corner) with a
        # 2x2-grid bystander island below a middle bottom boundary edge. The nearest bystander
        # vertices are boundary vertices whose own boundary component is simple (patch-ineligible):
        # v4 single bridging attaches point-only to them (old audit: +2 manifold->non-manifold).
        P = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [3, 1, 0],
             [-1, 0.5, 0], [-1, 1.5, 0]]
        for y in (-0.55, -0.4, -0.25):
            for x in (1.2, 1.5, 1.8):
                P.append([x, y, 0])
        F = [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [0, 8, 9]]
        rows = [[10, 11, 12], [13, 14, 15], [16, 17, 18]]
        for r in range(2):
            for col in range(2):
                a, b = rows[r][col], rows[r][col + 1]
                d, e = rows[r + 1][col], rows[r + 1][col + 1]
                F.append([a, b, e]); F.append([a, e, d])
        P = np.array(P, dtype=np.float32)
        N = np.tile([0.0, 0.0, 1.0], (len(P), 1)).astype(np.float32)
        return P, np.array(F, dtype=np.uint32), N

    @staticmethod
    def _vl_fixture_two_strips():
        # Two facing open strips, each made non-simple by a branch triangle at a far corner.
        # The bottom middle edge of the upper strip has a point-only nearest partner vertex;
        # its edge-connected coordinated two-triangle patch (or a safe single bridge) must be
        # chosen without introducing any new disconnected fan or non-manifold vertex.
        def strip(y0, y1):
            P = [[x, y, 0.0] for y in (y0, y1) for x in range(4)]
            F = []
            for col in range(3):
                a, b, d, e = col, col + 1, 4 + col, 4 + col + 1
                F.extend([[a, b, e], [a, e, d]])
            n = len(P)
            P.extend([[-0.8, y0 - 0.2, 0.0], [-0.8, y0 + 0.2, 0.0]])
            F.append([4, n, n + 1])
            return P, F
        PA, FA = strip(0.0, 1.0)
        PB, FB = strip(-0.75, -0.25)
        off = len(PA)
        P = np.array(PA + PB, dtype=np.float32)
        F = np.array(FA + [[a + off, b + off, c + off] for a, b, c in FB], dtype=np.uint32)
        N = np.tile([0.0, 0.0, 1.0], (len(P), 1)).astype(np.float32)
        return P, F, N

    def test_enhanced_vertex_link_rejects_point_only_bridge(self):
        pos, faces, nor = self._vl_fixture_bystander()
        src = write_mesh(self.dir / "vl_bystander.glb", pos, faces, nor)
        out, st = self.clean_enh(src, *self.VL_BRIDGE_ARGS, tag="vl_bystander_out")
        _, _, opos, _, _, _, oidx, _ = read_out(out)
        agg = {k: sum(p.get(k, 0) for p in st["crack_bridge"]["passes"])
               for k in ("bridged_edges", "tent_faces", "vertex_link_rejected", "edge_patch_faces", "added_faces")}
        self.assertGreater(agg["vertex_link_rejected"], 0)
        self.assertEqual(agg["added_faces"], agg["bridged_edges"] + agg["tent_faces"] + 2 * agg["edge_patch_faces"])
        self.assert_no_vertex_link_regressions(pos, faces.astype(np.int64), opos, oidx)

    def test_enhanced_coordinated_edge_patch(self):
        pos, faces, nor = self._vl_fixture_two_strips()
        src = write_mesh(self.dir / "vl_strips.glb", pos, faces, nor)
        out, st = self.clean_enh(src, *self.VL_BRIDGE_ARGS, tag="vl_strips_out")
        _, _, opos, _, _, _, oidx, _ = read_out(out)
        agg = {k: sum(p.get(k, 0) for p in st["crack_bridge"]["passes"])
               for k in ("bridged_edges", "tent_faces", "vertex_link_rejected", "edge_patch_faces", "added_faces")}
        self.assertGreater(agg["edge_patch_faces"], 0)
        self.assertGreater(agg["vertex_link_rejected"], 0)
        self.assertEqual(agg["added_faces"], agg["bridged_edges"] + agg["tent_faces"] + 2 * agg["edge_patch_faces"])
        self.assertEqual(len(oidx), len(faces) + agg["added_faces"])
        self.assert_no_vertex_link_regressions(pos, faces.astype(np.int64), opos, oidx)
        out2, st2 = self.clean_enh(out, *self.VL_BRIDGE_ARGS, tag="vl_strips_p2")
        self.assertEqual(out.read_bytes(), out2.read_bytes())
        self.assertEqual(st2["crack_bridge"]["added_faces"], 0)

    def test_enhanced_normal_split_output_idempotent(self):
        # Cube edges split vertices at default crease angle (duplicate float32 positions in the
        # output); re-running the enhanced pipeline must make no additions and reproduce bytes.
        p = write_mesh(self.dir / "cube.glb", CUBE_POS, CUBE_FACES)
        args = ["--no-hole-fill", "--bridge-passes", "2"]
        out, st = self.clean_enh(p, *args, tag="cube_enh1")
        out2, st2 = self.clean_enh(out, *args, tag="cube_enh2")
        _, _, pos, _, _, _, idx, _ = read_out(out)
        self.assertEqual(out.read_bytes(), out2.read_bytes())
        self.assertEqual(st2["crack_bridge"]["added_faces"], 0)
        self.assertEqual(st2["hole_fill"]["added_faces"], 0)
        self.assertEqual(st2["stage3_safety"]["cycle_fill"]["added_faces"], 0)
        self.assert_no_vertex_link_regressions(pos, idx, pos, idx)

    # ---- same-rules convergence: split normals / unrelated duplicates / fresh defect ----
    @staticmethod
    def _split_geometry(pos, faces, normals=None, colors=None):
        """Give every triangle its own unwelded corner vertices (split-normal style input)."""
        pos = np.asarray(pos, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        k = len(faces)
        sp = pos[faces.reshape(-1)].copy()
        sf = np.arange(3 * k, dtype=np.uint32).reshape(-1, 3)
        if normals is None:
            sn = np.tile([0.0, 0.0, 1.0], (len(sp), 1)).astype(np.float32)
        else:
            sn = np.asarray(normals, dtype=np.float32)[faces.reshape(-1)].copy()
        if colors is None:
            sc = np.full((len(sp), 3), 0.5, dtype=np.float32)
        else:
            sc = np.asarray(colors, dtype=np.float32)[faces.reshape(-1)].copy()
        return sp, sf, sn, sc

    @staticmethod
    def _cube_mesh():
        sp, sf, sn, sc = NativeCleanTests._split_geometry(CUBE_POS, CUBE_FACES)
        # outward per-face normals for the cube
        nrm = np.cross(CUBE_POS[CUBE_FACES[:, 1]] - CUBE_POS[CUBE_FACES[:, 0]],
                       CUBE_POS[CUBE_FACES[:, 2]] - CUBE_POS[CUBE_FACES[:, 0]])
        center = CUBE_POS.mean(0)
        for i, f in enumerate(CUBE_FACES):
            if np.dot(nrm[i], CUBE_POS[f].mean(0) - center) < 0:
                nrm[i] = -nrm[i]
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
        sn = np.repeat(nrm.astype(np.float32), 3, axis=0)
        return sp, sf, sn, sc

    def test_enhanced_split_normal_input_still_repairs(self):
        # Every corner is duplicated at an identical float32 position (split-normal input).
        # Preprocess welds them; the genuinely repairable strip gap must still be repaired.
        pos, faces, nor = self._vl_fixture_two_strips()
        sp, sf, sn, sc = self._split_geometry(pos, faces, nor)
        src = write_mesh(self.dir / "vl_split.glb", sp, sf, sn, colors=sc)
        out, st = self.clean_enh(src, *self.VL_BRIDGE_ARGS, tag="vl_split_out")
        self.assertGreater(st["welded_vertices_merged"], 0)
        _, _, opos, _, _, _, oidx, _ = read_out(out)
        agg = {k: sum(p.get(k, 0) for p in st["crack_bridge"]["passes"])
               for k in ("bridged_edges", "tent_faces", "vertex_link_rejected", "edge_patch_faces", "added_faces")}
        self.assertGreater(agg["added_faces"], 0)
        self.assertGreater(agg["edge_patch_faces"], 0)
        self.assertEqual(agg["added_faces"], agg["bridged_edges"] + agg["tent_faces"] + 2 * agg["edge_patch_faces"])
        self.assert_no_vertex_link_regressions(pos, faces.astype(np.int64), opos, oidx)
        out2, st2 = self.clean_enh(out, *self.VL_BRIDGE_ARGS, tag="vl_split_out_p2")
        self.assertEqual(out.read_bytes(), out2.read_bytes())
        self.assertEqual(st2["crack_bridge"]["added_faces"], 0)

    def test_enhanced_unrelated_duplicates_still_repair(self):
        # Unrelated split-normal cube (36 vertices at 8 positions) far from the strip defect:
        # duplicate positions anywhere must not suppress valid repairs elsewhere.
        pos, faces, nor = self._vl_fixture_two_strips()
        cp, cf, cn, cc = self._cube_mesh()
        cp = cp + np.array([10.0, 0.0, 0.0], dtype=np.float32)
        off = len(pos)
        all_pos = np.concatenate([pos, cp], axis=0)
        all_faces = np.concatenate([faces, cf + off], axis=0).astype(np.uint32)
        all_nor = np.concatenate([nor, cn], axis=0).astype(np.float32)
        all_col = np.concatenate([np.full((len(pos), 3), 0.5, dtype=np.float32), cc], axis=0)
        src = write_mesh(self.dir / "vl_dup.glb", all_pos, all_faces, all_nor, colors=all_col)
        out, st = self.clean_enh(src, *self.VL_BRIDGE_ARGS, tag="vl_dup_out")
        self.assertGreater(st["welded_vertices_merged"], 0)
        _, _, opos, _, _, _, oidx, _ = read_out(out)
        agg = {k: sum(p.get(k, 0) for p in st["crack_bridge"]["passes"])
               for k in ("bridged_edges", "tent_faces", "vertex_link_rejected", "edge_patch_faces", "added_faces")}
        self.assertGreater(agg["added_faces"], 0)
        self.assertGreater(agg["edge_patch_faces"], 0)
        self.assert_no_vertex_link_regressions(all_pos, all_faces.astype(np.int64), opos, oidx)
        out2, st2 = self.clean_enh(out, *self.VL_BRIDGE_ARGS, tag="vl_dup_out_p2")
        self.assertEqual(out.read_bytes(), out2.read_bytes())
        self.assertEqual(st2["crack_bridge"]["added_faces"], 0)

    def test_enhanced_fresh_defect_after_cleanup(self):
        # Clean a mesh with an unrelated split-normal cube at default crease angle so the
        # normal-split output contains duplicate float32 positions; then append a brand-new
        # repairable two-strip defect to that cleaned GLB and re-run with the same rules.
        pos, faces, nor = self._vl_fixture_two_strips()
        cp, cf, cn, cc = self._cube_mesh()
        cp = cp + np.array([8.0, 0.0, 0.0], dtype=np.float32)
        off = len(pos)
        b_pos = np.concatenate([pos, cp], axis=0)
        b_faces = np.concatenate([faces, cf + off], axis=0).astype(np.uint32)
        b_nor = np.concatenate([nor, cn], axis=0).astype(np.float32)
        b_col = np.concatenate([np.full((len(pos), 3), 0.5, dtype=np.float32), cc], axis=0)
        # remove only the crease-angle flag pair by position rather than any unrelated '180'
        args = []
        skip = False
        for i, a in enumerate(self.VL_BRIDGE_ARGS):
            if skip:
                skip = False
                continue
            if a == "--crease-angle":
                skip = True
                continue
            args.append(a)
        base_src = write_mesh(self.dir / "fresh_base.glb", b_pos, b_faces, b_nor, colors=b_col)
        clean1, st1 = self.clean_enh(base_src, *args, tag="fresh_base_out")
        _, _, p1, n1, c1, _, i1, _ = read_out(clean1)
        # default crease splitting should leave multiple vertex ids at repeated positions
        uniq1 = {p.tobytes() for p in p1}
        self.assertGreater(len(p1), len(uniq1))
        # append a fresh un-repaired copy of the strip gap far from the cleaned geometry
        shift = np.array([6.0, 0.0, 0.0], dtype=np.float32)
        off2 = len(p1)
        f_pos = np.concatenate([p1, pos + shift], axis=0)
        f_faces = np.concatenate([i1, faces.astype(np.int64) + off2], axis=0).astype(np.uint32)
        f_nor = np.concatenate([n1, nor], axis=0).astype(np.float32)
        # write_mesh expects float colors (VEC3 float32)
        c1f = np.asarray(c1, dtype=np.float32)
        if c1f.ndim != 2 or c1f.shape[1] != 3:
            c1f = np.full((len(p1), 3), 0.5, dtype=np.float32)
        f_col = np.concatenate([c1f, np.full((len(pos), 3), 0.5, dtype=np.float32)], axis=0)
        fresh_src = write_mesh(self.dir / "fresh_defect.glb", f_pos, f_faces, f_nor, colors=f_col)
        out, st = self.clean_enh(fresh_src, *args, tag="fresh_defect_out")
        self.assertGreater(st["welded_vertices_merged"], 0)
        _, _, opos, _, _, _, oidx, _ = read_out(out)
        agg = {k: sum(p.get(k, 0) for p in st["crack_bridge"]["passes"])
               for k in ("bridged_edges", "tent_faces", "vertex_link_rejected", "edge_patch_faces", "added_faces")}
        self.assertGreater(agg["added_faces"], 0)
        self.assert_no_vertex_link_regressions(f_pos, f_faces.astype(np.int64), opos, oidx)
        out2, st2 = self.clean_enh(out, *args, tag="fresh_defect_out_p2")
        self.assertEqual(out.read_bytes(), out2.read_bytes())
        self.assertEqual(st2["crack_bridge"]["added_faces"], 0)
        self.assertEqual(st2["hole_fill"]["added_faces"], 0)
        self.assertEqual(st2["stage3_safety"]["cycle_fill"]["added_faces"], 0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--exe", default=None)
    known, rest = ap.parse_known_args()
    if known.exe:
        EXE = str(Path(known.exe).resolve())
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
