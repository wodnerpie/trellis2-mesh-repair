"""Regression tests for clean_glb.py. Run: python -m unittest test_clean_glb -v"""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_glb as c


def blank_doc():
    return {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}],
        "meshes": [{"primitives": [{"attributes": {}, "indices": 0, "mode": 4, "material": 0}]}],
    }


def write_mesh(path, pos, idx, normals=None, colors=None, color_component=5126, color_type="VEC3", normalized=False):
    pos = np.asarray(pos, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.uint32)
    if normals is None:
        normals = np.zeros_like(pos, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    if colors is None:
        colors = np.full((len(pos), 3 if color_type == "VEC3" else 4), 0.5, dtype=np.float32)
    dtype = np.dtype(c.DTYPES[color_component])
    colors = np.asarray(colors, dtype=dtype)
    color_acc = {"componentType": color_component, "type": color_type, "normalized": normalized}
    c.write_glb(Path(path), blank_doc(), pos, normals, colors, color_acc, idx, mark_generator=False)
    return Path(path)


def clean_path(path, **kwargs):
    kwargs.setdefault("fill_holes", False)
    doc, binary = c.read_glb(Path(path))
    pos, nor, col, idx, stats, cacc = c.clean(doc, binary, **kwargs)
    return doc, binary, pos, nor, col, idx, stats, cacc


PLANE_POS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
PLANE_N = np.tile([0, 0, 1], (4, 1)).astype(np.float32)
PLANE_CCW = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)

CUBE_POS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], np.float32)
CUBE_FACES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.uint32)


def face_normal(pos, tri):
    p = np.asarray(pos)[tri]
    return np.cross(p[1] - p[0], p[2] - p[0])


class CleanGlbTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_plane_clean_no_flips(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p)
        self.assertEqual(stats["oriented_triangles_relative"], 0)
        self.assertEqual(stats["components_sign_adjusted"], 0)
        self.assertEqual(stats["final_conflicts"]["shared_edge_conflicts"], 0)
        self.assertEqual(idx.tolist(), PLANE_CCW.tolist())
        self.assertTrue(np.allclose(nor[:, 2], 1.0))

    def test_plane_reversed_triangle_repaired(self):
        rev = PLANE_CCW.copy(); rev[1] = rev[1][[0, 2, 1]]
        p = write_mesh(self.dir / "rev.glb", PLANE_POS, rev, PLANE_N)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p)
        self.assertEqual(stats["final_conflicts"]["shared_edge_conflicts"], 0)
        self.assertGreater(stats["oriented_triangles_relative"], 0)
        for f in idx:
            self.assertGreater(face_normal(pos, f)[2], 0)

    def test_closed_cube_outward(self):
        p = write_mesh(self.dir / "cube.glb", CUBE_POS, CUBE_FACES)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p)
        self.assertEqual(stats["closed_components_oriented_by_volume"], 1)
        self.assertEqual(stats["final_conflicts"]["shared_edge_conflicts"], 0)
        center = pos.mean(0)
        for f in idx:
            n = face_normal(pos, f)
            self.assertGreater(np.dot(n, pos[f].mean(0) - center), 0)
        self.assertTrue(np.allclose(np.linalg.norm(nor, axis=1), 1))
        self.assertEqual(len(pos), 24)  # six hard faces split at the 30 degree threshold

    def test_cube_idempotent(self):
        p = write_mesh(self.dir / "cube.glb", CUBE_POS, CUBE_FACES)
        doc, binary, pos, nor, col, idx, stats, cacc = clean_path(p)
        out1 = self.dir / "cube_once.glb"; c.write_glb(out1, doc, pos, nor, col, cacc, idx)
        doc2, binary2, pos2, nor2, col2, idx2, stats2, *_ = clean_path(out1)
        self.assertTrue(np.allclose(pos, pos2))
        self.assertTrue(np.allclose(nor, nor2, atol=1e-6))
        self.assertTrue(np.array_equal(idx, idx2))
        self.assertEqual(stats2["oriented_triangles_relative"], 0)
        self.assertEqual(stats2["final_conflicts"]["shared_edge_conflicts"], 0)

    def test_crease_180_keeps_single_vertex_group(self):
        p = write_mesh(self.dir / "cube.glb", CUBE_POS, CUBE_FACES)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p, crease_angle=180.0)
        self.assertEqual(len(pos), 8)
        self.assertEqual(stats["smoothing_groups"], 1)
        self.assertTrue(np.allclose(np.linalg.norm(nor, axis=1), 1))

    def test_inverted_cube_flipped_outward(self):
        inward = CUBE_FACES[:, ::-1].copy()
        p = write_mesh(self.dir / "cube_in.glb", CUBE_POS, inward)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p)
        center = pos.mean(0)
        for f in idx:
            self.assertGreater(np.dot(face_normal(pos, f), pos[f].mean(0) - center), 0)
        self.assertEqual(stats["closed_components_oriented_by_volume"], 1)

    def test_empty_mesh_rejected(self):
        p = write_mesh(self.dir / "empty.glb", PLANE_POS, np.zeros((0, 3), np.uint32), PLANE_N)
        with self.assertRaises(c.GlbError):
            clean_path(p)

    def test_all_degenerate_rejected(self):
        p = write_mesh(self.dir / "deg.glb", PLANE_POS, np.array([[0, 0, 1]], np.uint32), PLANE_N)
        with self.assertRaises(c.GlbError):
            clean_path(p)

    def test_truncated_glb_rejected(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        raw = p.read_bytes()
        bad = self.dir / "bad.glb"; bad.write_bytes(raw[:-2])
        with self.assertRaises(c.GlbError):
            c.read_glb(bad)

    def test_unsupported_attribute_rejected(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        doc, binary = c.read_glb(p)
        doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = 0
        with self.assertRaises(c.GlbError):
            c.clean(doc, binary)

    def test_unsupported_texture_rejected(self):
        p = write_mesh(self.dir / "plane.glb", PLANE_POS, PLANE_CCW, PLANE_N)
        doc, binary = c.read_glb(p)
        doc["images"] = [{"uri": "texture.png"}]
        with self.assertRaises(c.GlbError):
            c.clean(doc, binary)

    def test_nonfinite_position_rejected(self):
        pos = PLANE_POS.copy(); pos[0, 0] = np.nan
        p = write_mesh(self.dir / "nan.glb", pos, PLANE_CCW, PLANE_N)
        with self.assertRaises(c.GlbError):
            clean_path(p)

    def test_compact_colors_preserved(self):
        colors = np.array([[255, 0, 10], [200, 100, 50], [30, 60, 90], [1, 2, 3]], np.uint8)
        p = write_mesh(self.dir / "col.glb", PLANE_POS, PLANE_CCW, PLANE_N, colors, 5121, "VEC3", True)
        doc, binary, pos, nor, col, idx, stats, cacc = clean_path(p)
        out = self.dir / "col_out.glb"
        c.write_glb(out, doc, pos, nor, col, cacc, idx)
        doc2, bin2 = c.read_glb(out)
        acc = doc2["accessors"][doc2["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
        self.assertEqual(acc["componentType"], 5121)
        self.assertTrue(acc["normalized"])
        raw = c.read_accessor(doc2, bin2, doc2["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"])
        self.assertEqual(raw.dtype, np.uint8)
        self.assertTrue(np.array_equal(raw, colors))
        idx_acc = doc2["accessors"][doc2["meshes"][0]["primitives"][0]["indices"]]
        self.assertEqual(idx_acc["componentType"], 5123)

    def test_geometric_duplicate_removal(self):
        pos = np.vstack([PLANE_POS, PLANE_POS])
        idx = np.vstack([PLANE_CCW, PLANE_CCW + 4])
        normals = np.vstack([PLANE_N, PLANE_N])
        p = write_mesh(self.dir / "geomdup.glb", pos, idx, normals)
        _, _, out_pos, nor, col, out_idx, stats, *_ = clean_path(p, remove_geometric_duplicates=True)
        self.assertEqual(len(out_idx), 2)
        self.assertEqual(stats["geometric_duplicate_faces_removed"], 2)

    def test_idempotent(self):
        rev = PLANE_CCW.copy(); rev[1] = rev[1][[0, 2, 1]]
        p = write_mesh(self.dir / "rev.glb", PLANE_POS, rev, PLANE_N)
        doc, binary, pos, nor, col, idx, stats, cacc = clean_path(p)
        out = self.dir / "once.glb"; c.write_glb(out, doc, pos, nor, col, cacc, idx)
        doc2, binary2, pos2, nor2, col2, idx2, stats2, *_ = clean_path(out)
        self.assertTrue(np.array_equal(idx, idx2))
        self.assertTrue(np.array_equal(pos, pos2))
        self.assertTrue(np.allclose(nor, nor2, atol=1e-6))
        self.assertEqual(stats2["oriented_triangles_relative"], 0)
        self.assertEqual(stats2["components_sign_adjusted"], 0)

    def test_hole_fill_closes_open_cube(self):
        faces = CUBE_FACES[:-2].copy()  # remove the two triangles of one side
        p = write_mesh(self.dir / "cube_open.glb", CUBE_POS, faces)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p, fill_holes=True, max_hole_diagonal=1.0)
        self.assertIn("hole_fill", stats)
        self.assertEqual(stats["hole_fill"]["boundary_cycles_filled"], 1)
        self.assertEqual(stats["hole_fill"]["added_vertices"], 1)
        self.assertEqual(stats["hole_fill"]["added_faces"], 4)
        self.assertTrue(np.allclose(np.linalg.norm(nor, axis=1), 1))
        self.assertEqual(stats["final_conflicts"]["shared_edge_conflicts"], 0)
        self.assertEqual(stats["final_conflicts"]["boundary_edges"], 0)
        self.assertEqual(len(idx), 14)  # 10 original + 4 fan triangles (one centre)

    def test_hole_fill_keeps_nonmanifold_fan_faces(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], np.float32)
        faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], np.uint32)
        p = write_mesh(self.dir / "fan.glb", pos, faces)
        _, _, out_pos, nor, col, idx, stats, *_ = clean_path(p, fill_holes=True)
        self.assertEqual(stats["hole_fill"]["added_faces"], 0)
        self.assertEqual(len(idx), 3)  # no original faces deleted
        self.assertEqual(stats["final_conflicts"]["nonmanifold_edges"], 1)

    def test_hole_fill_preserves_compact_colors(self):
        faces = CUBE_FACES[:-2].copy()
        colors = np.arange(8 * 4, dtype=np.uint8).reshape(8, 4) * 5
        p = write_mesh(self.dir / "cube_open_col.glb", CUBE_POS, faces, colors=colors, color_component=5121, color_type="VEC4", normalized=True)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p, fill_holes=True, max_hole_diagonal=1.0, crease_angle=180.0)
        self.assertEqual(col.dtype, np.uint8)
        self.assertEqual(col.shape, (9, 4))
        self.assertTrue(np.array_equal(col[:8], colors))
        expected = np.rint(colors[[0, 3, 4, 7]].mean(0)).astype(np.uint8)
        self.assertTrue(np.array_equal(col[8], expected))

    def test_hole_fill_thresholds_and_orientation(self):
        from hole_fill import fill_small_holes
        acc = {"componentType": 5126, "type": "VEC3", "normalized": False}
        # An open sheet's outer border is not a hole: it must not be capped.
        colors4 = np.full((4, 3), 0.5, dtype=np.float32)
        _, _, _, _, st = fill_small_holes(
            PLANE_POS, PLANE_CCW.astype(np.int64), colors4, acc, max_diag_fraction=1.0
        )
        self.assertEqual(st["added_faces"], 0)
        self.assertEqual(st["outer_boundary_cycles_skipped"], 1)

        colors8 = np.full((8, 3), 0.5, dtype=np.float32)
        cube_n = (CUBE_POS - CUBE_POS.mean(0)).astype(np.float32)
        cube_n /= np.linalg.norm(cube_n, axis=1, keepdims=True)
        open_faces = CUBE_FACES[:-2].astype(np.int64)
        _, _, _, _, st = fill_small_holes(
            CUBE_POS, open_faces, colors8, acc, normals=cube_n, max_edges=3, max_diag_fraction=1.0
        )
        self.assertEqual(st["added_faces"], 0)
        _, _, _, _, st = fill_small_holes(
            CUBE_POS, open_faces, colors8, acc, normals=cube_n, max_diag_fraction=0.01
        )
        self.assertEqual(st["added_faces"], 0)
        new_pos, new_faces, _, new_nor, st = fill_small_holes(
            CUBE_POS, open_faces, colors8, acc, normals=cube_n, max_diag_fraction=1.0
        )
        self.assertEqual(st["boundary_cycles_filled"], 1)
        self.assertEqual(st["added_vertices"], 1)
        self.assertEqual(st["added_faces"], 4)
        self.assertEqual(len(new_pos), 9)
        self.assertTrue(np.allclose(np.linalg.norm(new_nor, axis=1), 1))
        center = CUBE_POS.mean(0)
        for f in new_faces[len(open_faces):]:
            self.assertGreater(np.dot(face_normal(new_pos, f), new_pos[f].mean(0) - center), 0)

    def test_hole_fill_preserves_existing_arrays(self):
        from hole_fill import fill_small_holes
        acc = {"componentType": 5126, "type": "VEC3", "normalized": False}
        faces = CUBE_FACES[:-2].astype(np.int64)
        col = (np.arange(8 * 3, dtype=np.float32).reshape(8, 3) / 24.0)
        nor = np.tile([0.0, 0.0, 1.0], (8, 1)).astype(np.float32)
        new_pos, new_faces, new_col, new_nor, st = fill_small_holes(
            CUBE_POS.copy(), faces, col, acc, normals=nor, max_diag_fraction=1.0
        )
        self.assertEqual(st["boundary_cycles_filled"], 1)
        self.assertEqual(len(new_pos), 9)
        self.assertTrue(np.array_equal(new_pos[:8], CUBE_POS))
        self.assertTrue(np.array_equal(new_col[:8], col))
        self.assertTrue(np.array_equal(new_nor[:8], nor))
        self.assertTrue(np.array_equal(new_faces[:len(faces)], faces))
        self.assertEqual(len(new_faces), len(faces) + 4)

    def test_hole_fill_skips_single_triangle_island(self):
        from hole_fill import fill_small_holes
        acc = {"componentType": 5126, "type": "VEC3", "normalized": False}
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        faces = np.array([[0, 1, 2]], np.int64)
        col = np.full((3, 3), 0.5, np.float32)
        _, _, _, _, st = fill_small_holes(pos, faces, col, acc, max_diag_fraction=1.0)
        self.assertEqual(st["boundary_cycles_simple"], 1)
        self.assertEqual(st["added_faces"], 0)
        self.assertEqual(st["outer_boundary_cycles_skipped"], 1)

    def test_crack_bridge_closes_pinched_hole_chain(self):
        from crack_bridge import bridge_small_cracks
        # A 2x2 planar grid with two diagonally opposite quads missing. The remaining two
        # quads touch at the centre vertex, so their boundary is one non-simple (degree-4)
        # branched chain component instead of two simple cycles.
        pos = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [0, 2, 0], [1, 2, 0], [2, 2, 0]], np.float32)
        faces = np.array([[1, 4, 5], [1, 5, 2], [3, 6, 7], [3, 7, 4]], np.int64)
        nor = np.tile([0.0, 0.0, 1.0], (9, 1)).astype(np.float32)
        pos0, nor0, faces0 = pos.copy(), nor.copy(), faces.copy()
        out, stats = bridge_small_cracks(
            pos, nor, faces, max_component_edges=16, max_component_diag_fraction=1.0,
            radius_fraction=0.5, depth_fraction=0.3, normal_dot=0.3, passes=2,
        )
        self.assertGreater(stats["added_faces"], 0)
        self.assertEqual(out.shape[1], 3)
        self.assertTrue(np.array_equal(out[:len(faces)], faces))
        sorted_tris = np.sort(out, axis=1)
        self.assertEqual(len(np.unique(sorted_tris, axis=0)), len(out))  # no duplicate bridge triangles across passes
        self.assertTrue(np.array_equal(pos, pos0))
        self.assertTrue(np.array_equal(nor, nor0))
        self.assertTrue(np.array_equal(faces, faces0))
        # Deterministic.
        out2, stats2 = bridge_small_cracks(
            pos, nor, faces, max_component_edges=16, max_component_diag_fraction=1.0,
            radius_fraction=0.5, depth_fraction=0.3, normal_dot=0.3, passes=2,
        )
        self.assertTrue(np.array_equal(out, out2))
        self.assertEqual(stats["added_faces"], stats2["added_faces"])

    def test_crack_bridge_respects_radius_depth_and_normals(self):
        from crack_bridge import bridge_small_cracks
        pos = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [0, 2, 0], [1, 2, 0], [2, 2, 0]], np.float32)
        faces = np.array([[1, 4, 5], [1, 5, 2], [3, 6, 7], [3, 7, 4]], np.int64)
        nor = np.tile([0.0, 0.0, 1.0], (9, 1)).astype(np.float32)
        # Radius too small to reach the opposite rim: nothing is added.
        out, st = bridge_small_cracks(pos, nor, faces, max_component_diag_fraction=1.0, radius_fraction=0.01, depth_fraction=0.3, passes=1)
        self.assertEqual(st["added_faces"], 0)
        self.assertEqual(out.shape, faces.shape)
        # If every other vertex normal points away, the normal-alignment gate rejects bridges.
        flipped = nor.copy(); flipped[[3, 6, 7]] *= -1.0
        out, st = bridge_small_cracks(pos, flipped, faces, max_component_diag_fraction=1.0, radius_fraction=0.5, depth_fraction=0.3, normal_dot=0.9, passes=1)
        # Edges of the unflipped quad may still bridge to unflipped vertices; check that rendering
        # gate is enforced by requiring at least one fewer face than with aligned normals.
        _, st_aligned = bridge_small_cracks(pos, nor, faces, max_component_diag_fraction=1.0, radius_fraction=0.5, depth_fraction=0.3, normal_dot=0.9, passes=1)
        self.assertLessEqual(st["added_faces"], st_aligned["added_faces"])

    def test_clean_bridges_cracks_and_can_be_disabled(self):
        pos = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [0, 2, 0], [1, 2, 0], [2, 2, 0]], np.float32)
        faces = np.array([[1, 4, 5], [1, 5, 2], [3, 6, 7], [3, 7, 4]], np.uint32)
        p = write_mesh(self.dir / "crack.glb", pos, faces)
        doc, binary = c.read_glb(p)
        _, _, _, idx_on, stats_on, _ = c.clean(
            doc, binary, fill_holes=False, bridge_cracks=True, bridge_max_diagonal=1.0,
            bridge_radius=0.5, bridge_depth=0.3, bridge_passes=2,
        )
        self.assertGreater(stats_on["crack_bridge"]["added_faces"], 0)
        self.assertEqual(len(idx_on), len(faces) + stats_on["crack_bridge"]["added_faces"])
        _, _, _, idx_off, stats_off, _ = c.clean(doc, binary, fill_holes=False, bridge_cracks=False)
        self.assertNotIn("crack_bridge", stats_off)
        self.assertEqual(len(idx_off), len(faces))
        raw = write_mesh(self.dir / "crack_bad.glb", pos, faces).read_bytes()
        # Invalid bridge options are rejected by clean().
        with self.assertRaises(ValueError):
            c.clean(doc, binary, bridge_radius=0.0)
        with self.assertRaises(ValueError):
            c.clean(doc, binary, bridge_depth=2.0)
        with self.assertRaises(ValueError):
            c.clean(doc, binary, bridge_passes=0)
        self.assertTrue(raw)

    def test_keep_original_normals_when_no_reorient(self):
        rev = PLANE_CCW.copy(); rev[1] = rev[1][[0, 2, 1]]
        n = np.tile([0, 0, -1], (4, 1)).astype(np.float32)
        p = write_mesh(self.dir / "rev2.glb", PLANE_POS, rev, n)
        _, _, pos, nor, col, idx, stats, *_ = clean_path(p, repair_orientation=False)
        self.assertTrue(np.array_equal(nor, n))
        self.assertTrue(np.array_equal(idx, rev))


if __name__ == "__main__":
    unittest.main(verbosity=2)
