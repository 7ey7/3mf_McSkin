"""Comprehensive unit tests for backend.voxel_cad."""

from __future__ import annotations

import copy
import math
import unittest
from collections import Counter

from backend import voxel_cad


def validate_manifold_local(vertices: list[list[float]], triangles: list[list[int]]) -> dict:
    """Strict half-edge & signed-volume manifold validator."""
    directed: Counter[tuple[int, int]] = Counter()
    undirected: Counter[tuple[int, int]] = Counter()
    degenerate = 0
    signed_vol = 0.0

    for tri in triangles:
        a, b, c = tri
        if a == b or b == c or c == a:
            degenerate += 1
            continue
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        e1 = (vb[0] - va[0], vb[1] - va[1], vb[2] - va[2])
        e2 = (vc[0] - va[0], vc[1] - va[1], vc[2] - va[2])
        cr = (
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        )
        if math.sqrt(cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2) < 1e-11:
            degenerate += 1
            continue
        signed_vol += (
            va[0] * (vb[1] * vc[2] - vb[2] * vc[1])
            + va[1] * (vb[2] * vc[0] - vb[0] * vc[2])
            + va[2] * (vb[0] * vc[1] - vb[1] * vc[0])
        ) / 6.0

        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1
            undirected[(u, v) if u < v else (v, u)] += 1

    boundary_edges = sum(1 for cnt in undirected.values() if cnt == 1)
    non_manifold_edges = sum(1 for cnt in undirected.values() if cnt > 2)
    duplicate_half_edges = sum(1 for cnt in directed.values() if cnt > 1)
    return {
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "duplicate_half_edges": duplicate_half_edges,
        "degenerate_triangles": degenerate,
        "signed_volume_mm3": signed_vol,
        "is_watertight": (
            boundary_edges == 0
            and non_manifold_edges == 0
            and duplicate_half_edges == 0
            and degenerate == 0
            and len(triangles) >= 4
            and signed_vol > 0.0
        ),
    }


def _xy_bbox(part: dict) -> tuple[float, float, float, float]:
    xs = [v[0] for v in part["vertices"]]
    ys = [v[1] for v in part["vertices"]]
    return min(xs), min(ys), max(xs), max(ys)


def _min_z(part: dict) -> float:
    return min(v[2] for v in part["vertices"])


def _boxes_overlap_xy(a: tuple[float, float, float, float], b: tuple[float, float, float, float], eps: float = 1e-3) -> bool:
    return (a[0] < b[2] - eps and a[2] > b[0] + eps and a[1] < b[3] - eps and a[3] > b[1] + eps)


class TestVoxelCAD(unittest.TestCase):
    def _assert_part_manifold(self, part: dict, label: str = "") -> None:
        tag = label or part.get("part_id", "part")
        res = validate_manifold_local(part["vertices"], part["triangles"])
        self.assertTrue(res["is_watertight"], f"{tag} failed manifold check: {res}")
        self.assertEqual(res["boundary_edges"], 0, tag)
        self.assertEqual(res["non_manifold_edges"], 0, tag)
        self.assertEqual(res["duplicate_half_edges"], 0, tag)
        self.assertEqual(res["degenerate_triangles"], 0, tag)
        self.assertGreater(res["signed_volume_mm3"], 0.0, tag)

        # Also test canonical schema keys
        for key in (
            "part_id", "name", "group", "color", "color_name",
            "vertices", "triangles", "triangle_colors",
            "explode_dir", "connectors", "volume_mm3", "bbox_mm",
        ):
            self.assertIn(key, part, f"{tag} missing key {key}")
        self.assertTrue(part["color"].startswith("#") and len(part["color"]) == 7, tag)
        self.assertEqual(part["color"], part["color"].upper(), tag)

        # Verify survival after 1e-4 mm vertex welding (3MF export tolerance)
        try:
            from backend.export_3mf import repair_and_clean_mesh, validate_mesh_manifold
        except ImportError:
            return
        rv, rt = repair_and_clean_mesh(part["vertices"], part["triangles"], quantize_digits=4)
        vres = validate_mesh_manifold(rv, rt)
        self.assertTrue(vres["is_watertight"], f"{tag} failed post-3MF-weld check: {vres}")

    def _assert_print_bed_valid(self, bed_parts: list[dict], label: str = "") -> None:
        bboxes = []
        for p in bed_parts:
            self._assert_part_manifold(p, f"{label}:{p['part_id']}")
            self.assertAlmostEqual(_min_z(p), 0.0, places=4, msg=f"{label}:{p['part_id']} min_z != 0")
            bboxes.append((p["part_id"], _xy_bbox(p)))
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                self.assertFalse(
                    _boxes_overlap_xy(bboxes[i][1], bboxes[j][1]),
                    f"{label}: XY overlap between {bboxes[i][0]} {bboxes[i][1]} and {bboxes[j][0]} {bboxes[j][1]}",
                )

    def test_color_name_from_hex(self) -> None:
        self.assertEqual(voxel_cad.color_name_from_hex("#00a8af"), "Cyan (#00A8AF)")
        self.assertTrue(voxel_cad.color_name_from_hex("f00").endswith("(#FF0000)"))
        self.assertTrue(voxel_cad.color_name_from_hex("#3b3588").endswith("(#3B3588)"))

    def test_pinched_diagonal_checkerboard_and_l_shape(self) -> None:
        # Classic diagonal-edge pinch: (0,0,0) and (1,1,0)
        grid = {
            (0, 0, 0): "#00A8AF",
            (1, 1, 0): "#00A8AF",
            (2, 0, 0): "#00A8AF",
            (0, 2, 0): "#00A8AF",
            (1, 0, 1): "#00A8AF",
            (0, 1, 1): "#00A8AF",
            (2, 2, 1): "#00A8AF",
            # Connect around an L
            (0, 0, 1): "#00A8AF",
            (1, 1, 1): "#00A8AF",
        }
        v, t = voxel_cad._mesh_uniform_voxels(set(grid.keys()), 2.5)
        part = voxel_cad._make_part_dict("chk", "Checkerboard", "Test", "#00A8AF", v, t)
        self._assert_part_manifold(part, "checkerboard")

        # True 3D checkerboard (corner pinches too)
        cb3 = {
            (x, y, z)
            for x in range(3)
            for y in range(3)
            for z in range(3)
            if (x + y + z) % 2 == 0
        }
        v3, t3 = voxel_cad._mesh_uniform_voxels(cb3, 2.5)
        part3 = voxel_cad._make_part_dict("chk3", "Checkerboard3D", "Test", "#D63031", v3, t3)
        self._assert_part_manifold(part3, "checkerboard_3d")

        # Bridged 4-face pinched edge (solid roof above AND floor below bridge the corners!)
        bridged = {
            (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),  # solid floor z=0
            (0, 0, 1), (1, 1, 1),                        # diagonal pinch z=1
            (0, 0, 2), (1, 0, 2), (1, 1, 2), (0, 1, 2),  # solid roof z=2
        }
        vb, tb = voxel_cad._mesh_uniform_voxels(bridged, 2.5)
        part_b = voxel_cad._make_part_dict("brg", "BridgedPinch", "Test", "#346CD6", vb, tb)
        self._assert_part_manifold(part_b, "bridged_pinch")

    def test_voxel_head_with_1x1_eyes_stripes_and_hollow_safe_depth(self) -> None:
        grid: dict[tuple[int, int, int], str] = {}
        # 8x8x8 skin-colored head
        for x in range(8):
            for y in range(8):
                for z in range(8):
                    grid[(x, y, z)] = "#D9A066"
        # Hair cap (top layer + stripe down sides)
        for x in range(8):
            for y in range(8):
                grid[(x, y, 7)] = "#4E301C"
        for x in range(8):
            grid[(x, 7, 6)] = "#4E301C"
            grid[(x, 7, 5)] = "#4E301C"
        # 1x1 eyes (white + blue pupils) on front face y=0
        grid[(1, 0, 3)] = "#FFFFFF"
        grid[(2, 0, 3)] = "#346CD6"
        grid[(5, 0, 3)] = "#346CD6"
        grid[(6, 0, 3)] = "#FFFFFF"
        # Mouth stripe
        for x in range(2, 6):
            grid[(x, 0, 1)] = "#7E4E2C"

        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=2.5, clearance_mm=0.20, connector_type="auto", group_name="Head"
        )
        self.assertGreater(len(res["assembled_parts"]), 1)
        males = sum(1 for c in res["connectors_summary"] if c["role"] == "male")
        females = sum(1 for c in res["connectors_summary"] if c["role"] == "female")
        self.assertEqual(males, 6, f"HEAD expected 6 male tenons (hair+mouth+2 pupils+2 eyes), got {males}")
        self.assertEqual(females, 6, f"HEAD expected 6 female mortises, got {females}")
        for p in res["assembled_parts"]:
            self._assert_part_manifold(p, f"head:{p['part_id']}")
        self._assert_part_manifold(res["unified_mesh"], "head_unified")
        self._assert_print_bed_valid(res["print_bed_parts"], "head_bed")

    def test_voxel_thin_wall_hollow_safe(self) -> None:
        # Only 2 voxels thick along Y: mortise carve must leave >= 1 backing voxel
        grid = {}
        for x in range(4):
            for z in range(4):
                grid[(x, 0, z)] = "#346CD6"
                grid[(x, 1, z)] = "#346CD6"
        grid[(1, 0, 2)] = "#F5D742"
        grid[(2, 0, 2)] = "#F5D742"
        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=2.5, clearance_mm=0.20, group_name="ThinWall"
        )
        for p in res["assembled_parts"]:
            self._assert_part_manifold(p, f"thin:{p['part_id']}")
        self._assert_print_bed_valid(res["print_bed_parts"], "thin_bed")

    def test_extra_joints_snap_peg_and_dovetail(self) -> None:
        # Solid 8x4x12 torso block
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(-4, 4):
            for y in range(-2, 2):
                for z in range(0, 12):
                    grid[(x, y, z)] = "#00A8AF"
        S = 2.5
        for ctype in ("snap_peg", "dovetail"):
            extra = [
                {
                    "name": "Neck Joint",
                    "role": "male",
                    "axis": [0, 0, 1],
                    "center_mm": [0.0, 0.0, 12 * S],
                    "patch_size_mm": [10.0, 8.0],
                    "connector_type": ctype,
                },
                {
                    "name": "Left Shoulder",
                    "role": "female",
                    "axis": [1, 0, 0],
                    "center_mm": [4 * S, 0.0, 9 * S],
                    "patch_size_mm": [8.0, 8.0],
                    "connector_type": ctype,
                },
                {
                    "name": "Bottom Socket",
                    "role": "female",
                    "axis": [0, 0, -1],
                    "target_voxel_face": {"voxel": [0, 0, 0], "normal": [0, 0, -1]},
                    "connector_type": ctype,
                },
            ]
            res = voxel_cad.separate_voxels_by_color_glue_free(
                grid,
                voxel_size_mm=S,
                clearance_mm=0.20,
                connector_type=ctype,
                group_name=f"Torso_{ctype}",
                extra_joints=extra,
            )
            self.assertEqual(len(res["assembled_parts"]), 1)
            part = res["assembled_parts"][0]
            self._assert_part_manifold(part, f"extra_{ctype}")
            self.assertEqual(len(part["connectors"]), 3, f"expected all 3 stitched extra joints for {ctype}, got {part['connectors']}")
            self._assert_print_bed_valid(res["print_bed_parts"], f"extra_bed_{ctype}")

    def test_orient_and_pack_does_not_mutate_input(self) -> None:
        prims = [
            {"id": "base", "type": "box", "pos": [0, 0, 5], "size": [20, 20, 10], "rot": [0, 0, 0], "color": "#3A3F47", "name": "Base"},
            {"id": "top", "type": "box", "pos": [0, 0, 15], "size": [14, 14, 10], "rot": [0, 0, 0], "color": "#00A8AF", "name": "Top"},
        ]
        scene = voxel_cad.build_studio_scene(prims, [], separate_by_color=True)
        before = copy.deepcopy(scene["assembled_parts"])
        bed = voxel_cad.orient_and_pack_parts_for_bed(scene["assembled_parts"])
        self.assertEqual(scene["assembled_parts"], before, "orient_and_pack_parts_for_bed mutated input!")
        self._assert_print_bed_valid(bed, "immutability_bed")

        # Verify no male pegs point straight down (-Z) on print bed
        for p in bed:
            for c in p["connectors"]:
                if c.get("role") == "male":
                    self.assertGreater(c["axis"][2], -0.5, f"male peg points down on {p['part_id']}: {c}")

    def test_all_8_primitive_types_manifold(self) -> None:
        ptypes = [
            "box", "rounded_box", "cylinder", "tube", "cone", "sphere",
            "hex_prism", "pyramid", "chamfered_boss", "spur_gear", "mounting_plate",
        ]
        for i, pt in enumerate(ptypes):
            sz = [44.0, 32.0, 6.0] if pt == "mounting_plate" else ([28.0, 28.0, 6.0] if pt == "spur_gear" else ([12.0, 12.0, 12.0] if pt == "chamfered_boss" else [20.0, 16.0, 24.0]))
            prim = {
                "id": f"p_{pt}",
                "type": pt,
                "pos": [i * 45.0, 0.0, sz[2] * 0.5],
                "size": sz,
                "rot": [15.0, -10.0, 25.0] if pt in ("box", "cone", "pyramid") else [0.0, 0.0, 0.0],
                "color": "#00A8AF",
                "name": pt,
            }
            scene = voxel_cad.build_studio_scene([prim], [], separate_by_color=False)
            self.assertEqual(len(scene["assembled_parts"]), 1)
            self._assert_part_manifold(scene["assembled_parts"][0], f"prim_{pt}")

    def test_female_snap_teardrop_and_overhang_orientation(self) -> None:
        base = voxel_cad._connector_polygon_2d("snap_peg", 2.0, 0.20, "female", is_mouth=False)
        mouth = voxel_cad._connector_polygon_2d("snap_peg", 2.0, 0.20, "female", is_mouth=True)
        # Top vertices (y > 0.8 * r) have teardrop bridge-sag relief compared to bottom vertices
        top_r = max(math.hypot(x, y) for x, y in base if y > 0.0)
        bot_r = min(math.hypot(x, y) for x, y in base if y < 0.0)
        self.assertGreater(top_r, bot_r + 0.05)
        # Mouth chamfer lead-in expands beyond inner shaft
        mouth_bot_r = min(math.hypot(x, y) for x, y in mouth if y < 0.0)
        self.assertGreater(mouth_bot_r, bot_r + 0.25)

        # Upside-down chamfered boss (flared skirt at +Z) should flip onto wide skirt for zero overhang
        verts, tris = voxel_cad._gen_chamfered_boss(14.0, 14.0, 16.0)
        flipped_verts = [[x, -y, -z + 16.0] for x, y, z in verts]
        part = voxel_cad._make_part_dict("inv_boss", "Inverted Boss", "Test", "#10B981", flipped_verts, tris)
        bed = voxel_cad.orient_and_pack_parts_for_bed([part])
        self.assertAlmostEqual(_min_z(bed[0]), 0.0, places=4)
        # Wide base (z <= 0.5) should have larger XY span than top (z >= 15.5)
        low_r = max(math.hypot(v[0] - bed[0]["bbox_mm"][0] * 0.5, v[1] - bed[0]["bbox_mm"][1] * 0.5) for v in bed[0]["vertices"] if v[2] < 0.5)
        # Measure relative to bed center of this part
        xs = [v[0] for v in bed[0]["vertices"]]
        ys = [v[1] for v in bed[0]["vertices"]]
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        low_r = max(math.hypot(v[0] - cx, v[1] - cy) for v in bed[0]["vertices"] if v[2] < 0.5)
        high_r = max(math.hypot(v[0] - cx, v[1] - cy) for v in bed[0]["vertices"] if v[2] > 15.5)
        self.assertGreater(low_r, high_r)

    def test_touching_primitives_dovetail_and_voxel_fusion(self) -> None:
        prims = [
            {"id": "a", "type": "box", "pos": [0, 0, 6], "size": [36, 20, 12], "rot": [0, 0, 0], "color": "#3A3F47", "name": "Base"},
            {"id": "b", "type": "box", "pos": [-9, 0, 18], "size": [14, 14, 12], "rot": [0, 0, 0], "color": "#F58230", "name": "Left"},
            {"id": "c", "type": "cylinder", "pos": [9, 0, 18], "size": [14, 14, 12], "rot": [0, 0, 0], "color": "#00A8AF", "name": "Right"},
        ]
        # Dovetail mode
        sd = voxel_cad.build_studio_scene(prims, [], separate_by_color=True, connector_type="dovetail")
        self.assertGreater(len(sd["connectors_summary"]), 0)
        for p in sd["assembled_parts"]:
            self._assert_part_manifold(p, f"dov:{p['part_id']}")
        self._assert_print_bed_valid(sd["print_bed_parts"], "dov_bed")

        # Voxel fusion mode
        sf = voxel_cad.build_studio_scene(prims, [], voxel_size_mm=3.0, separate_by_color=True, voxel_fusion=True)
        self.assertGreater(len(sf["assembled_parts"]), 1)
        for p in sf["assembled_parts"]:
            self._assert_part_manifold(p, f"fuse:{p['part_id']}")
        self._assert_print_bed_valid(sf["print_bed_parts"], "fuse_bed")

    def test_all_4_studio_templates(self) -> None:
        templates = voxel_cad.get_studio_templates()
        self.assertEqual(len(templates), 5)
        expected_ids = {"modular_bot", "desk_organizer", "emblem_badge", "tolerance_tester", "cots_servo_mount"}
        self.assertEqual({t["id"] for t in templates}, expected_ids)

        for tpl in templates:
            scene = voxel_cad.build_studio_scene(
                tpl["primitives"],
                tpl["voxels"],
                voxel_size_mm=tpl["voxel_size_mm"],
                separate_by_color=True,
                clearance_mm=0.20,
                connector_type="auto",
            )
            self.assertGreater(len(scene["assembled_parts"]), 1, tpl["id"])
            males = sum(1 for c in scene["connectors_summary"] if c["role"] == "male")
            females = sum(1 for c in scene["connectors_summary"] if c["role"] == "female")
            self.assertGreater(males, 0, f"{tpl['id']} missing male connectors")
            self.assertEqual(males, females, f"{tpl['id']} unbalanced male/female connectors: {males} vs {females}")
            for p in scene["assembled_parts"]:
                self._assert_part_manifold(p, f"{tpl['id']}:{p['part_id']}")
            self._assert_print_bed_valid(scene["print_bed_parts"], f"{tpl['id']}_bed")
            if scene["unified_mesh"] is not None:
                self._assert_part_manifold(scene["unified_mesh"], f"{tpl['id']}_unified")

    def test_axis_nodes_mm_thin_outer_relief_layers(self) -> None:
        S = 2.5
        for scale in (0.35, 0.50):
            t_r = scale * S
            # 6x6x6 base core (-3..2) with warm skin + eyes (tenon inlays) + top/front/side thin outer relief
            grid: dict[tuple[int, int, int], str] = {}
            for x in range(-3, 3):
                for y in range(-3, 3):
                    for z in range(0, 6):
                        grid[(x, y, z)] = "#D9A066"
            # Flush 1x1 eyes on front face y=-3
            grid[(-2, -3, 3)] = "#FFFFFF"
            grid[(-1, -3, 3)] = "#346CD6"
            grid[(0, -3, 3)] = "#346CD6"
            grid[(1, -3, 3)] = "#FFFFFF"
            # Thin outer relief shell wrapping front (y=-4), back (y=3), left (x=-4), right (x=3), top (z=6)
            for x in range(-3, 3):
                for y in range(-3, 3):
                    grid[(x, y, 6)] = "#4E301C"
            for x in (-2, -1, 0, 1):
                grid[(x, -4, 5)] = "#4E301C"
                grid[(x, 3, 4)] = "#4E301C"
            for y in (-2, -1, 0, 1):
                grid[(-4, y, 4)] = "#4E301C"
                grid[(3, y, 4)] = "#4E301C"
            # Bevel-connected corner between top and front hat
            for x in (-2, -1, 0, 1):
                grid[(x, -4, 6)] = "#4E301C"

            x_map = {i: (i * S, (i + 1) * S) for i in range(-3, 3)}
            x_map[-4] = (-3 * S - t_r, -3 * S)
            x_map[3] = (3 * S, 3 * S + t_r)
            y_map = {i: (i * S, (i + 1) * S) for i in range(-3, 3)}
            y_map[-4] = (-3 * S - t_r, -3 * S)
            y_map[3] = (3 * S, 3 * S + t_r)
            z_map = {i: (i * S, (i + 1) * S) for i in range(0, 6)}
            z_map[6] = (6 * S, 6 * S + t_r)
            axis_nodes = (x_map, y_map, z_map)

            extra = [
                {
                    "name": "Bottom Neck Socket",
                    "role": "female",
                    "axis": [0, 0, -1],
                    "center_mm": [0.0, 0.0, 0.0],
                    "patch_size_mm": [10.0, 10.0],
                    "connector_type": "snap_peg",
                },
                {
                    "name": "Right Shoulder Target Face",
                    "role": "male",
                    "axis": [1, 0, 0],
                    "target_voxel_face": {"voxel": [2, 0, 2], "normal": [1, 0, 0]},
                    "connector_type": "snap_peg",
                },
            ]

            res = voxel_cad.separate_voxels_by_color_glue_free(
                grid,
                voxel_size_mm=S,
                clearance_mm=0.20,
                connector_type="auto",
                group_name=f"Relief_{int(scale * 100)}",
                extra_joints=extra,
                axis_nodes_mm=axis_nodes,
            )

            self.assertGreater(len(res["assembled_parts"]), 1)
            self.assertGreater(len(res["connectors_summary"]), 0)
            for p in res["assembled_parts"]:
                self._assert_part_manifold(p, f"relief_{scale}:{p['part_id']}")
            self._assert_part_manifold(res["unified_mesh"], f"relief_{scale}_unified")
            self._assert_print_bed_valid(res["print_bed_parts"], f"relief_{scale}_bed")

            # Exact reduced outer bbox on unified mesh: base 6*S + 2*t_r (X, Y), 6*S + t_r (Z)
            bbox = res["unified_mesh"]["bbox_mm"]
            self.assertAlmostEqual(bbox[0], 6 * S + 2 * t_r, places=3)
            self.assertAlmostEqual(bbox[1], 6 * S + 2 * t_r, places=3)
            self.assertAlmostEqual(bbox[2], 6 * S + t_r, places=3)

            # Both extra_joints should have stitched cleanly
            ej_names = {c.get("name") for c in res["connectors_summary"]}
            self.assertIn("Bottom Neck Socket", ej_names)
            self.assertIn("Right Shoulder Target Face", ej_names)

            # Tenon inlays (white/blue eyes) should still be present with tenon_mortise connectors
            tenon_cnt = sum(1 for c in res["connectors_summary"] if c["type"] == "tenon_mortise")
            self.assertGreaterEqual(tenon_cnt, 4)

    def test_axis_nodes_mm_invalid_span_raises(self) -> None:
        bad_nodes = ({0: (2.0, 2.0)}, {}, {})
        with self.assertRaises(ValueError):
            voxel_cad.separate_voxels_by_color_glue_free(
                {(0, 0, 0): "#00A8AF"},
                voxel_size_mm=2.5,
                axis_nodes_mm=bad_nodes,
            )

    def test_two_tone_vertical_leg_surface_bfs_fill(self) -> None:
        # (a) 4x4x12 leg: white lower shoes (z=0..4), black upper pants (z=5..11)
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(4):
            for y in range(4):
                for z in range(12):
                    grid[(x, y, z)] = "#FFFFFF" if z <= 4 else "#181A1E"
        # Inject hidden interior noise to prove surface-BFS overwrites interior cleanly
        grid[(1, 1, 2)] = "#181A1E"
        grid[(2, 2, 8)] = "#FFFFFF"
        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=2.5, clearance_mm=0.20, connector_type="auto", group_name="TwoToneLeg"
        )
        self.assertEqual(len(res["assembled_parts"]), 2)
        males = [c for c in res["connectors_summary"] if c["role"] == "male"]
        females = [c for c in res["connectors_summary"] if c["role"] == "female"]
        self.assertEqual(len(males), 1)
        self.assertEqual(len(females), 1)
        self.assertEqual(males[0]["type"], "snap_peg")
        for p in res["assembled_parts"]:
            self._assert_part_manifold(p, f"twotone:{p['part_id']}")
        self._assert_print_bed_valid(res["print_bed_parts"], "twotone_bed")

    def test_stacked_outer_relief_uband_stripes_all_connected(self) -> None:
        # (b) Orange arm core (x=0..2, y=-2..1, z=0..11) with 0.40x outer-relief black/red/yellow U-bands
        S = 2.5
        t_r = 0.40 * S
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(3):
            for y in range(-2, 2):
                for z in range(12):
                    grid[(x, y, z)] = "#FF5F08"
        # Flush armband stripes on base outer shell AND 0.40x U-band relief wrapping outer x=3 and front/back y=-3,2
        for z, col in ((5, "#181A1E"), (6, "#FF0000"), (7, "#FFCD00")):
            for y in range(-2, 2):
                grid[(3, y, z)] = col
            for x in range(4):
                grid[(x, -3, z)] = col
                grid[(x, 2, z)] = col
        x_map = {i: (i * S, (i + 1) * S) for i in range(3)}
        x_map[3] = (3 * S, 3 * S + t_r)
        y_map = {i: (i * S, (i + 1) * S) for i in range(-2, 2)}
        y_map[-3] = (-2 * S - t_r, -2 * S)
        y_map[2] = (2 * S, 2 * S + t_r)
        z_map = {i: (i * S, (i + 1) * S) for i in range(12)}
        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid,
            voxel_size_mm=S,
            clearance_mm=0.20,
            connector_type="auto",
            group_name="ArmBands",
            axis_nodes_mm=(x_map, y_map, z_map),
        )
        self.assertEqual(len(res["assembled_parts"]), 4)
        for p in res["assembled_parts"]:
            self.assertGreaterEqual(len(p["connectors"]), 1, f"unattached part {p['name']}")
            self._assert_part_manifold(p, f"armband:{p['part_id']}")
        males = sum(1 for c in res["connectors_summary"] if c["role"] == "male")
        females = sum(1 for c in res["connectors_summary"] if c["role"] == "female")
        self.assertEqual(males, females)
        self._assert_print_bed_valid(res["print_bed_parts"], "armband_bed")

    def test_two_voxel_cap_no_back_wall_punch_through(self) -> None:
        # (c) Solid 4x4x6 core topped by a 2-voxel-thick (5.0 mm) contrasting cap
        S = 2.5
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(4):
            for y in range(4):
                for z in range(6):
                    grid[(x, y, z)] = "#FF5F08"
                for z in range(6, 8):
                    grid[(x, y, z)] = "#2E8B57"
        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=S, clearance_mm=0.20, connector_type="snap_peg", group_name="TwoVoxCap"
        )
        self.assertEqual(len(res["assembled_parts"]), 2)
        for p in res["assembled_parts"]:
            self._assert_part_manifold(p, f"cap:{p['part_id']}")
            self.assertGreaterEqual(len(p["connectors"]), 1)
            # No female socket may exceed (5.0 mm - min_wall) and punch through the outer cap face
            for c in p["connectors"]:
                if c["role"] == "female" and c["type"] == "snap_peg":
                    self.assertLess(c["length_mm"], 5.0 - 0.5)
        self._assert_print_bed_valid(res["print_bed_parts"], "cap_bed")

    def test_extra_joint_with_front_drawstring_mortises(self) -> None:
        # (d) Torso block (x=-4..3, y=-2..1, z=12..23) with front black drawstring inlays reaching z=23
        S = 2.5
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(-4, 4):
            for y in range(-2, 2):
                for z in range(12, 24):
                    grid[(x, y, z)] = "#FF5F08"
        # Two front drawstrings reaching right up to the neck deck z=23
        for z in range(17, 24):
            grid[(-2, -2, z)] = "#181A1E"
            grid[(1, -2, z)] = "#181A1E"
        extra = [
            {
                "name": "Neck Joint",
                "role": "male",
                "axis": [0, 0, 1],
                "center_mm": [0.0, 0.0, 24.0 * S],
                "patch_size_mm": [10.0, 8.0],
                "connector_type": "snap_peg",
                "peg_radius_mm": 1.4,
                "peg_length_mm": 3.5,
            }
        ]
        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid,
            voxel_size_mm=S,
            clearance_mm=0.20,
            connector_type="auto",
            group_name="DrawstringTorso",
            extra_joints=extra,
        )
        neck = [c for c in res["connectors_summary"] if c.get("name") == "Neck Joint"]
        self.assertEqual(len(neck), 1, f"Neck Joint missing: {res['connectors_summary']}")
        for p in res["assembled_parts"]:
            self.assertGreaterEqual(len(p["connectors"]), 1, f"unattached part {p['name']}")
            self._assert_part_manifold(p, f"drawstring:{p['part_id']}")
        self._assert_print_bed_valid(res["print_bed_parts"], "drawstring_bed")

    def test_one_voxel_thick_parent_blind_mortise_fallback(self) -> None:
        # (e) 1-voxel-thick 5x5 plate with a contrasting 1x1 inlay on top -> must use blind mortise
        S = 3.0
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(5):
            for y in range(5):
                grid[(x, y, 0)] = "#3A3F47"
        grid[(2, 2, 1)] = "#D63031"
        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=S, clearance_mm=0.20, connector_type="auto", group_name="BlindPlate"
        )
        self.assertEqual(len(res["assembled_parts"]), 2)
        for p in res["assembled_parts"]:
            self.assertGreaterEqual(len(p["connectors"]), 1, f"unattached part {p['name']}")
            self._assert_part_manifold(p, f"blind:{p['part_id']}")
        males = [c for c in res["connectors_summary"] if c["role"] == "male"]
        females = [c for c in res["connectors_summary"] if c["role"] == "female"]
        self.assertEqual(len(males), 1)
        self.assertEqual(len(females), 1)
        self.assertEqual(males[0]["type"], "tenon_mortise")
        self._assert_print_bed_valid(res["print_bed_parts"], "blind_bed")

    def test_l_shaped_leg_picks_vertical_slide_free_axis(self) -> None:
        # Mirrors 7ey7 leg geometry: white shoe base (z=0..4) + vertical white stripe (x=0, y=1..2, z=5..11)
        # + white collar at z=5 on x=3 so horizontal slide is blocked in BOTH ±X and ±Y;
        # ONLY vertical slide-out (0, 0, +1) is collision-free!
        S = 2.5
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(4):
            for y in range(4):
                for z in range(6):
                    grid[(x, y, z)] = "#F2F2F2"
                for z in range(6, 12):
                    grid[(x, y, z)] = "#1A1A1A"
        for z in range(6, 12):
            grid[(0, 1, z)] = "#F2F2F2"
            grid[(3, 2, z)] = "#F2F2F2"

        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=S, clearance_mm=0.20, connector_type="auto", group_name="LShoeLeg"
        )
        self.assertEqual(len(res["assembled_parts"]), 2)
        pants = next(p for p in res["assembled_parts"] if p["color"] == "#1A1A1A")
        mconns = [c for c in pants["connectors"] if c["role"] == "male"]
        self.assertEqual(len(mconns), 1)
        # Male axis points inward into shoe: (0, 0, -1), pull axis is (0, 0, +1)!
        self.assertEqual([round(x) for x in mconns[0]["axis"]], [0, 0, -1])
        self._assert_part_manifold(pants, "l_leg_pants")
        self._assert_print_bed_valid(res["print_bed_parts"], "l_leg_bed")

    def test_closed_ring_auto_splits_into_slide_free_halves(self) -> None:
        # Solid 4x4x6 core with wider flanges at z=0 and z=5 trapping a closed 4-sided O-ring at z=2
        # (core stays 1 connected piece; ring is genuinely blocked on ALL 6 cardinal axes until split!)
        S = 2.5
        grid: dict[tuple[int, int, int], str] = {}
        for x in range(4):
            for y in range(4):
                for z in range(6):
                    grid[(x, y, z)] = "#3A3F47"
        for x in range(-1, 5):
            for y in range(-1, 5):
                if x in (-1, 4) or y in (-1, 4):
                    grid[(x, y, 0)] = "#3A3F47"
                    grid[(x, y, 5)] = "#3A3F47"
                    grid[(x, y, 2)] = "#E5B526"

        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=S, clearance_mm=0.20, connector_type="auto", group_name="ClosedRing"
        )
        # Ring must auto-split into >= 2 parts, all connected & 100% manifold
        ring_parts = [p for p in res["assembled_parts"] if p["color"] == "#E5B526"]
        self.assertGreaterEqual(len(ring_parts), 2, f"Closed ring was not split: {len(ring_parts)}")
        for p in res["assembled_parts"]:
            self.assertGreaterEqual(len(p["connectors"]), 1, f"Loose part {p['part_id']}")
            self._assert_part_manifold(p, f"ring:{p['part_id']}")
        self._assert_print_bed_valid(res["print_bed_parts"], "ring_bed")

    def test_small_part_tolerance_boosts(self) -> None:
        # Small r=1.4 mm snap peg gets boosted radial clearance (~0.264 mm at tol=0.20)
        eff_small = voxel_cad._effective_collar_clearance(1.4, 0.20)
        self.assertGreater(eff_small, 0.25)
        self.assertAlmostEqual(eff_small, 0.264, places=3)
        # Large r=2.8 mm snap peg stays at requested tol=0.20
        self.assertAlmostEqual(voxel_cad._effective_collar_clearance(2.8, 0.20), 0.20, places=3)

        # 1x1 blind mortise on 2.5 mm voxel gets >= 0.25 mm clearance and sturdy >= 0.90 mm tenon
        S = 2.5
        grid = {(x, y, 0): "#3A3F47" for x in range(4) for y in range(4)}
        grid[(2, 2, 1)] = "#D63031"
        res = voxel_cad.separate_voxels_by_color_glue_free(
            grid, voxel_size_mm=S, clearance_mm=0.20, connector_type="auto", group_name="SmallTol"
        )
        child = next(p for p in res["assembled_parts"] if p["color"] == "#D63031")
        mc = child["connectors"][0]
        self.assertGreaterEqual(mc["clearance_mm"], 0.25)
        # Measure tenon plug lateral width protruding below z=2.5 (inside pocket)
        tenon_verts = [v for v in child["vertices"] if v[2] < 2.49]
        tw_x = max(v[0] for v in tenon_verts) - min(v[0] for v in tenon_verts)
        tw_y = max(v[1] for v in tenon_verts) - min(v[1] for v in tenon_verts)
        self.assertGreaterEqual(min(tw_x, tw_y), 0.90, f"Fragile blind tenon: {tw_x:.3f} x {tw_y:.3f}")


if __name__ == "__main__":
    unittest.main()
