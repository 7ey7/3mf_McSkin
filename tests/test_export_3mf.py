"""Unit tests for backend.export_3mf."""

from __future__ import annotations

import io
import json
import math
import struct
import unittest
import zipfile
from xml.etree import ElementTree as ET

from backend.export_3mf import (
    CORE_NS,
    FDM_MATERIAL_PROFILES,
    MATERIAL_NS,
    analyze_fdm_dfm,
    estimate_fdm_effective_volume_mm3,
    export_3mf_bytes,
    export_color_pack_zip,
    export_stl_bytes,
    parse_and_verify_3mf,
    repair_and_clean_mesh,
    validate_mesh_manifold,
)


def make_box(
    ox: float = 0.0,
    oy: float = 0.0,
    oz: float = 0.0,
    sx: float = 10.0,
    sy: float = 10.0,
    sz: float = 10.0,
) -> tuple[list[list[float]], list[list[int]]]:
    """Build a watertight right-handed Z-up box with outward CCW winding."""
    verts = [
        [ox, oy, oz],
        [ox + sx, oy, oz],
        [ox + sx, oy + sy, oz],
        [ox, oy + sy, oz],
        [ox, oy, oz + sz],
        [ox + sx, oy, oz + sz],
        [ox + sx, oy + sy, oz + sz],
        [ox, oy + sy, oz + sz],
    ]
    tris = [
        # Bottom (-Z)
        [0, 2, 1],
        [0, 3, 2],
        # Top (+Z)
        [4, 5, 6],
        [4, 6, 7],
        # Front (-Y)
        [0, 1, 5],
        [0, 5, 4],
        # Back (+Y)
        [2, 3, 7],
        [2, 7, 6],
        # Left (-X)
        [3, 0, 4],
        [3, 4, 7],
        # Right (+X)
        [1, 2, 6],
        [1, 6, 5],
    ]
    return verts, tris


def make_part(
    part_id: str,
    name: str,
    color: str,
    color_name: str,
    ox: float = 0.0,
    oy: float = 0.0,
    oz: float = 0.0,
    sx: float = 10.0,
    sy: float = 10.0,
    sz: float = 10.0,
    triangle_colors: list[str] | None = None,
    connectors: list[dict] | None = None,
) -> dict:
    verts, tris = make_box(ox, oy, oz, sx, sy, sz)
    return {
        "part_id": part_id,
        "name": name,
        "group": "body",
        "color": color,
        "color_name": color_name,
        "vertices": verts,
        "triangles": tris,
        "triangle_colors": triangle_colors,
        "explode_dir": [0.0, 0.0, 0.0],
        "connectors": connectors or [],
        "volume_mm3": sx * sy * sz,
        "bbox_mm": [sx, sy, sz],
    }


def _parse_translation(transform_str: str) -> tuple[float, float, float]:
    vals = [float(x) for x in transform_str.split()]
    assert len(vals) == 12
    return vals[9], vals[10], vals[11]


class TestRepairAndCleanMesh(unittest.TestCase):
    def test_weld_drop_degenerate_and_flip_inverted_cube(self) -> None:
        verts, tris = make_box(0.0, 0.0, 0.0, 10.0, 20.0, 30.0)
        # Flip winding so signed volume is negative.
        inverted_tris = [[a, c, b] for a, b, c in tris]
        # Append duplicate coincident vertex (within 1e-4 mm) and unused vertex.
        dirty_verts = list(verts) + [
            [10.00001, 0.0, 0.0],  # duplicate of vertex 1
            [999.0, 999.0, 999.0],  # unused vertex
            [0.0, 0.0, 0.0],  # duplicate of vertex 0
        ]
        # Append repeated-index degenerate triangle and zero-area collinear triangle.
        dirty_tris = inverted_tris + [
            [0, 1, 8],  # collapses to [0, 1, 1] after weld
            [0, 10, 2],  # collapses to [0, 0, 2]
        ]

        clean_v, clean_t = repair_and_clean_mesh(dirty_verts, dirty_tris)
        self.assertEqual(len(clean_v), 8)
        self.assertEqual(len(clean_t), 12)
        # Ensure plain Python types.
        self.assertIs(type(clean_v[0][0]), float)
        self.assertIs(type(clean_t[0][0]), int)

        stats = validate_mesh_manifold(clean_v, clean_t)
        self.assertTrue(stats["is_watertight"])
        self.assertTrue(stats["is_orientable_manifold"])
        self.assertEqual(stats["boundary_edges"], 0)
        self.assertEqual(stats["non_manifold_edges"], 0)
        self.assertEqual(stats["degenerate_triangles"], 0)
        self.assertAlmostEqual(stats["signed_volume_mm3"], 6000.0, places=5)
        self.assertAlmostEqual(stats["surface_area_mm2"], 2200.0, places=5)
        self.assertAlmostEqual(stats["solid_weight_g"], 6.0 * 1.24, places=5)
        expected_eff_vol = estimate_fdm_effective_volume_mm3(6000.0, 2200.0, 10.0)
        self.assertAlmostEqual(stats["effective_volume_mm3"], expected_eff_vol, places=5)
        self.assertAlmostEqual(stats["estimated_weight_g"], (expected_eff_vol / 1000.0) * 1.24, places=5)

    def test_fdm_weight_estimate_2_walls_15_infill(self) -> None:
        # Thin 1.2 mm plate (<= 2 * 0.8 mm walls) prints 100% solid.
        thin_v, thin_t = make_box(0.0, 0.0, 0.0, 20.0, 20.0, 1.2)
        thin_stats = validate_mesh_manifold(thin_v, thin_t, nozzle_mm=0.4, outer_walls=2, infill_ratio=0.15)
        self.assertAlmostEqual(thin_stats["estimated_weight_g"], thin_stats["solid_weight_g"], places=5)

        # Large 100 mm cube matches exact shell + 15% core volume (~19% effective fill, well below flat 35%).
        big_v, big_t = make_box(0.0, 0.0, 0.0, 100.0, 100.0, 100.0)
        big_04 = validate_mesh_manifold(big_v, big_t, nozzle_mm=0.4, outer_walls=2, infill_ratio=0.15)
        exact_core = (100.0 - 2.0 * 0.8) ** 3
        exact_eff_mm3 = (100.0 ** 3 - exact_core) + 0.15 * exact_core
        self.assertAlmostEqual(big_04["effective_volume_mm3"], exact_eff_mm3, places=3)
        self.assertAlmostEqual(big_04["estimated_weight_g"], (exact_eff_mm3 / 1000.0) * 1.24, places=4)
        self.assertLess(big_04["estimated_weight_g"], big_04["solid_weight_g"] * 0.25)

        # Larger 0.8 mm nozzle creates thicker 2-wall shell -> higher estimated mass.
        big_08 = validate_mesh_manifold(big_v, big_t, nozzle_mm=0.8, outer_walls=2, infill_ratio=0.15)
        self.assertGreater(big_08["estimated_weight_g"], big_04["estimated_weight_g"])

    def test_empty_mesh_repair(self) -> None:
        v, t = repair_and_clean_mesh([], [])
        self.assertEqual(v, [])
        self.assertEqual(t, [])


class TestValidateMeshManifold(unittest.TestCase):
    def test_open_mesh_detection(self) -> None:
        verts, tris = make_box(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        # Remove top face (2 triangles) -> 4 boundary edges.
        open_tris = [tri for idx, tri in enumerate(tris) if idx not in (2, 3)]
        stats = validate_mesh_manifold(verts, open_tris)
        self.assertFalse(stats["is_watertight"])
        self.assertTrue(stats["is_orientable_manifold"])
        self.assertEqual(stats["boundary_edges"], 4)
        self.assertEqual(stats["non_manifold_edges"], 0)

    def test_non_manifold_three_face_edge(self) -> None:
        verts, tris = make_box(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        # Add an extra fin vertex and triangle sharing edge (0, 1).
        verts.append([5.0, -5.0, -5.0])
        tris.append([0, 1, 8])
        stats = validate_mesh_manifold(verts, tris)
        self.assertFalse(stats["is_watertight"])
        self.assertFalse(stats["is_orientable_manifold"])
        self.assertGreater(stats["non_manifold_edges"], 0)

    def test_inconsistent_winding_duplicate_half_edge(self) -> None:
        verts, tris = make_box(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        # Flip just one triangle -> creates duplicate directed half-edges.
        a, b, c = tris[0]
        tris[0] = [a, c, b]
        stats = validate_mesh_manifold(verts, tris)
        self.assertFalse(stats["is_watertight"])
        self.assertFalse(stats["is_orientable_manifold"])
        self.assertGreater(stats["non_manifold_edges"], 0)

    def test_degenerate_triangle_count(self) -> None:
        verts, tris = make_box(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        tris.append([0, 0, 1])
        stats = validate_mesh_manifold(verts, tris)
        self.assertEqual(stats["degenerate_triangles"], 1)


class TestExportAndVerify3MF(unittest.TestCase):
    def test_assembled_multicolor_round_trip(self) -> None:
        p1 = make_part("p1", "Base", "#00a8af", "Cyan", 0.0, 0.0, 5.0, 20.0, 20.0, 10.0)
        p2 = make_part("p2", "Cap", "#f59e0b", "Amber", 2.0, 2.0, 15.0, 16.0, 16.0, 8.0)

        data = export_3mf_bytes([p1, p2], mode="assembled", title="Robot <V1>", bed_size_mm=(220.0, 220.0))
        report = parse_and_verify_3mf(data)

        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["object_count"], 2)
        self.assertEqual(report["build_item_count"], 1)
        self.assertTrue(report["all_watertight"])
        self.assertEqual(report["colors"], ["#00A8AF", "#F59E0B"])
        self.assertEqual(report["errors"], [])

        # Verify centering transform and min_z == 0 in XML.
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            model_root = ET.fromstring(zf.read("3D/3dmodel.model"))
            ns = {"c": CORE_NS}
            item = model_root.find("c:build/c:item", ns)
            self.assertIsNotNone(item)
            tx, ty, tz = _parse_translation(item.attrib["transform"])
            # Assembly spans X:[0,20], Y:[0,20], Z:[5,23] -> center=(10,10), min_z=5
            self.assertAlmostEqual(tx, 100.0, places=5)
            self.assertAlmostEqual(ty, 100.0, places=5)
            self.assertAlmostEqual(tz, -5.0, places=5)

    def test_separated_mode_places_each_part_on_z_zero(self) -> None:
        p1 = make_part("p1", "Low", "#f00", "Red", 0.0, 0.0, 4.0, 10.0, 10.0, 10.0)
        p2 = make_part("p2", "High", "#00ff00ff", "Green", 20.0, 0.0, 12.0, 10.0, 10.0, 10.0)

        data = export_3mf_bytes([p1, p2], mode="separated", title="Sep", bed_size_mm=(200.0, 200.0))
        report = parse_and_verify_3mf(data)

        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["object_count"], 2)
        self.assertEqual(report["build_item_count"], 2)
        self.assertTrue(report["all_watertight"])
        self.assertEqual(report["colors"], ["#FF0000", "#00FF00"])

        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            model_root = ET.fromstring(zf.read("3D/3dmodel.model"))
            ns = {"c": CORE_NS}
            items = model_root.findall("c:build/c:item", ns)
            self.assertEqual(len(items), 2)
            # Overall X:[0,30] center=15 -> tx = 100-15 = 85; Y:[0,10] center=5 -> ty = 95
            tx1, ty1, tz1 = _parse_translation(items[0].attrib["transform"])
            tx2, ty2, tz2 = _parse_translation(items[1].attrib["transform"])
            self.assertAlmostEqual(tx1, 85.0, places=5)
            self.assertAlmostEqual(ty1, 95.0, places=5)
            self.assertAlmostEqual(tz1, -4.0, places=5)
            self.assertAlmostEqual(tx2, 85.0, places=5)
            self.assertAlmostEqual(ty2, 95.0, places=5)
            self.assertAlmostEqual(tz2, -12.0, places=5)

    def test_triangle_colors_preserved_after_repair(self) -> None:
        verts, tris = make_box(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        # Insert a degenerate triangle in the middle with a distinct color that should be dropped.
        dirty_tris = tris[:4] + [[0, 0, 1]] + tris[4:]
        tri_colors = ["#112233"] * 4 + ["#ABCDEF"] + ["#445566"] * 8

        part = {
            "part_id": "multi",
            "name": "MultiFace",
            "group": "body",
            "color": "#112233",
            "color_name": "Navy",
            "vertices": verts,
            "triangles": dirty_tris,
            "triangle_colors": tri_colors,
            "explode_dir": [0.0, 0.0, 0.0],
            "connectors": [],
            "volume_mm3": 1000.0,
            "bbox_mm": [10.0, 10.0, 10.0],
        }
        data = export_3mf_bytes([part], mode="assembled", title="TriColors")
        report = parse_and_verify_3mf(data)

        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["all_watertight"])
        # Dropped triangle's color (#ABCDEF) must NOT appear in basematerials.
        self.assertEqual(report["colors"], ["#112233", "#445566"])
        obj = report["objects"][0]
        self.assertTrue(obj["has_triangle_colors"])
        self.assertEqual(len(obj["triangle_colors"]), 12)
        self.assertEqual(obj["triangle_colors"][:4], ["#112233"] * 4)
        self.assertEqual(obj["triangle_colors"][4:], ["#445566"] * 8)

    def test_color_pack_zip_contents_and_packing(self) -> None:
        parts = [
            make_part(
                "r1", "Red Body", "#FF0000", "Red (#FF0000)", 0.0, 0.0, 5.0, 20.0, 20.0, 10.0,
                connectors=[{"type": "snap_peg", "role": "male", "axis": [0, 0, 1], "clearance_mm": 0.20}],
            ),
            make_part(
                "r2", "Red Arm", "#ff0000", "Red (#FF0000)", 0.0, 0.0, 2.0, 10.0, 15.0, 8.0,
                connectors=[{"type": "snap_peg", "role": "male", "axis": [1, 0, 0], "clearance_mm": 0.20}],
            ),
            make_part(
                "b1", "Blue Hat", "#0000FF", "Blue (#0000FF)", 5.0, 5.0, 15.0, 18.0, 18.0, 6.0,
                connectors=[{"type": "snap_peg", "role": "female", "axis": [0, 0, -1], "clearance_mm": 0.25}],
            ),
        ]

        pack_bytes = export_color_pack_zip(parts, title="Buddy", bed_size_mm=(220.0, 220.0))
        with zipfile.ZipFile(io.BytesIO(pack_bytes), "r") as zf:
            names = zf.namelist()
            self.assertIn("ASSEMBLY_GUIDE.txt", names)
            self.assertIn("manifest.json", names)
            self.assertIn("01_blue.3mf", names)
            self.assertIn("02_red.3mf", names)

            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertEqual(manifest["total_colors"], 2)
            self.assertEqual(manifest["total_parts"], 3)
            self.assertEqual(manifest["connector_clearances_mm"], [0.2, 0.25])

            guide = zf.read("ASSEMBLY_GUIDE.txt").decode("utf-8")
            self.assertIn("FILAMENT SWAP", guide)
            self.assertIn("01_blue.3mf", guide)
            self.assertIn("02_red.3mf", guide)
            self.assertIn("0.20 mm", guide)
            self.assertIn("0.25 mm", guide)

            # Verify every .3mf in the pack is valid & watertight.
            for fname in ("01_blue.3mf", "02_red.3mf"):
                sub_data = zf.read(fname)
                sub_report = parse_and_verify_3mf(sub_data)
                self.assertTrue(sub_report["valid"], sub_report["errors"])
                self.assertTrue(sub_report["all_watertight"])

            # Verify the 2 red parts do NOT overlap in XY after re-packing.
            red_report = parse_and_verify_3mf(zf.read("02_red.3mf"))
            self.assertEqual(red_report["object_count"], 2)
            b0 = red_report["objects"][0]["validation"]["bbox_mm"]
            b1 = red_report["objects"][1]["validation"]["bbox_mm"]
            self.assertAlmostEqual(b0["min"][2], 0.0, places=5)
            self.assertAlmostEqual(b1["min"][2], 0.0, places=5)
            overlap_x = min(b0["max"][0], b1["max"][0]) > max(b0["min"][0], b1["min"][0])
            overlap_y = min(b0["max"][1], b1["max"][1]) > max(b0["min"][1], b1["min"][1])
            self.assertFalse(overlap_x and overlap_y)

    def test_invalid_inputs_and_malformed_3mf(self) -> None:
        with self.assertRaises(ValueError):
            export_3mf_bytes([])
        with self.assertRaises(ValueError):
            export_color_pack_zip([])
        with self.assertRaises(ValueError):
            export_3mf_bytes([make_part("p1", "Box", "#ZZZZZZ", "Bad")], mode="assembled")
        with self.assertRaises(ValueError):
            export_3mf_bytes([make_part("p1", "Box", "#FFFFFF", "White")], mode="unknown")
        with self.assertRaises(ValueError):
            bad_part = make_part("p1", "Box", "#FFFFFF", "White", triangle_colors=["#FFFFFF"])
            export_3mf_bytes([bad_part])

        self.assertFalse(parse_and_verify_3mf(b"")["valid"])
        self.assertFalse(parse_and_verify_3mf(b"not a zip")["valid"])

        # Missing required entries inside a valid zip.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("dummy.txt", b"hello")
        bad_report = parse_and_verify_3mf(buf.getvalue())
        self.assertFalse(bad_report["valid"])
        self.assertGreaterEqual(len(bad_report["errors"]), 3)


class TestFDMDFMAndSTL(unittest.TestCase):
    def test_material_profiles_defined(self) -> None:
        self.assertEqual(set(FDM_MATERIAL_PROFILES.keys()), {"PLA", "PETG", "ABS", "ASA", "TPU"})
        self.assertAlmostEqual(FDM_MATERIAL_PROFILES["PLA"]["density_g_cm3"], 1.24)
        self.assertAlmostEqual(FDM_MATERIAL_PROFILES["PETG"]["recommended_clearance_mm"], 0.23)
        self.assertAlmostEqual(FDM_MATERIAL_PROFILES["ABS"]["max_overhang_deg"], 42.0)
        self.assertAlmostEqual(FDM_MATERIAL_PROFILES["ASA"]["density_g_cm3"], 1.07)
        self.assertAlmostEqual(FDM_MATERIAL_PROFILES["TPU"]["recommended_clearance_mm"], 0.14)

    def test_dfm_support_free_cube(self) -> None:
        cube = make_part("c1", "Cube", "#00A8AF", "Cyan", 0.0, 0.0, 0.0, 20.0, 20.0, 20.0)
        dfm = analyze_fdm_dfm([cube], nozzle_mm=0.4, layer_height_mm=0.2, material="PLA")
        self.assertEqual(dfm["material"], "PLA")
        self.assertAlmostEqual(dfm["min_wall_target_mm"], 1.20)
        self.assertEqual(dfm["total_parts"], 1)
        self.assertEqual(dfm["support_free_parts"], 1)
        self.assertAlmostEqual(dfm["support_free_pct"], 100.0)
        self.assertEqual(dfm["overhang_warning_count"], 0)
        self.assertEqual(dfm["thin_feature_count"], 0)
        self.assertEqual(dfm["brim_recommended_count"], 0)
        self.assertAlmostEqual(dfm["min_bed_contact_mm2"], 400.0, places=3)
        self.assertEqual(dfm["dfm_status"], "pass")
        self.assertEqual(dfm["warnings"], [])

    def test_dfm_detects_severe_t_overhang(self) -> None:
        # Stem sitting on Z=0 plus wide overhanging cap at Z=10..15 -> huge downward overhang.
        stem_v, stem_t = make_box(-2.0, -2.0, 0.0, 4.0, 4.0, 10.0)
        cap_v, cap_t = make_box(-10.0, -10.0, 10.0, 20.0, 20.0, 5.0)
        offset = len(stem_v)
        t_verts = stem_v + cap_v
        t_tris = stem_t + [[a + offset, b + offset, c + offset] for a, b, c in cap_t]
        t_part = {
            "part_id": "t1",
            "name": "T-Overhang",
            "vertices": t_verts,
            "triangles": t_tris,
        }
        dfm = analyze_fdm_dfm([t_part], nozzle_mm=0.4, layer_height_mm=0.2, material="petg")
        self.assertEqual(dfm["material"], "PETG")
        self.assertAlmostEqual(dfm["density_g_cm3"], 1.27)
        self.assertAlmostEqual(dfm["recommended_clearance_mm"], 0.23)
        self.assertAlmostEqual(dfm["max_overhang_limit_deg"], 40.0)
        self.assertEqual(dfm["support_free_parts"], 0)
        self.assertAlmostEqual(dfm["support_free_pct"], 0.0)
        self.assertEqual(dfm["overhang_warning_count"], 1)
        self.assertEqual(dfm["dfm_status"], "warning")
        self.assertGreater(dfm["max_overhang_pct"], 5.0)
        self.assertTrue(any("overhang" in w.lower() for w in dfm["warnings"]))

    def test_dfm_thin_wall_and_brim_advisory(self) -> None:
        # Thin tall fin: 0.8 mm wide (< 1.20 mm for 0.4 mm nozzle), bed contact 8 mm^2 (< 12),
        # volume = 0.8 * 10 * 15 = 120 mm^3 (> 80).
        fin = make_part("f1", "ThinFin", "#FFFFFF", "White", 0.0, 0.0, 0.0, 0.8, 10.0, 15.0)
        dfm = analyze_fdm_dfm([fin], nozzle_mm=0.4, layer_height_mm=0.2, material="ABS")
        self.assertEqual(dfm["material"], "ABS")
        self.assertEqual(dfm["thin_feature_count"], 1)
        self.assertEqual(dfm["brim_recommended_count"], 1)
        self.assertEqual(dfm["overhang_warning_count"], 0)
        self.assertEqual(dfm["dfm_status"], "advisory")
        self.assertTrue(any("thin feature" in w.lower() for w in dfm["warnings"]))
        self.assertTrue(any("brim" in w.lower() for w in dfm["warnings"]))

    def test_dfm_clamping_and_material_fallback(self) -> None:
        cube = make_part("c1", "Cube", "#FFFFFF", "White", 0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        dfm = analyze_fdm_dfm([cube], nozzle_mm=5.0, layer_height_mm=0.01, material="UNKNOWN")
        self.assertEqual(dfm["material"], "PLA")
        self.assertAlmostEqual(dfm["nozzle_mm"], 1.2)
        self.assertAlmostEqual(dfm["layer_height_mm"], 0.05)
        self.assertAlmostEqual(dfm["min_wall_target_mm"], 3.6)

    def test_export_stl_bytes_binary_layout_normals_and_z_zero(self) -> None:
        p1 = make_part("p1", "Box1", "#FF0000", "Red", 0.0, 0.0, 5.0, 10.0, 10.0, 10.0)
        p2 = make_part("p2", "Box2", "#00FF00", "Green", 20.0, 0.0, 9.0, 8.0, 8.0, 8.0)
        # Flip p2 winding so repair_and_clean_mesh flips it outward before STL packing.
        p2["triangles"] = [[a, c, b] for a, b, c in p2["triangles"]]

        stl = export_stl_bytes([p1, p2], title="Test Assembly")
        expected_tris = 24
        self.assertEqual(len(stl), 84 + 50 * expected_tris)

        header = stl[:80]
        self.assertIn(b"Test Assembly", header)
        (n_tris,) = struct.unpack_from("<I", stl, 80)
        self.assertEqual(n_tris, expected_tris)

        min_z = float("inf")
        signed_vol = 0.0
        for i in range(n_tris):
            vals = struct.unpack_from("<12fH", stl, 84 + i * 50)
            nx, ny, nz = vals[0], vals[1], vals[2]
            v0, v1, v2 = vals[3:6], vals[6:9], vals[9:12]
            attr = vals[12]
            self.assertEqual(attr, 0)
            # Unit normal length check.
            n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
            self.assertAlmostEqual(n_len, 1.0, places=5)
            # Normal agrees with triangle winding cross product.
            e1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
            e2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
            cx = e1[1] * e2[2] - e1[2] * e2[1]
            cy = e1[2] * e2[0] - e1[0] * e2[2]
            cz = e1[0] * e2[1] - e1[1] * e2[0]
            self.assertGreater(nx * cx + ny * cy + nz * cz, 0.0)
            min_z = min(min_z, v0[2], v1[2], v2[2])
            signed_vol += (
                v0[0] * (v1[1] * v2[2] - v1[2] * v2[1])
                + v0[1] * (v1[2] * v2[0] - v1[0] * v2[2])
                + v0[2] * (v1[0] * v2[1] - v1[1] * v2[0])
            ) / 6.0

        self.assertAlmostEqual(min_z, 0.0, places=5)
        self.assertAlmostEqual(signed_vol, 1000.0 + 512.0, places=2)

    def test_export_stl_bytes_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            export_stl_bytes([])


if __name__ == "__main__":
    unittest.main()
