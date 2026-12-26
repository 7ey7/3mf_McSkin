"""Unit tests for backend.minecraft_skin."""

from __future__ import annotations

import base64
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.minecraft_skin import (
    MinecraftSkinFetchError,
    build_minecraft_3mf_project,
    fetch_minecraft_skin_by_username,
    get_preset_skins,
    parse_skin_image,
    quantize_skin_palette,
    voxelize_minecraft_character,
)


def _encode_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8), mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _make_legacy_64x32_skin() -> bytes:
    """Create a synthetic 64x32 legacy skin with asymmetric right leg/arm markers."""
    arr = np.zeros((32, 64, 4), dtype=np.uint8)
    # Head base (0,0) 8x8x8
    arr[0:16, 0:32] = [217, 160, 102, 255]
    # Torso base (16,16) 8x4x12
    arr[16:32, 16:40] = [0, 168, 175, 255]
    # Right Leg (0,16) 4x4x12 — distinct markers on Right (-X) and Left (+X) faces
    arr[16:20, 4:8] = [10, 200, 10, 255]  # Top
    arr[16:20, 8:12] = [10, 100, 10, 255]  # Bottom
    arr[20:32, 0:4] = [255, 0, 0, 255]  # Right face (outer red)
    arr[20:32, 4:8] = [0, 0, 255, 255]  # Front face
    arr[20:32, 4, :] = [255, 255, 0, 255]  # Front left-edge yellow stripe (col 4)
    arr[20:32, 8:12] = [0, 255, 255, 255]  # Left face (inner cyan)
    arr[20:32, 12:16] = [128, 0, 128, 255]  # Back face
    # Right Arm (40,16) 4x4x12 — distinct markers
    arr[16:20, 44:48] = [200, 100, 50, 255]  # Top
    arr[16:20, 48:52] = [150, 75, 25, 255]  # Bottom
    arr[20:32, 40:44] = [220, 20, 60, 255]  # Right face (crimson)
    arr[20:32, 44:48] = [30, 144, 255, 255]  # Front face
    arr[20:32, 48:52] = [50, 205, 50, 255]  # Left face (lime)
    arr[20:32, 52:56] = [255, 165, 0, 255]  # Back face
    return _encode_png(arr)


def _check_manifold_quick(vertices: list[list[float]], triangles: list[list[int]]) -> tuple[int, int, float]:
    """Quick local validator returning (boundary_edges, non_manifold_edges, signed_volume)."""
    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], int] = {}
    vol6 = 0.0
    for i0, i1, i2 in triangles:
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            directed[(u, v)] = directed.get((u, v), 0) + 1
            key = (u, v) if u < v else (v, u)
            undirected[key] = undirected.get(key, 0) + 1
        x0, y0, z0 = vertices[i0]
        x1, y1, z1 = vertices[i1]
        x2, y2, z2 = vertices[i2]
        vol6 += (
            x0 * (y1 * z2 - z1 * y2)
            + y0 * (z1 * x2 - x1 * z2)
            + z0 * (x1 * y2 - y1 * x2)
        )
    boundary = sum(1 for c in undirected.values() if c == 1)
    non_manifold = sum(1 for c in undirected.values() if c > 2) + sum(1 for c in directed.values() if c > 1)
    return boundary, non_manifold, vol6 / 6.0


def _voxel_cad_available() -> bool:
    try:
        from backend import voxel_cad  # noqa: F401
        return True
    except ImportError:
        return False


class TestMinecraftSkinPresets(unittest.TestCase):
    def test_all_five_presets_valid(self) -> None:
        presets = get_preset_skins()
        self.assertEqual(len(presets), 5)
        ids = {p["id"] for p in presets}
        self.assertEqual(
            ids,
            {
                "classic_adventurer",
                "slim_explorer",
                "royal_knight",
                "pixel_creeper_hoodie",
                "cyber_bot",
            },
        )
        for p in presets:
            for key in ("id", "name", "description", "slim_arms", "suggested_colors", "data_url", "png_base64"):
                self.assertIn(key, p)
            self.assertTrue(p["data_url"].startswith("data:image/png;base64,"))
            raw = base64.b64decode(p["png_base64"])
            parsed = parse_skin_image(raw)
            self.assertEqual(parsed["width"], 64)
            self.assertEqual(parsed["height"], 64)
            self.assertFalse(parsed["is_legacy"])
            self.assertEqual(parsed["slim_arms"], p["slim_arms"], f"Mismatch slim_arms on preset {p['id']}")
            self.assertEqual(parsed["rgba"].shape, (64, 64, 4))


class TestParseSkinImage(unittest.TestCase):
    def test_legacy_64x32_auto_conversion_and_mirroring(self) -> None:
        raw = _make_legacy_64x32_skin()
        parsed = parse_skin_image(raw)
        self.assertTrue(parsed["is_legacy"])
        self.assertFalse(parsed["slim_arms"])
        self.assertEqual(parsed["width"], 64)
        self.assertEqual(parsed["height"], 32)
        rgba = parsed["rgba"]
        self.assertEqual(rgba.shape, (64, 64, 4))

        # Left Leg (16,48): Right face (cols 16..19) must come from Right Leg Left face (cyan)
        np.testing.assert_array_equal(rgba[20 + 32, 16:20, :3], np.full((4, 3), [0, 255, 255], dtype=np.uint8))
        # Left Leg Left face (cols 24..27) must come from Right Leg Right face (red)
        np.testing.assert_array_equal(rgba[20 + 32, 24:28, :3], np.full((4, 3), [255, 0, 0], dtype=np.uint8))
        # Front face stripe mirrored: col 4 (0th col of front) -> col 23 (3rd col of front at 20..23)
        np.testing.assert_array_equal(rgba[52, 23, :3], np.array([255, 255, 0], dtype=np.uint8))

        # Left Arm (32,48): Right face (32..35) from Right Arm Left face (lime)
        np.testing.assert_array_equal(rgba[52, 32:36, :3], np.full((4, 3), [50, 205, 50], dtype=np.uint8))
        # Left Arm Left face (40..43) from Right Arm Right face (crimson)
        np.testing.assert_array_equal(rgba[52, 40:44, :3], np.full((4, 3), [220, 20, 60], dtype=np.uint8))

        # Unused legacy region (0,32) must remain transparent
        self.assertEqual(int(np.max(rgba[32:48, 0:64, 3])), 0)

    def test_128x128_nearest_downsampling(self) -> None:
        presets = get_preset_skins()
        base_bytes = base64.b64decode(presets[0]["png_base64"])
        img64 = Image.open(io.BytesIO(base_bytes)).convert("RGBA")
        img128 = img64.resize((128, 128), Image.NEAREST)
        buf = io.BytesIO()
        img128.save(buf, format="PNG")
        parsed = parse_skin_image(buf.getvalue())
        self.assertEqual(parsed["width"], 128)
        self.assertEqual(parsed["height"], 128)
        self.assertFalse(parsed["is_legacy"])
        self.assertEqual(parsed["rgba"].shape, (64, 64, 4))
        np.testing.assert_array_equal(parsed["rgba"], np.array(img64, dtype=np.uint8))

    def test_slim_arms_auto_detection(self) -> None:
        presets = {p["id"]: p for p in get_preset_skins()}
        classic = parse_skin_image(base64.b64decode(presets["classic_adventurer"]["png_base64"]))
        slim = parse_skin_image(base64.b64decode(presets["slim_explorer"]["png_base64"]))
        self.assertFalse(classic["slim_arms"])
        self.assertTrue(slim["slim_arms"])

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_skin_image(b"")
        with self.assertRaises(ValueError):
            parse_skin_image(b"not-a-png")
        tiny = np.zeros((16, 16, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            parse_skin_image(_encode_png(tiny))


class TestQuantizeSkinPalette(unittest.TestCase):
    def test_quantize_max_colors_and_exact_mode(self) -> None:
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        colors = [
            (220, 40, 40),
            (215, 45, 42),
            (20, 170, 180),
            (25, 165, 175),
            (217, 160, 102),
            (74, 46, 25),
            (59, 53, 136),
            (240, 240, 245),
        ]
        for idx, c in enumerate(colors):
            arr[idx * 4 : idx * 4 + 4, 0:8, :3] = c
            arr[idx * 4 : idx * 4 + 4, 0:8, 3] = 255

        exact = quantize_skin_palette(arr, max_colors=None)
        self.assertEqual(len(exact["palette"]), 8)

        q4 = quantize_skin_palette(arr, max_colors=4)
        self.assertEqual(len(q4["palette"]), 4)
        total_px = sum(p["pixel_count"] for p in q4["palette"])
        self.assertEqual(total_px, 8 * 4 * 8)
        # Ensure deterministic repeated runs
        q4_b = quantize_skin_palette(arr, max_colors=4)
        np.testing.assert_array_equal(q4["rgba"], q4_b["rgba"])
        self.assertEqual(q4["palette"], q4_b["palette"])

    def test_custom_merges_case_insensitive_and_chained(self) -> None:
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[0:4, 0:4] = [255, 0, 0, 255]  # #FF0000
        arr[0:4, 4:8] = [0, 255, 0, 255]  # #00FF00
        arr[0:4, 8:12] = [0, 0, 255, 255]  # #0000FF

        res = quantize_skin_palette(
            arr,
            max_colors=0,
            custom_merges={"#ff0000": "#00ff00", "#00FF00": "#0000ff"},
        )
        self.assertEqual(len(res["palette"]), 1)
        self.assertEqual(res["palette"][0]["color"], "#0000FF")
        self.assertEqual(res["palette"][0]["pixel_count"], 48)
        self.assertIn("(#0000FF)", res["palette"][0]["color_name"])

    def test_7ey7_hue_protected_accents_and_shading_consolidation(self) -> None:
        arr = np.zeros((64, 64, 4), dtype=np.uint8)

        # 30 orange hoodie shades across head/torso/arms (>1000 px)
        oranges = []
        for i in range(30):
            t = i / 29.0
            r = 255
            g = int(round(0x4D + (0x7A - 0x4D) * t))
            b = int(round(0x00 + (0x14 - 0x00) * t))
            oranges.append((r, g, b, 255))

        # Fill torso (16,16), arms (40,16) & (32,48), head (0,0) with >1000 orange shaded px
        orange_coords = []
        for y in range(16, 32):
            for x in range(16, 40):
                orange_coords.append((y, x))
        for y in range(20, 32):
            for x in range(40, 56):
                orange_coords.append((y, x))
        for y in range(52, 64):
            for x in range(32, 48):
                orange_coords.append((y, x))
        for y in range(0, 16):
            for x in range(0, 32):
                orange_coords.append((y, x))
        for idx, (y, x) in enumerate(orange_coords):
            arr[y, x] = oranges[idx % len(oranges)]

        # 2 forest greens (~400 px) on legs (0,16) & (16,48)
        greens = [(0x52, 0x7A, 0x50, 255), (0x5A, 0x84, 0x57, 255)]
        green_idx = 0
        for y in range(20, 32):
            for x in range(0, 16):
                arr[y, x] = greens[green_idx % 2]
                green_idx += 1
        for y in range(52, 64):
            for x in range(16, 32):
                arr[y, x] = greens[green_idx % 2]
                green_idx += 1

        # 5 blacks (~280 px) on torso/head trim
        blacks = [(v, v, v, 255) for v in (0x00, 0x09, 0x12, 0x1B, 0x25)]
        b_idx = 0
        for y in range(16, 20):
            for x in range(20, 36):
                arr[y, x] = blacks[b_idx % len(blacks)]
                b_idx += 1
        for y in range(8, 16):
            for x in range(0, 16):
                arr[y, x] = blacks[b_idx % len(blacks)]
                b_idx += 1
        for y in range(8, 14):
            for x in range(24, 40):
                arr[y, x] = blacks[b_idx % len(blacks)]
                b_idx += 1

        # 6 whites (~280 px) on torso lower/back & arm tops
        whites = [(v, v, v, 255) for v in (0xD8, 0xE0, 0xE8, 0xEF, 0xF7, 0xFF)]
        w_idx = 0
        for y in range(24, 32):
            for x in range(16, 40):
                arr[y, x] = whites[w_idx % len(whites)]
                w_idx += 1
        for y in range(16, 20):
            for x in range(44, 52):
                arr[y, x] = whites[w_idx % len(whites)]
                w_idx += 1
        for y in range(48, 52):
            for x in range(36, 44):
                arr[y, x] = whites[w_idx % len(whites)]
                w_idx += 1

        # Critical small accents:
        # 16 px #FF0000 red armband on right arm
        arr[23, 40:56] = [0xFF, 0x00, 0x00, 255]
        # 16 px #FFCD00 yellow armband on right arm
        arr[24, 40:56] = [0xFF, 0xCD, 0x00, 255]
        # 10 px #B88563 mouth on hat front (40..47, 8..15)
        arr[12, 41:46] = [0xB8, 0x85, 0x63, 255]
        arr[13, 41:46] = [0xB8, 0x85, 0x63, 255]
        # 2 px #211D99 royal blue on legs
        arr[25, 4:6] = [0x21, 0x1D, 0x99, 255]

        # Unused margin noise pixel (should be ignored by uv_only=True)
        arr[0, 0] = [0x00, 0xFF, 0xFF, 255]
        arr[0, 1] = [0xFF, 0x00, 0xFF, 255]

        # Check direct quantization at max_colors=8, color_tolerance=25.0
        q8 = quantize_skin_palette(arr, max_colors=8, color_tolerance=25.0, uv_only=True, slim_arms=False)
        pal_hex = {p["color"] for p in q8["palette"]}
        self.assertEqual(len(q8["palette"]), 8)
        # Add subtle charcoal drawstring noise near black
        arr[20, 23] = [0x2B, 0x2B, 0x2B, 255]
        arr[21, 23] = [0x33, 0x33, 0x33, 255]
        arr[22, 23] = [0x38, 0x38, 0x38, 255]

        # Check all 30 orange shades merge into 1 orange across tolerances 20..40
        for tol in (20.0, 25.0, 32.0, 40.0):
            qt = quantize_skin_palette(arr, max_colors=8, color_tolerance=tol, uv_only=True, slim_arms=False)
            t_hex = {p["color"] for p in qt["palette"]}
            for accent in ("#FF0000", "#FFCD00", "#B88563", "#211D99"):
                self.assertIn(accent, t_hex, f"Accent {accent} lost at tol={tol} in {sorted(t_hex)}")
            self.assertNotIn("#00FFFF", t_hex)
            self.assertNotIn("#FF00FF", t_hex)
            t_oranges = [
                hx for hx in t_hex
                if int(hx[1:3], 16) >= 240 and 0x45 <= int(hx[3:5], 16) <= 0x85 and int(hx[5:7], 16) <= 0x20
            ]
            self.assertEqual(len(t_oranges), 1, f"Expected 1 orange at tol={tol}, got {t_oranges} in {sorted(t_hex)}")

        # Check via default build_minecraft_3mf_project options (max_colors=12, color_tolerance=32.0)
        if _voxel_cad_available():
            proj = build_minecraft_3mf_project(
                skin_bytes=_encode_png(arr),
                options={"separate_by_color": False, "articulated_limbs": False},
            )
            self.assertEqual(proj["skin_info"]["max_colors"], 12)
            self.assertEqual(proj["skin_info"]["color_tolerance"], 32.0)
            p_hex = {p["color"] for p in proj["palette"]}
            for accent in ("#FF0000", "#FFCD00", "#B88563", "#211D99"):
                self.assertIn(accent, p_hex, f"Accent {accent} lost under default project opts: {sorted(p_hex)}")
            p_oranges = [
                hx for hx in p_hex
                if int(hx[1:3], 16) >= 240 and 0x45 <= int(hx[3:5], 16) <= 0x85 and int(hx[5:7], 16) <= 0x20
            ]
            self.assertEqual(len(p_oranges), 1, f"Expected 1 orange shade in default project, got {p_oranges}")
            # Charcoal drawstring noise should consolidate into the single dark/black cluster
            dark_reps = [
                hx for hx in p_hex
                if int(hx[1:3], 16) <= 0x40 and int(hx[3:5], 16) <= 0x40 and int(hx[5:7], 16) <= 0x40
            ]
            self.assertEqual(len(dark_reps), 1, f"Expected black+charcoal merged into 1 cluster, got {dark_reps}")


class TestVoxelizeMinecraftCharacter(unittest.TestCase):
    def test_solid_box_dimensions_and_2nd_layer_bevels(self) -> None:
        # Build a skin with solid base head & orthogonal Front+Right+Top 2nd-layer pixels on head edge
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[0:16, 0:32] = [217, 160, 102, 255]  # Head base
        arr[16:32, 0:64] = [0, 168, 175, 255]  # Torso/right leg/right arm
        arr[48:64, 0:64] = [59, 53, 136, 255]  # Left leg/left arm

        # Front outer layer top-left pixel (x=40, y=8) -> base voxel (-4, -4, 31), normal (0, -1, 0)
        arr[8, 40] = [255, 0, 0, 255]
        # Right outer layer top-right pixel (x=39, y=8) -> base voxel (-4, -4, 31), normal (-1, 0, 0)
        arr[8, 39] = [0, 255, 0, 255]
        # Top outer layer front-left pixel (x=40, y=7) -> base voxel (-4, -4, 31), normal (0, 0, 1)
        arr[7, 40] = [0, 0, 255, 255]

        res = voxelize_minecraft_character(arr, slim_arms=False, include_outer_layer=True)
        head = res["parts_voxels"]["Head"]
        # Base voxels present
        self.assertIn((-4, -4, 31), head)
        # Direct outer layer voxels
        self.assertIn((-4, -5, 31), head)
        self.assertIn((-5, -4, 31), head)
        self.assertIn((-4, -4, 32), head)
        # Edge bevels filling diagonal gaps
        self.assertIn((-5, -5, 31), head)
        self.assertIn((-4, -5, 32), head)
        self.assertIn((-5, -4, 32), head)
        # 3-way corner bevel
        self.assertIn((-5, -5, 32), head)

        # Base without outer layer has exact 8x8x8 = 512 solid head voxels & 4x4x12 = 192 arm voxels
        base_only = voxelize_minecraft_character(arr, slim_arms=False, include_outer_layer=False)
        self.assertEqual(len(base_only["parts_voxels"]["Head"]), 8 * 8 * 8)
        self.assertEqual(len(base_only["parts_voxels"]["Torso"]), 8 * 4 * 12)
        self.assertEqual(len(base_only["parts_voxels"]["Right_Arm"]), 4 * 4 * 12)
        self.assertEqual(len(base_only["parts_voxels"]["Left_Arm"]), 4 * 4 * 12)
        self.assertEqual(len(base_only["parts_voxels"]["Right_Leg"]), 4 * 4 * 12)
        self.assertEqual(len(base_only["parts_voxels"]["Left_Leg"]), 4 * 4 * 12)

        # Slim arms are 3x4x12 = 144 voxels each
        slim = voxelize_minecraft_character(arr, slim_arms=True, include_outer_layer=False)
        self.assertEqual(len(slim["parts_voxels"]["Right_Arm"]), 3 * 4 * 12)
        self.assertEqual(len(slim["parts_voxels"]["Left_Arm"]), 3 * 4 * 12)

    def test_uv_front_and_side_orientation(self) -> None:
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        # Head base all gray
        arr[0:16, 0:32] = [180, 180, 180, 255]
        # Mark viewer-left eye on front face (u=1 -> x=9, v=4 -> y=12) red
        arr[12, 9] = [255, 0, 0, 255]
        # Mark viewer-right eye on front face (u=6 -> x=14, v=4 -> y=12) blue
        arr[12, 14] = [0, 0, 255, 255]
        # Character's Right (-X) face marker (u=2 -> x=2, v=4 -> y=12) green
        arr[12, 2] = [0, 255, 0, 255]
        # Character's Left (+X) face marker (u=2 -> x=18, v=4 -> y=12) yellow
        arr[12, 18] = [255, 255, 0, 255]

        res = voxelize_minecraft_character(arr, include_outer_layer=False)
        head = res["parts_voxels"]["Head"]
        # Front is Y = -4, top is Z = 31 (so v=4 -> z=27)
        self.assertEqual(head[(-3, -4, 27)], "#FF0000")  # u=1 -> x=-4+1=-3
        self.assertEqual(head[(2, -4, 27)], "#0000FF")   # u=6 -> x=-4+6=2
        # Right face is X = -4, u=2 -> y = -4 + 7 - 2 = 1
        self.assertEqual(head[(-4, 1, 27)], "#00FF00")
        # Left face is X = +3, u=2 -> y = -4 + 2 = -2
        self.assertEqual(head[(3, -2, 27)], "#FFFF00")


@unittest.skipUnless(_voxel_cad_available(), "backend.voxel_cad not yet created")
class TestBuildMinecraft3mfProject(unittest.TestCase):
    def test_project_schema_articulated_and_merged(self) -> None:
        for articulated in (True, False):
            proj = build_minecraft_3mf_project(
                preset_id="classic_adventurer",
                options={
                    "voxel_size_mm": 2.5,
                    "max_colors": 6,
                    "include_outer_layer": True,
                    "separate_by_color": True,
                    "articulated_limbs": articulated,
                    "clearance_mm": 0.20,
                    "connector_type": "auto",
                },
            )
            for key in (
                "title",
                "skin_info",
                "assembled_parts",
                "print_bed_parts",
                "palette",
                "connectors_summary",
                "skin_png_base64",
            ):
                self.assertIn(key, proj)
            self.assertGreater(len(proj["assembled_parts"]), 0)
            self.assertEqual(len(proj["assembled_parts"]), len(proj["print_bed_parts"]))
            self.assertGreater(len(proj["palette"]), 0)
            self.assertTrue(proj["skin_png_base64"])

            for part in proj["assembled_parts"]:
                b, nm, vol = _check_manifold_quick(part["vertices"], part["triangles"])
                self.assertEqual(b, 0, f"Boundary edges on {part['part_id']}")
                self.assertEqual(nm, 0, f"Non-manifold edges on {part['part_id']}")
                self.assertGreater(vol, 0.0, f"Non-positive volume on {part['part_id']}")
                self.assertTrue(part["color"].startswith("#") and len(part["color"]) == 7)
                self.assertEqual(len(part["explode_dir"]), 3)
                self.assertEqual(len(part["bbox_mm"]), 3)

            # Print bed parts must sit on Z = 0
            for part in proj["print_bed_parts"]:
                min_z = min(v[2] for v in part["vertices"])
                self.assertAlmostEqual(min_z, 0.0, places=3, msg=f"{part['part_id']} not on Z=0")

    def test_outer_layer_scale_flat_relief(self) -> None:
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[0:16, 0:32] = [217, 160, 102, 255]  # Head base
        arr[16:32, 0:64] = [0, 168, 175, 255]  # Torso/right leg/right arm
        arr[48:64, 0:64] = [59, 53, 136, 255]  # Left leg/left arm
        # Front hat pixel (40..47, 8..15) and Back hat pixel (56..63, 8..15)
        arr[10, 43] = [255, 0, 0, 255]
        arr[10, 59] = [0, 0, 255, 255]
        # Top hat pixel (40..47, 0..7)
        arr[3, 43] = [0, 255, 0, 255]
        # Front torso jacket pixel (20..27, 36..47)
        arr[40, 23] = [255, 205, 0, 255]
        skin_png = _encode_png(arr)

        s = 2.5
        expected_head_depth = (8.0 + 2.0 * 0.40) * s  # 22.0 mm (vs 25.0 mm at 1.0x)
        expected_total_height = (32.0 + 0.40) * s  # 81.0 mm (vs 82.5 mm at 1.0x)

        for articulated in (True, False):
            for sep in (True, False):
                proj = build_minecraft_3mf_project(
                    skin_bytes=skin_png,
                    options={
                        "voxel_size_mm": s,
                        "include_outer_layer": True,
                        "separate_by_color": sep,
                        "articulated_limbs": articulated,
                        "max_colors": 0,
                        "color_tolerance": 0.0,
                    },
                )
                self.assertAlmostEqual(proj["skin_info"]["outer_layer_scale"], 0.40, places=3)
                all_y = [v[1] for p in proj["assembled_parts"] for v in p["vertices"]]
                all_z = [v[2] for p in proj["assembled_parts"] for v in p["vertices"]]
                self.assertAlmostEqual(max(all_y) - min(all_y), expected_head_depth, places=3)
                self.assertAlmostEqual(max(all_z) - min(all_z), expected_total_height, places=3)
                for part in proj["assembled_parts"]:
                    b, nm, vol = _check_manifold_quick(part["vertices"], part["triangles"])
                    self.assertEqual(b, 0, f"Boundary edges on {part['part_id']} (art={articulated}, sep={sep})")
                    self.assertEqual(nm, 0, f"Non-manifold edges on {part['part_id']} (art={articulated}, sep={sep})")
                    self.assertGreater(vol, 0.0, f"Non-positive volume on {part['part_id']}")


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _make_mojang_session_json(
    uuid_hex: str,
    name: str,
    skin_url: str | None,
    model: str | None = None,
) -> bytes:
    textures: dict[str, object] = {}
    if skin_url is not None:
        skin_obj: dict[str, object] = {"url": skin_url}
        if model is not None:
            skin_obj["metadata"] = {"model": model}
        textures["SKIN"] = skin_obj
    prop_payload = base64.b64encode(json.dumps({"textures": textures}).encode("utf-8")).decode("ascii")
    props = [{"name": "textures", "value": prop_payload}] if textures else []
    return json.dumps({"id": uuid_hex, "name": name, "properties": props}).encode("utf-8")


class TestFetchMinecraftSkinByUsername(unittest.TestCase):
    def _classic_bytes(self) -> bytes:
        return base64.b64decode(get_preset_skins()[0]["png_base64"])

    def _slim_bytes(self) -> bytes:
        return base64.b64decode(get_preset_skins()[1]["png_base64"])

    def test_invalid_usernames_raise_400(self) -> None:
        for bad in ("", "   ", "bad name!", "a" * 17, "player-1", "hi$there"):
            with self.assertRaises(MinecraftSkinFetchError) as ctx:
                fetch_minecraft_skin_by_username(bad)
            self.assertEqual(ctx.exception.status_code, 400, f"Expected 400 for {bad!r}")

    def test_mojang_classic_64x64_and_http_upgrade(self) -> None:
        uuid_hex = "069a79f444e94726a5befca90e38aaf5"
        skin_png = self._classic_bytes()
        seen_urls: list[str] = []

        def fake_urlopen(req, timeout=8.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            seen_urls.append(url)
            if "api.mojang.com" in url:
                return _FakeHTTPResponse(json.dumps({"id": uuid_hex, "name": "Notch"}).encode("utf-8"))
            if "sessionserver.mojang.com" in url:
                return _FakeHTTPResponse(
                    _make_mojang_session_json(
                        uuid_hex,
                        "Notch",
                        "http://textures.minecraft.net/texture/classic123",
                        model="classic",
                    )
                )
            if url == "https://textures.minecraft.net/texture/classic123":
                return _FakeHTTPResponse(skin_png)
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = fetch_minecraft_skin_by_username("  notch  ")

        self.assertEqual(res["username"], "Notch")
        self.assertEqual(res["uuid"], uuid_hex)
        self.assertFalse(res["slim_arms"])
        self.assertFalse(res["is_legacy"])
        self.assertEqual(res["width"], 64)
        self.assertEqual(res["height"], 64)
        self.assertEqual(res["source"], "mojang")
        self.assertTrue(res["data_url"].startswith("data:image/png;base64,"))
        self.assertIn("https://textures.minecraft.net/texture/classic123", seen_urls)

    def test_mojang_slim_metadata_64x64(self) -> None:
        uuid_hex = "853c80ef3c3749fdaa49938b674adae6"
        # Use classic bytes to verify profile metadata overrides pixel heuristic
        skin_png = self._classic_bytes()

        def fake_urlopen(req, timeout=8.0):
            url = req.full_url
            if "api.mojang.com" in url:
                return _FakeHTTPResponse(json.dumps({"id": uuid_hex, "name": "jeb_"}).encode("utf-8"))
            if "sessionserver.mojang.com" in url:
                return _FakeHTTPResponse(
                    _make_mojang_session_json(
                        uuid_hex,
                        "jeb_",
                        "https://textures.minecraft.net/texture/slim123",
                        model="slim",
                    )
                )
            if "textures.minecraft.net" in url:
                return _FakeHTTPResponse(skin_png)
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = fetch_minecraft_skin_by_username("jeb_")

        self.assertEqual(res["username"], "jeb_")
        self.assertTrue(res["slim_arms"])
        self.assertEqual(res["source"], "mojang")

    def test_mojang_uuid_and_legacy_64x32_upgrade(self) -> None:
        uuid_hyph = "069a79f4-44e9-4726-a5be-fca90e38aaf5"
        uuid_hex = uuid_hyph.replace("-", "")
        legacy_png = _make_legacy_64x32_skin()

        def fake_urlopen(req, timeout=8.0):
            url = req.full_url
            if "sessionserver.mojang.com" in url:
                return _FakeHTTPResponse(
                    _make_mojang_session_json(
                        uuid_hex,
                        "LegacyGuy",
                        "https://textures.minecraft.net/texture/legacy64x32",
                    )
                )
            if "textures.minecraft.net" in url:
                return _FakeHTTPResponse(legacy_png)
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = fetch_minecraft_skin_by_username(uuid_hyph)

        self.assertEqual(res["username"], "LegacyGuy")
        self.assertEqual(res["uuid"], uuid_hex)
        self.assertTrue(res["is_legacy"])
        self.assertEqual(res["width"], 64)
        self.assertEqual(res["height"], 32)
        self.assertFalse(res["slim_arms"])
        decoded = Image.open(io.BytesIO(base64.b64decode(res["png_base64"]))).convert("RGBA")
        self.assertEqual(decoded.size, (64, 64))

    def test_mojang_404_and_204_do_not_fallback(self) -> None:
        seen_urls: list[str] = []

        def fake_404(req, timeout=8.0):
            seen_urls.append(req.full_url)
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)

        with patch("urllib.request.urlopen", side_effect=fake_404):
            with self.assertRaises(MinecraftSkinFetchError) as ctx:
                fetch_minecraft_skin_by_username("NoSuchPlayer999")
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(len(seen_urls), 1)
        self.assertIn("api.mojang.com", seen_urls[0])

        def fake_204(req, timeout=8.0):
            return _FakeHTTPResponse(b"", status=204)

        with patch("urllib.request.urlopen", side_effect=fake_204):
            with self.assertRaises(MinecraftSkinFetchError) as ctx2:
                fetch_minecraft_skin_by_username("NoSuchPlayer998")
        self.assertEqual(ctx2.exception.status_code, 404)

    def test_ssrf_guard_rejects_untrusted_texture_host(self) -> None:
        uuid_hex = "069a79f444e94726a5befca90e38aaf5"

        def fake_urlopen(req, timeout=8.0):
            url = req.full_url
            if "api.mojang.com" in url:
                return _FakeHTTPResponse(json.dumps({"id": uuid_hex, "name": "BadHost"}).encode("utf-8"))
            if "sessionserver.mojang.com" in url:
                return _FakeHTTPResponse(
                    _make_mojang_session_json(uuid_hex, "BadHost", "https://evil-minecraft.net/skin.png")
                )
            raise AssertionError(f"Should not fetch untrusted host: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(MinecraftSkinFetchError) as ctx:
                fetch_minecraft_skin_by_username("BadHost")
        self.assertEqual(ctx.exception.status_code, 502)

    def test_mojang_503_falls_back_to_mc_heads(self) -> None:
        slim_png = self._slim_bytes()

        def fake_urlopen(req, timeout=8.0):
            url = req.full_url
            if "api.mojang.com" in url:
                raise urllib.error.HTTPError(url, 503, "Service Unavailable", hdrs=None, fp=None)
            if "mc-heads.net" in url:
                return _FakeHTTPResponse(slim_png)
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = fetch_minecraft_skin_by_username("AlexUser")

        self.assertEqual(res["username"], "AlexUser")
        self.assertIsNone(res["uuid"])
        self.assertTrue(res["slim_arms"])
        self.assertEqual(res["source"], "mc-heads.net")

    def test_total_offline_failure_raises_502(self) -> None:
        def fake_fail(req, timeout=8.0):
            raise urllib.error.URLError("offline")

        with patch("urllib.request.urlopen", side_effect=fake_fail):
            with self.assertRaises(MinecraftSkinFetchError) as ctx:
                fetch_minecraft_skin_by_username("OfflineUser")
        self.assertEqual(ctx.exception.status_code, 502)

    @unittest.skipUnless(_voxel_cad_available(), "backend.voxel_cad not yet created")
    def test_build_project_title_and_username_propagation(self) -> None:
        raw = self._classic_bytes()
        p_title = build_minecraft_3mf_project(
            skin_bytes=raw,
            options={"title": "Custom Hero", "username": "ignored", "separate_by_color": False, "articulated_limbs": False},
        )
        self.assertEqual(p_title["title"], "Custom Hero")

        p_user = build_minecraft_3mf_project(
            skin_bytes=raw,
            options={"username": "Notch", "separate_by_color": False, "articulated_limbs": False},
        )
        self.assertEqual(p_user["title"], "Notch Minecraft Skin")

        p_preset = build_minecraft_3mf_project(
            preset_id="classic_adventurer",
            options={"separate_by_color": False, "articulated_limbs": False},
        )
        self.assertEqual(p_preset["title"], "Classic Adventurer")


def _make_7ey7_articulated_skin() -> bytes:
    """Synthetic 7ey7-like multi-color skin exercising inter-limb joints and relief."""
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    orange = [0xFF, 0x5F, 0x08, 255]
    green = [0x52, 0x7A, 0x50, 255]
    black = [0x14, 0x14, 0x14, 255]
    white = [0xF2, 0xF2, 0xF2, 255]
    red = [0xFF, 0x00, 0x00, 255]
    yellow = [0xFF, 0xCD, 0x00, 255]
    tan = [0xB8, 0x85, 0x63, 255]

    # Head base (0,0) 8x8x8: green face/head + eyes + orange hood outer layer
    arr[0:8, 8:24] = green
    arr[8:16, 0:32] = green
    arr[12, 9] = white
    arr[12, 10] = black
    arr[12, 13] = black
    arr[12, 14] = white
    # Orange hood outer layer (32,0)
    arr[0:8, 40:48] = orange
    arr[8:16, 32:40] = orange
    arr[8:16, 48:56] = orange
    arr[8:16, 56:64] = orange
    arr[8:10, 40:48] = orange
    # Tan mouth on hat front (40..47, 8..15)
    arr[13, 42:46] = tan
    arr[14, 42:46] = tan

    # Torso base (16,16) 8x4x12: orange hoodie with black top-reaching drawstrings
    arr[16:20, 20:36] = orange
    arr[20:32, 16:40] = orange
    arr[20:27, 22] = black  # Left drawstring reaching top
    arr[20:27, 25] = black  # Right drawstring reaching top
    arr[19, 22] = black
    arr[19, 25] = black
    arr[30:32, 16:40] = black  # Dark waist hem

    # Right Arm (40,16) 4x4x12: orange sleeve + green hand + black/red/yellow 2nd-layer armband
    arr[16:20, 44:52] = orange
    arr[20:29, 40:56] = orange
    arr[29:32, 40:56] = green
    # Outer layer armband (40,32): stacked 1-px black/red/yellow stripes wrapping arm
    arr[41, 40:56] = black
    arr[42, 40:56] = red
    arr[43, 40:56] = yellow

    # Left Arm (32,48) 4x4x12: orange sleeve + green hand
    arr[48:52, 36:44] = orange
    arr[52:61, 32:48] = orange
    arr[61:64, 32:48] = green

    # Legs: Right (0,16) & Left (16,48) — black upper pants (z=5..11) + white lower sneakers (z=0..4)
    for lx, ly, olx, oly in ((0, 16, 0, 32), (16, 48, 0, 48)):
        arr[ly : ly + 4, lx + 4 : lx + 8] = black  # Top
        arr[ly : ly + 4, lx + 8 : lx + 12] = white  # Bottom sole
        arr[ly + 4 : ly + 11, lx : lx + 16] = black  # Upper pants (7 px -> z=5..11)
        arr[ly + 11 : ly + 16, lx : lx + 16] = white  # Lower sneakers (5 px -> z=0..4)
        # Outer sneaker cuff relief
        arr[oly + 11, olx : olx + 16] = white

    return _encode_png(arr)


class TestArticulatedJointsAndInteriorFill(unittest.TestCase):
    def test_z_slice_interior_fill_two_tone_leg(self) -> None:
        raw = _make_7ey7_articulated_skin()
        parsed = parse_skin_image(raw)
        vox = voxelize_minecraft_character(parsed["rgba"], slim_arms=False, include_outer_layer=True)
        rleg = vox["parts_voxels"]["Right_Leg"]
        # Strictly interior voxels at lower shoe slices (z=1..4) must be white, upper pants (z=5..10) black
        for z in (1, 2, 3, 4):
            self.assertEqual(rleg[(-2, 0, z)], "#F2F2F2", f"Expected white interior at z={z}")
        for z in (5, 6, 7, 8, 9, 10):
            self.assertEqual(rleg[(-2, 0, z)], "#141414", f"Expected black interior at z={z}")

    def test_homogenize_joint_pads_preserves_exterior_pixels(self) -> None:
        from backend.minecraft_skin import _homogenize_interlimb_joint_pads, _part_specs

        raw = _make_7ey7_articulated_skin()
        parsed = parse_skin_image(raw)
        vox = voxelize_minecraft_character(parsed["rgba"], slim_arms=False, include_outer_layer=True)
        specs = {sp["name"]: sp for sp in _part_specs(slim_arms=False)}

        # Check Torso exterior front/back/top-drawstring corners remain untouched
        torso_before = vox["parts_voxels"]["Torso"]
        torso_after = _homogenize_interlimb_joint_pads("Torso", torso_before, specs["Torso"])
        for x in range(-4, 4):
            for z in range(12, 24):
                self.assertEqual(torso_after[(x, -2, z)], torso_before[(x, -2, z)])
                self.assertEqual(torso_after[(x, 1, z)], torso_before[(x, 1, z)])
        # Top neck seam pad (-1..0, -1..0, 21..23) is homogenized to single color
        neck_colors = {
            torso_after[(x, y, z)]
            for x in (-1, 0)
            for y in (-1, 0)
            for z in (21, 22, 23)
        }
        self.assertEqual(len(neck_colors), 1)

        # Check Right_Arm outer face (x=-8) is untouched
        rarm_before = vox["parts_voxels"]["Right_Arm"]
        rarm_after = _homogenize_interlimb_joint_pads("Right_Arm", rarm_before, specs["Right_Arm"])
        for y in range(-2, 2):
            for z in range(12, 24):
                self.assertEqual(rarm_after[(-8, y, z)], rarm_before[(-8, y, z)])

    @unittest.skipUnless(_voxel_cad_available(), "backend.voxel_cad not yet created")
    def test_extra_joints_synchronized_dimensions_classic_and_slim(self) -> None:
        from backend.minecraft_skin import _build_articulated_extra_joints

        for slim in (False, True):
            for ctype in ("auto", "snap_peg", "dovetail"):
                torso_joints = {
                    j["name"]: j for j in _build_articulated_extra_joints("Torso", 2.5, ctype, slim_arms=slim)
                }
                pairs = (
                    ("Neck Joint", "Head", "Neck Socket"),
                    ("Right Shoulder Joint", "Right_Arm", "Right Shoulder Socket"),
                    ("Left Shoulder Joint", "Left_Arm", "Left Shoulder Socket"),
                    ("Right Hip Joint", "Right_Leg", "Right Hip Socket"),
                    ("Left Hip Joint", "Left_Leg", "Left Hip Socket"),
                )
                for mname, limb, fname in pairs:
                    fj = {j["name"]: j for j in _build_articulated_extra_joints(limb, 2.5, ctype, slim_arms=slim)}[fname]
                    mj = torso_joints[mname]
                    self.assertEqual(mj["center_mm"], fj["center_mm"])
                    self.assertEqual(mj["peg_radius_mm"], fj["peg_radius_mm"])
                    self.assertEqual(mj["peg_length_mm"], fj["peg_length_mm"])
                    self.assertEqual(mj["connector_type"], fj["connector_type"])

    @unittest.skipUnless(_voxel_cad_available(), "backend.voxel_cad not yet created")
    def test_7ey7_articulated_all_interlimb_joints_and_no_loose_parts(self) -> None:
        raw = _make_7ey7_articulated_skin()
        clearance = 0.20
        proj = build_minecraft_3mf_project(
            skin_bytes=raw,
            options={
                "voxel_size_mm": 2.5,
                "max_colors": 12,
                "color_tolerance": 32.0,
                "include_outer_layer": True,
                "outer_layer_scale": 0.40,
                "separate_by_color": True,
                "articulated_limbs": True,
                "clearance_mm": clearance,
                "connector_type": "auto",
            },
        )
        parts = proj["assembled_parts"]
        self.assertGreater(len(parts), 6)

        # Every separated part across all 6 limbs must be watertight & have >= 1 connector
        loose = []
        for p in parts:
            b, nm, vol = _check_manifold_quick(p["vertices"], p["triangles"])
            self.assertEqual(b, 0, f"Boundary edges on {p['part_id']}")
            self.assertEqual(nm, 0, f"Non-manifold edges on {p['part_id']}")
            self.assertGreater(vol, 0.0, f"Non-positive volume on {p['part_id']}")
            if not p.get("connectors"):
                loose.append(p["part_id"])
        self.assertEqual(loose, [], f"Loose unattached parts found: {loose}")

        # Collect actual inter-limb connectors by name and role
        male_conns: dict[str, dict] = {}
        female_conns: dict[str, dict] = {}
        for p in parts:
            for c in p.get("connectors") or []:
                cname = str(c.get("name", ""))
                if c.get("role") == "male" and cname:
                    male_conns[cname] = c
                elif c.get("role") == "female" and cname:
                    female_conns[cname] = c

        joint_pairs = (
            ("Neck Joint", "Neck Socket"),
            ("Right Shoulder Joint", "Right Shoulder Socket"),
            ("Left Shoulder Joint", "Left Shoulder Socket"),
            ("Right Hip Joint", "Right Hip Socket"),
            ("Left Hip Joint", "Left Hip Socket"),
        )
        for mname, fname in joint_pairs:
            self.assertIn(mname, male_conns, f"Missing male {mname}; got {sorted(male_conns)}")
            self.assertIn(fname, female_conns, f"Missing female {fname}; got {sorted(female_conns)}")
            mc = male_conns[mname]
            fc = female_conns[fname]
            for i in range(3):
                self.assertAlmostEqual(
                    float(mc["center_mm"][i]),
                    float(fc["center_mm"][i]),
                    places=3,
                    msg=f"center_mm mismatch on {mname}/{fname}",
                )
            self.assertAlmostEqual(
                float(mc["radius_mm"]),
                float(fc["radius_mm"]),
                places=3,
                msg=f"radius_mm mismatch on {mname}/{fname}",
            )
            self.assertGreaterEqual(
                float(fc["length_mm"]),
                float(mc["length_mm"]) + clearance - 1e-3,
                f"female socket too shallow on {mname}/{fname}",
            )

    def test_head_bottom_uv_orientation_and_flush_outer_underside(self) -> None:
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        # Base head all green
        arr[0:16, 0:32] = [0x52, 0x7A, 0x50, 255]
        # Base bottom UV (x=16..23, y=0..7): mark interior row py=1 (back y=+2) orange, py=6 (front y=-3) blue
        # (edge rows y=+3 / y=-4 share voxels with back/front faces which have higher _FACE_PRIORITY)
        arr[1, 16:24] = [0xFF, 0x5F, 0x08, 255]
        arr[6, 16:24] = [0x21, 0x1D, 0x99, 255]

        # Outer hood covering back, sides, and bottom back rows py=0..2 (y=+3..+1)
        arr[8:16, 56:64] = [0xFF, 0x5F, 0x08, 255]  # outer back
        arr[8:16, 32:38] = [0xFF, 0x5F, 0x08, 255]  # outer right (back 6 cols)
        arr[8:16, 50:56] = [0xFF, 0x5F, 0x08, 255]  # outer left (back 6 cols)
        arr[0:3, 48:56] = [0xFF, 0x5F, 0x08, 255]   # outer bottom (back 3 rows)

        # Base body so voxelizer succeeds cleanly
        arr[16:32, 0:64] = [0xFF, 0x5F, 0x08, 255]
        arr[48:64, 0:64] = [0xFF, 0x5F, 0x08, 255]

        vox_base = voxelize_minecraft_character(arr, slim_arms=False, include_outer_layer=False)
        hb = vox_base["parts_voxels"]["Head"]
        # Bottom UV py=1 must map to back interior (y=+2), py=6 to front interior (y=-3)
        for vx in range(-3, 3):
            self.assertEqual(hb[(vx, 2, 24)], "#FF5F08")
            self.assertEqual(hb[(vx, -3, 24)], "#211D99")

        vox_outer = voxelize_minecraft_character(arr, slim_arms=False, include_outer_layer=True)
        ho = vox_outer["parts_voxels"]["Head"]
        # Back overhang underside (y=+2, +3) must be flush orange at z=24 with NO z=23 protrusion
        for vx in range(-4, 4):
            for vy in (2, 3):
                self.assertEqual(ho[(vx, vy, 24)], "#FF5F08")
                self.assertNotIn((vx, vy, 23), ho)

    @unittest.skipUnless(_voxel_cad_available(), "backend.voxel_cad not yet created")
    def test_height_range_50mm_to_350mm_watertight_and_matched_joints(self) -> None:
        joint_pairs = (
            ("Neck Joint", "Neck Socket"),
            ("Right Shoulder Joint", "Right Shoulder Socket"),
            ("Left Shoulder Joint", "Left Shoulder Socket"),
            ("Right Hip Joint", "Right Hip Socket"),
            ("Left Hip Joint", "Left Hip Socket"),
        )
        cases = (
            ("classic_adventurer", False),
            ("cyber_bot", True),
        )
        for target_h in (50.0, 350.0):
            voxel_size = target_h / 32.0
            for preset_id, slim_arms in cases:
                proj = build_minecraft_3mf_project(
                    preset_id=preset_id,
                    options={
                        "voxel_size_mm": voxel_size,
                        "max_colors": 12,
                        "color_tolerance": 32.0,
                        "include_outer_layer": True,
                        "outer_layer_scale": 0.40,
                        "separate_by_color": True,
                        "articulated_limbs": True,
                        "slim_arms": slim_arms,
                        "clearance_mm": 0.20,
                        "connector_type": "auto",
                    },
                )
                self.assertAlmostEqual(
                    float(proj["skin_info"]["height_mm"]),
                    target_h,
                    places=2,
                    msg=f"{preset_id} at {target_h} mm was clamped",
                )
                parts = proj["assembled_parts"]
                self.assertGreater(len(parts), 6)

                min_z = min(v[2] for p in parts for v in p["vertices"])
                max_z = max(v[2] for p in parts for v in p["vertices"])
                z_height = max_z - min_z
                # Allow 2nd-layer relief overhang (up to ~0.40 * 2 * voxel_size)
                self.assertGreaterEqual(z_height, target_h - 0.5, f"{preset_id} too short at {target_h} mm")
                self.assertLessEqual(z_height, target_h + voxel_size * 1.0, f"{preset_id} too tall at {target_h} mm")

                loose = []
                male_conns: dict[str, dict] = {}
                female_conns: dict[str, dict] = {}
                for p in parts:
                    b, nm, vol = _check_manifold_quick(p["vertices"], p["triangles"])
                    self.assertEqual(b, 0, f"Boundary edges on {preset_id}@{target_h}: {p['part_id']}")
                    self.assertEqual(nm, 0, f"Non-manifold edges on {preset_id}@{target_h}: {p['part_id']}")
                    self.assertGreater(vol, 0.0, f"Non-positive volume on {preset_id}@{target_h}: {p['part_id']}")
                    conns = p.get("connectors") or []
                    if not conns:
                        loose.append(p["part_id"])
                    for c in conns:
                        cname = str(c.get("name", ""))
                        if c.get("role") == "male" and cname:
                            male_conns[cname] = c
                        elif c.get("role") == "female" and cname:
                            female_conns[cname] = c
                self.assertEqual(loose, [], f"Loose parts on {preset_id}@{target_h}: {loose}")

                for mname, fname in joint_pairs:
                    self.assertIn(mname, male_conns, f"Missing male {mname} on {preset_id}@{target_h}")
                    self.assertIn(fname, female_conns, f"Missing female {fname} on {preset_id}@{target_h}")
                    self.assertAlmostEqual(
                        float(male_conns[mname]["radius_mm"]),
                        float(female_conns[fname]["radius_mm"]),
                        delta=0.01,
                        msg=f"radius_mm mismatch on {preset_id}@{target_h} {mname}/{fname}",
                    )


if __name__ == "__main__":
    unittest.main()
