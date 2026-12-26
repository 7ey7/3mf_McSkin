"""End-to-end integration tests for PrintForge 3D Studio.

Covers:
1. All 5 Minecraft presets across assembled / separated .3mf, connector types
   ("auto", "snap_peg", "dovetail"), and color_pack_zip exports.
2. Synthetic 64x32 legacy skin (auto-mirroring), 64x64 Alex slim skin, and
   tiny 1x1 eye-pupil skin (watertight tenon/mortise separation).
3. articulated_limbs=False and unified single-object (separate_by_color=False).
4. All 4 Studio templates, multi-color voxel sculpt, and stacked primitives
   across assembled, separated, and color_pack_zip exports.
5. voxel_fusion=True multi-color intersecting primitives.
6. Live HTTP server integration test covering all GET/POST endpoints, binary
   .3mf / .zip exports, MIME types, Content-Disposition, and path traversal.
7. Static asset offline audit (no external http/https CDN links).
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.export_3mf import (
    export_3mf_bytes,
    export_color_pack_zip,
    parse_and_verify_3mf,
    validate_mesh_manifold,
)
from backend.minecraft_skin import (
    build_minecraft_3mf_project,
    get_preset_skins,
    parse_skin_image,
    quantize_skin_palette,
    voxelize_minecraft_character,
)
from backend.voxel_cad import (
    build_studio_scene,
    get_studio_templates,
    orient_and_pack_parts_for_bed,
    separate_voxels_by_color_glue_free,
)

EXPECTED_MESH_KEYS = frozenset(
    {
        "part_id",
        "name",
        "group",
        "color",
        "color_name",
        "vertices",
        "triangles",
        "triangle_colors",
        "explode_dir",
        "connectors",
        "volume_mm3",
        "bbox_mm",
    }
)

HEX_COLOR_RE = re.compile(r"^#[0-9A-F]{6}$")

MINECRAFT_PRESETS = (
    "classic_adventurer",
    "slim_explorer",
    "royal_knight",
    "pixel_creeper_hoodie",
    "cyber_bot",
)

STUDIO_TEMPLATES = (
    "modular_bot",
    "desk_organizer",
    "emblem_badge",
    "tolerance_tester",
    "cots_servo_mount",
)

CONNECTOR_TYPES = ("auto", "snap_peg", "dovetail")


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _fill_box_uv(
    rgba: np.ndarray,
    ox: int,
    oy: int,
    w: int,
    d: int,
    h: int,
    color: tuple[int, int, int, int],
) -> None:
    """Fill all 6 faces of a Minecraft box UV region (W, D, H) at (ox, oy)."""
    # Top (ox+D, oy, W, D) & Bottom (ox+D+W, oy, W, D)
    rgba[oy : oy + d, ox + d : ox + d + w] = color
    rgba[oy : oy + d, ox + d + w : ox + d + 2 * w] = color
    # Side strip: Right, Front, Left, Back
    rgba[oy + d : oy + d + h, ox : ox + 2 * d + 2 * w] = color


def _make_legacy_64x32_skin() -> bytes:
    """Synthetic 64x32 legacy skin with distinct colors on right leg/arm."""
    rgba = np.zeros((32, 64, 4), dtype=np.uint8)
    _fill_box_uv(rgba, 0, 0, 8, 8, 8, (224, 172, 105, 255))    # Head: warm skin
    _fill_box_uv(rgba, 16, 16, 8, 4, 12, (20, 140, 200, 255)) # Torso: cyan
    _fill_box_uv(rgba, 0, 16, 4, 4, 12, (180, 40, 60, 255))   # Right Leg: crimson
    _fill_box_uv(rgba, 40, 16, 4, 4, 12, (40, 160, 80, 255))  # Right Arm: green
    # Distinct marker on front face of right leg & right arm to test mirroring
    rgba[20:24, 4:6] = (255, 220, 40, 255)   # Right leg front stripe (gold)
    rgba[20:24, 44:46] = (255, 100, 200, 255) # Right arm front stripe (pink)
    return _encode_png(rgba)


def _make_alex_slim_64x64_skin() -> bytes:
    """Synthetic 64x64 Alex slim-arm (3px wide arm) skin."""
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    _fill_box_uv(rgba, 0, 0, 8, 8, 8, (230, 180, 125, 255))   # Head
    _fill_box_uv(rgba, 16, 16, 8, 4, 12, (50, 150, 90, 255))  # Torso
    _fill_box_uv(rgba, 0, 16, 4, 4, 12, (90, 65, 45, 255))    # Right Leg
    _fill_box_uv(rgba, 16, 48, 4, 4, 12, (90, 65, 45, 255))   # Left Leg
    # Slim arms (W=3, D=4, H=12) — leaves cols 54..55 and top-right 46..47 transparent!
    _fill_box_uv(rgba, 40, 16, 3, 4, 12, (230, 180, 125, 255)) # Right Arm (slim)
    _fill_box_uv(rgba, 32, 48, 3, 4, 12, (230, 180, 125, 255)) # Left Arm (slim)
    # Verify required Alex alpha-transparent marker regions remain 0
    rgba[20:32, 54:56, 3] = 0
    rgba[16:20, 46:48, 3] = 0
    return _encode_png(rgba)


def _make_tiny_pupil_skin() -> bytes:
    """Synthetic 64x64 skin featuring single 1x1 eye pupils on the head."""
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    _fill_box_uv(rgba, 0, 0, 8, 8, 8, (230, 190, 150, 255))    # Head: skin
    _fill_box_uv(rgba, 16, 16, 8, 4, 12, (50, 120, 200, 255))  # Torso: blue
    _fill_box_uv(rgba, 0, 16, 4, 4, 12, (70, 70, 120, 255))    # Right Leg
    _fill_box_uv(rgba, 16, 48, 4, 4, 12, (70, 70, 120, 255))   # Left Leg
    _fill_box_uv(rgba, 40, 16, 4, 4, 12, (230, 190, 150, 255)) # Right Arm
    _fill_box_uv(rgba, 32, 48, 4, 4, 12, (230, 190, 150, 255)) # Left Arm
    # Front face of head is at (x=8..15, y=8..15)
    # Two single 1x1 dark pupils separated by skin pixels
    rgba[12, 10] = (15, 20, 40, 255)
    rgba[12, 13] = (15, 20, 40, 255)
    # White eye sclera single 1x1 next to each pupil
    rgba[12, 9] = (245, 245, 250, 255)
    rgba[12, 14] = (245, 245, 250, 255)
    return _encode_png(rgba)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _extract_validation(obj: dict[str, Any]) -> dict[str, Any]:
    """Return validation metrics dict from a parsed 3MF object entry."""
    if isinstance(obj.get("validation"), dict):
        return obj["validation"]
    return obj


class TestIntegrationHelpersMixin:
    """Shared strict geometry, bed-packing, and 3MF assertions."""

    def assert_valid_mesh_data(self, part: dict[str, Any], label: str = "") -> None:
        ctx = f"[{label} part={part.get('part_id')}]"
        missing = EXPECTED_MESH_KEYS - set(part.keys())
        self.assertFalse(missing, f"{ctx} missing MeshData keys: {sorted(missing)}")
        self.assertRegex(part["color"], HEX_COLOR_RE, f"{ctx} invalid color {part['color']!r}")
        self.assertGreater(len(part["vertices"]), 0, f"{ctx} has no vertices")
        self.assertGreaterEqual(len(part["triangles"]), 4, f"{ctx} has < 4 triangles")
        if part["triangle_colors"] is not None:
            self.assertEqual(
                len(part["triangle_colors"]),
                len(part["triangles"]),
                f"{ctx} triangle_colors length mismatch",
            )
            for tc in part["triangle_colors"]:
                self.assertRegex(tc, HEX_COLOR_RE, f"{ctx} invalid triangle color {tc!r}")
        self.assertEqual(len(part["explode_dir"]), 3, f"{ctx} explode_dir must have 3 floats")
        self.assertIsInstance(part["connectors"], list, f"{ctx} connectors must be a list")
        self.assertGreater(part["volume_mm3"], 0.0, f"{ctx} volume_mm3 must be > 0")
        self.assertEqual(len(part["bbox_mm"]), 3, f"{ctx} bbox_mm must have 3 floats")

        stats = validate_mesh_manifold(part["vertices"], part["triangles"])
        self.assertEqual(stats["boundary_edges"], 0, f"{ctx} boundary_edges={stats['boundary_edges']}")
        self.assertEqual(stats["non_manifold_edges"], 0, f"{ctx} non_manifold_edges={stats['non_manifold_edges']}")
        self.assertTrue(stats["is_watertight"], f"{ctx} not watertight: {stats}")
        self.assertTrue(stats["is_orientable_manifold"], f"{ctx} not orientable manifold: {stats}")
        self.assertGreater(stats["signed_volume_mm3"], 0.0, f"{ctx} non-positive volume: {stats}")

    def assert_valid_print_bed(self, bed_parts: list[dict[str, Any]], label: str = "") -> None:
        self.assertGreater(len(bed_parts), 0, f"[{label}] print_bed_parts is empty")
        xy_boxes: list[tuple[str, float, float, float, float]] = []
        for part in bed_parts:
            self.assert_valid_mesh_data(part, label=f"{label}:bed")
            verts = part["vertices"]
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            zs = [v[2] for v in verts]
            min_z = min(zs)
            self.assertAlmostEqual(
                min_z,
                0.0,
                delta=1e-3,
                msg=f"[{label} part={part['part_id']}] print-bed min_z={min_z} != 0.0",
            )
            xy_boxes.append((part["part_id"], min(xs), min(ys), max(xs), max(ys)))

        tol = 1e-2
        overlaps: list[str] = []
        for i in range(len(xy_boxes)):
            id_a, ax0, ay0, ax1, ay1 = xy_boxes[i]
            for j in range(i + 1, len(xy_boxes)):
                id_b, bx0, by0, bx1, by1 = xy_boxes[j]
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                if ox > tol and oy > tol:
                    overlaps.append(f"{id_a} overlaps {id_b} by ({ox:.3f}, {oy:.3f}) mm")
        self.assertFalse(overlaps, f"[{label}] overlapping print-bed parts:\n" + "\n".join(overlaps))

    def assert_valid_3mf(
        self,
        data: bytes,
        label: str = "",
        expect_min_colors: int = 1,
    ) -> dict[str, Any]:
        self.assertIsInstance(data, bytes, f"[{label}] .3mf output must be bytes")
        self.assertGreater(len(data), 100, f"[{label}] .3mf output unexpectedly small")
        report = parse_and_verify_3mf(data)
        self.assertTrue(report.get("valid"), f"[{label}] invalid .3mf: {report.get('errors')}")
        self.assertTrue(report.get("all_watertight"), f"[{label}] not all_watertight: {report}")
        self.assertEqual(report.get("errors"), [], f"[{label}] unexpected 3mf errors: {report.get('errors')}")
        self.assertGreater(report.get("object_count", 0), 0, f"[{label}] object_count == 0")
        self.assertGreater(report.get("build_item_count", 0), 0, f"[{label}] build_item_count == 0")
        colors = report.get("colors", [])
        self.assertGreaterEqual(len(colors), expect_min_colors, f"[{label}] colors={colors}")
        for c in colors:
            self.assertRegex(c.upper()[:7], HEX_COLOR_RE, f"[{label}] invalid basematerial color {c!r}")
        for idx, obj in enumerate(report.get("objects", [])):
            val = _extract_validation(obj)
            self.assertEqual(val.get("boundary_edges", 0), 0, f"[{label} obj#{idx}] boundary_edges != 0: {val}")
            self.assertEqual(val.get("non_manifold_edges", 0), 0, f"[{label} obj#{idx}] non_manifold_edges != 0: {val}")
            if "signed_volume_mm3" in val:
                self.assertGreater(val["signed_volume_mm3"], 0.0, f"[{label} obj#{idx}] volume <= 0: {val}")
            if "is_watertight" in val:
                self.assertTrue(val["is_watertight"], f"[{label} obj#{idx}] not watertight: {val}")
        return report

    def assert_valid_color_pack_zip(self, zip_bytes: bytes, label: str = "") -> None:
        self.assertIsInstance(zip_bytes, bytes)
        self.assertGreater(len(zip_bytes), 100)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = zf.namelist()
            threemf_names = [n for n in names if n.lower().endswith(".3mf")]
            self.assertGreater(len(threemf_names), 0, f"[{label}] zip contains no .3mf files: {names}")
            self.assertIn("ASSEMBLY_GUIDE.txt", names, f"[{label}] missing ASSEMBLY_GUIDE.txt")
            self.assertIn("manifest.json", names, f"[{label}] missing manifest.json")
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertIsInstance(manifest, dict, f"[{label}] manifest.json is not an object")
            guide = zf.read("ASSEMBLY_GUIDE.txt").decode("utf-8")
            self.assertGreater(len(guide.strip()), 20, f"[{label}] ASSEMBLY_GUIDE.txt too short")
            for tm_name in threemf_names:
                self.assert_valid_3mf(zf.read(tm_name), label=f"{label}:zip:{tm_name}")


class TestMinecraftIntegration(unittest.TestCase, TestIntegrationHelpersMixin):
    """End-to-end tests for Minecraft presets, synthetic skins, and modes."""

    def test_preset_catalog_complete(self) -> None:
        presets = get_preset_skins()
        ids = {p["id"] for p in presets}
        self.assertTrue(set(MINECRAFT_PRESETS).issubset(ids), f"Missing presets: {set(MINECRAFT_PRESETS) - ids}")
        for p in presets:
            self.assertTrue(p["data_url"].startswith("data:image/png;base64,"))
            raw = base64.b64decode(p["png_base64"])
            info = parse_skin_image(raw)
            self.assertEqual(info["rgba"].shape, (64, 64, 4))

    def test_all_presets_all_connector_types_and_modes(self) -> None:
        for preset_id in MINECRAFT_PRESETS:
            for conn_type in CONNECTOR_TYPES:
                label = f"{preset_id}:{conn_type}"
                with self.subTest(preset=preset_id, connector_type=conn_type):
                    proj = build_minecraft_3mf_project(
                        skin_bytes=None,
                        preset_id=preset_id,
                        options={
                            "voxel_size_mm": 2.5,
                            "max_colors": 6,
                            "include_outer_layer": True,
                            "separate_by_color": True,
                            "articulated_limbs": True,
                            "clearance_mm": 0.20,
                            "connector_type": conn_type,
                        },
                    )
                    self.assertTrue(proj.get("connectors_summary"), f"[{label}] empty connectors_summary")
                    self.assertGreater(len(proj["assembled_parts"]), 1)
                    self.assert_valid_print_bed(proj["print_bed_parts"], label=label)

                    asm_bytes = export_3mf_bytes(
                        proj["assembled_parts"],
                        mode="assembled",
                        title=proj["title"],
                    )
                    self.assert_valid_3mf(asm_bytes, label=f"{label}:assembled")

                    sep_bytes = export_3mf_bytes(
                        proj["print_bed_parts"],
                        mode="separated",
                        title=proj["title"],
                    )
                    self.assert_valid_3mf(sep_bytes, label=f"{label}:separated")

                    if conn_type == "auto":
                        zip_bytes = export_color_pack_zip(
                            proj["print_bed_parts"],
                            title=proj["title"],
                        )
                        self.assert_valid_color_pack_zip(zip_bytes, label=label)

    def test_legacy_64x32_skin_auto_mirror_and_export(self) -> None:
        legacy_png = _make_legacy_64x32_skin()
        parsed = parse_skin_image(legacy_png)
        self.assertTrue(parsed["is_legacy"])
        self.assertEqual(parsed["width"], 64)
        self.assertEqual(parsed["height"], 32)
        self.assertEqual(parsed["rgba"].shape, (64, 64, 4))

        # Auto-mirrored Left Leg (16,48) and Left Arm (32,48) must contain opaque pixels
        left_leg_alpha = parsed["rgba"][48:64, 16:32, 3]
        left_arm_alpha = parsed["rgba"][48:64, 32:48, 3]
        self.assertGreater(int((left_leg_alpha >= 128).sum()), 0, "Legacy Left Leg was not mirrored")
        self.assertGreater(int((left_arm_alpha >= 128).sum()), 0, "Legacy Left Arm was not mirrored")

        # Verify distinct stripe colors were mirrored over (gold on left leg, pink on left arm)
        left_leg_rgb = parsed["rgba"][48:64, 16:32, :3]
        left_arm_rgb = parsed["rgba"][48:64, 32:48, :3]
        self.assertTrue(
            np.any(np.all(left_leg_rgb == [255, 220, 40], axis=-1)),
            "Gold right-leg marker was not mirrored to Left Leg",
        )
        self.assertTrue(
            np.any(np.all(left_arm_rgb == [255, 100, 200], axis=-1)),
            "Pink right-arm marker was not mirrored to Left Arm",
        )

        proj = build_minecraft_3mf_project(
            skin_bytes=legacy_png,
            preset_id=None,
            options={"max_colors": None, "separate_by_color": True, "articulated_limbs": True},
        )
        self.assert_valid_print_bed(proj["print_bed_parts"], label="legacy_64x32")
        self.assert_valid_3mf(
            export_3mf_bytes(proj["assembled_parts"], mode="assembled", title="Legacy"),
            label="legacy_64x32:assembled",
        )
        self.assert_valid_3mf(
            export_3mf_bytes(proj["print_bed_parts"], mode="separated", title="Legacy"),
            label="legacy_64x32:separated",
        )

    def test_alex_slim_64x64_skin(self) -> None:
        slim_png = _make_alex_slim_64x64_skin()
        parsed = parse_skin_image(slim_png)
        self.assertFalse(parsed["is_legacy"])
        self.assertTrue(parsed["slim_arms"], "Alex 3px slim arms were not auto-detected")

        vox = voxelize_minecraft_character(parsed["rgba"], slim_arms=True, include_outer_layer=True)
        self.assertTrue(vox["slim_arms"])
        right_arm_xs = {coord[0] for coord in vox["parts_voxels"]["Right_Arm"].keys()}
        self.assertEqual(len(right_arm_xs), 3, f"Expected 3-voxel wide slim Right_Arm, got xs={right_arm_xs}")

        proj = build_minecraft_3mf_project(
            skin_bytes=slim_png,
            preset_id=None,
            options={"separate_by_color": True, "articulated_limbs": True},
        )
        self.assertTrue(proj["skin_info"]["slim_arms"])
        self.assert_valid_print_bed(proj["print_bed_parts"], label="alex_slim")
        self.assert_valid_3mf(
            export_3mf_bytes(proj["assembled_parts"], mode="assembled", title="Alex Slim"),
            label="alex_slim:assembled",
        )
        self.assert_valid_3mf(
            export_3mf_bytes(proj["print_bed_parts"], mode="separated", title="Alex Slim"),
            label="alex_slim:separated",
        )

    def test_tiny_1x1_eye_pupil_skin_watertight(self) -> None:
        pupil_png = _make_tiny_pupil_skin()
        parsed = parse_skin_image(pupil_png)
        quant = quantize_skin_palette(parsed["rgba"], max_colors=None)
        self.assertGreaterEqual(len(quant["palette"]), 4)

        proj = build_minecraft_3mf_project(
            skin_bytes=pupil_png,
            preset_id=None,
            options={
                "max_colors": None,
                "min_island_voxels": 1,
                "separate_by_color": True,
                "articulated_limbs": True,
                "connector_type": "auto",
            },
        )
        self.assert_valid_print_bed(proj["print_bed_parts"], label="tiny_1x1_pupil")
        self.assert_valid_3mf(
            export_3mf_bytes(proj["assembled_parts"], mode="assembled", title="Pupil"),
            label="tiny_1x1_pupil:assembled",
            expect_min_colors=4,
        )
        self.assert_valid_3mf(
            export_3mf_bytes(proj["print_bed_parts"], mode="separated", title="Pupil"),
            label="tiny_1x1_pupil:separated",
            expect_min_colors=4,
        )

    def test_articulated_off_and_unified_modes(self) -> None:
        cases = [
            ("non_articulated_separated", {"articulated_limbs": False, "separate_by_color": True}),
            ("non_articulated_unified", {"articulated_limbs": False, "separate_by_color": False}),
            ("articulated_unified", {"articulated_limbs": True, "separate_by_color": False}),
        ]
        for label, opts in cases:
            with self.subTest(mode=label):
                proj = build_minecraft_3mf_project(
                    skin_bytes=None,
                    preset_id="classic_adventurer",
                    options=opts,
                )
                self.assert_valid_print_bed(proj["print_bed_parts"], label=label)
                if not opts["separate_by_color"] and not opts["articulated_limbs"]:
                    self.assertEqual(len(proj["assembled_parts"]), 1, f"[{label}] expected 1 unified part")
                self.assert_valid_3mf(
                    export_3mf_bytes(proj["assembled_parts"], mode="assembled", title=label),
                    label=f"{label}:assembled",
                )
                self.assert_valid_3mf(
                    export_3mf_bytes(proj["print_bed_parts"], mode="separated", title=label),
                    label=f"{label}:separated",
                )


class TestStudioIntegration(unittest.TestCase, TestIntegrationHelpersMixin):
    """End-to-end tests for Studio templates, voxel sculpt, stacked primitives, and voxel_fusion."""

    def test_all_studio_templates_all_export_modes(self) -> None:
        templates = get_studio_templates()
        by_id = {t["id"]: t for t in templates}
        self.assertTrue(set(STUDIO_TEMPLATES).issubset(by_id.keys()), f"Missing templates: {set(STUDIO_TEMPLATES) - set(by_id)}")

        for tpl_id in STUDIO_TEMPLATES:
            tpl = by_id[tpl_id]
            with self.subTest(template=tpl_id):
                scene = build_studio_scene(
                    primitives=tpl["primitives"],
                    voxels=tpl["voxels"],
                    voxel_size_mm=tpl.get("voxel_size_mm", 2.5),
                    separate_by_color=True,
                    clearance_mm=0.20,
                    connector_type="auto",
                )
                self.assertGreaterEqual(len(scene["palette"]), 2, f"[{tpl_id}] expected multi-color template")
                self.assertTrue(scene.get("connectors_summary"), f"[{tpl_id}] expected non-empty connectors_summary")
                self.assert_valid_print_bed(scene["print_bed_parts"], label=tpl_id)

                asm_bytes = export_3mf_bytes(scene["assembled_parts"], mode="assembled", title=tpl["name"])
                self.assert_valid_3mf(asm_bytes, label=f"{tpl_id}:assembled", expect_min_colors=2)

                sep_bytes = export_3mf_bytes(scene["print_bed_parts"], mode="separated", title=tpl["name"])
                self.assert_valid_3mf(sep_bytes, label=f"{tpl_id}:separated", expect_min_colors=2)

                zip_bytes = export_color_pack_zip(scene["print_bed_parts"], title=tpl["name"])
                self.assert_valid_color_pack_zip(zip_bytes, label=tpl_id)

    def test_multicolor_voxel_sculpt_and_stacked_primitives(self) -> None:
        voxels = []
        for x in range(4):
            for y in range(4):
                voxels.append({"x": x, "y": y, "z": 0, "color": "#264653"})
                voxels.append({"x": x, "y": y, "z": 1, "color": "#2A9D8F" if (x + y) % 2 == 0 else "#E76F51"})
                voxels.append({"x": x, "y": y, "z": 2, "color": "#E9C46A"})
        primitives = [
            {
                "id": "base_box",
                "type": "box",
                "pos": [40.0, 0.0, 5.0],
                "size": [24.0, 24.0, 10.0],
                "rot": [0.0, 0.0, 0.0],
                "color": "#334155",
                "name": "Base Block",
            },
            {
                "id": "top_box",
                "type": "box",
                "pos": [40.0, 0.0, 15.0],
                "size": [18.0, 18.0, 10.0],
                "rot": [0.0, 0.0, 0.0],
                "color": "#06B6D4",
                "name": "Top Block",
            },
        ]
        scene = build_studio_scene(
            primitives=primitives,
            voxels=voxels,
            voxel_size_mm=3.0,
            separate_by_color=True,
            clearance_mm=0.20,
            connector_type="dovetail",
        )
        self.assertTrue(scene.get("connectors_summary"), "Expected connectors on multi-color sculpt + stacked primitives")
        self.assert_valid_print_bed(scene["print_bed_parts"], label="sculpt_and_stacked")
        self.assert_valid_3mf(
            export_3mf_bytes(scene["assembled_parts"], mode="assembled", title="SculptStack"),
            label="sculpt_and_stacked:assembled",
            expect_min_colors=3,
        )
        self.assert_valid_3mf(
            export_3mf_bytes(scene["print_bed_parts"], mode="separated", title="SculptStack"),
            label="sculpt_and_stacked:separated",
            expect_min_colors=3,
        )
        self.assert_valid_color_pack_zip(
            export_color_pack_zip(scene["print_bed_parts"], title="SculptStack"),
            label="sculpt_and_stacked",
        )

    def test_voxel_fusion_intersecting_primitives(self) -> None:
        primitives = [
            {
                "id": "cube_a",
                "type": "box",
                "pos": [0.0, 0.0, 10.0],
                "size": [20.0, 20.0, 20.0],
                "rot": [0.0, 0.0, 0.0],
                "color": "#EF4444",
                "name": "Red Cube",
            },
            {
                "id": "cyl_b",
                "type": "cylinder",
                "pos": [8.0, 0.0, 14.0],
                "size": [14.0, 14.0, 24.0],
                "rot": [0.0, 0.0, 0.0],
                "color": "#3B82F6",
                "name": "Blue Cylinder",
            },
            {
                "id": "sphere_c",
                "type": "sphere",
                "pos": [-6.0, 6.0, 20.0],
                "size": [16.0, 16.0, 16.0],
                "rot": [0.0, 0.0, 0.0],
                "color": "#10B981",
                "name": "Green Sphere",
            },
        ]
        scene = build_studio_scene(
            primitives=primitives,
            voxels=[],
            voxel_size_mm=2.5,
            separate_by_color=True,
            clearance_mm=0.20,
            connector_type="snap_peg",
            voxel_fusion=True,
        )
        self.assert_valid_print_bed(scene["print_bed_parts"], label="voxel_fusion")
        self.assert_valid_3mf(
            export_3mf_bytes(scene["assembled_parts"], mode="assembled", title="Fused"),
            label="voxel_fusion:assembled",
            expect_min_colors=2,
        )
        self.assert_valid_3mf(
            export_3mf_bytes(scene["print_bed_parts"], mode="separated", title="Fused"),
            label="voxel_fusion:separated",
            expect_min_colors=2,
        )

    def test_all_11_primitives_manifold_and_packed(self) -> None:
        shapes = [
            ("box", [14, 14, 14], "#EF4444"),
            ("rounded_box", [14, 14, 14], "#F97316"),
            ("cylinder", [12, 12, 16], "#EAB308"),
            ("tube", [14, 14, 16], "#84CC16"),
            ("cone", [14, 14, 18], "#22C55E"),
            ("sphere", [14, 14, 14], "#14B8A6"),
            ("hex_prism", [14, 14, 16], "#06B6D4"),
            ("pyramid", [14, 14, 16], "#3B82F6"),
            ("chamfered_boss", [10, 10, 12], "#10B981"),
            ("spur_gear", [28, 28, 6], "#F59E0B"),
            ("mounting_plate", [44, 32, 4], "#6366F1"),
        ]
        primitives = [
            {
                "id": f"p_{i}_{stype}",
                "type": stype,
                "pos": [float(i * 55), 0.0, float(size[2]) / 2.0],
                "size": [float(c) for c in size],
                "rot": [0.0, 0.0, 0.0],
                "color": color,
                "name": stype,
            }
            for i, (stype, size, color) in enumerate(shapes)
        ]
        scene = build_studio_scene(
            primitives=primitives,
            voxels=[],
            voxel_size_mm=2.5,
            separate_by_color=True,
            clearance_mm=0.20,
            connector_type="auto",
        )
        self.assertEqual(len(scene["assembled_parts"]), 11)
        self.assert_valid_print_bed(scene["print_bed_parts"], label="all_11_primitives")
        self.assert_valid_3mf(
            export_3mf_bytes(scene["assembled_parts"], mode="assembled", title="All11"),
            label="all_11_primitives:assembled",
            expect_min_colors=11,
        )
        self.assert_valid_3mf(
            export_3mf_bytes(scene["print_bed_parts"], mode="separated", title="All11"),
            label="all_11_primitives:separated",
            expect_min_colors=11,
        )


class TestLiveHttpServer(unittest.TestCase, TestIntegrationHelpersMixin):
    """Spawns server.py on a free localhost port and exercises every HTTP endpoint."""

    proc: subprocess.Popen[str] | None = None
    base_url: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cls._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.proc = subprocess.Popen(
            [sys.executable, str(ROOT_DIR / "server.py"), "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 10.0
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if cls.proc.poll() is not None:
                out, err = cls.proc.communicate()
                raise RuntimeError(f"server.py exited early ({cls.proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            try:
                with cls._opener.open(f"{cls.base_url}/api/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except Exception as exc:  # pragma: no cover - startup poll
                last_err = exc
                time.sleep(0.15)
        cls._stop_server()
        raise RuntimeError(f"Timed out waiting for server.py at {cls.base_url}: {last_err}")

    @classmethod
    def _stop_server(cls) -> None:
        if cls.proc is None:
            return
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=5.0)
        if cls.proc.stdout:
            cls.proc.stdout.close()
        if cls.proc.stderr:
            cls.proc.stderr.close()
        cls.proc = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls._stop_server()

    def _get(self, path: str) -> tuple[int, Any, bytes]:
        with self._opener.open(f"{self.base_url}{path}", timeout=30.0) as resp:
            return resp.status, resp.headers, resp.read()

    def _post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, Any, bytes]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=60.0) as resp:
            return resp.status, resp.headers, resp.read()

    def test_static_routes_and_mime_headers(self) -> None:
        expected = [
            ("/", "text/html"),
            ("/static/app.js", "javascript"),
            ("/static/viewer3d.js", "javascript"),
            ("/static/pyodide_worker.js", "javascript"),
            ("/static/styles.css", "text/css"),
        ]
        for path, mime_substr in expected:
            with self.subTest(path=path):
                status, headers, body = self._get(path)
                self.assertEqual(status, 200)
                ctype = (headers.get("Content-Type") or "").lower()
                self.assertIn(mime_substr, ctype, f"{path} unexpected Content-Type: {ctype!r}")
                self.assertGreater(len(body), 50)

    def test_static_path_traversal_blocked(self) -> None:
        for bad_path in ("/static/../server.py", "/static/%2e%2e/server.py"):
            with self.subTest(path=bad_path):
                try:
                    status, _, _ = self._get(bad_path)
                    self.assertIn(status, (400, 403, 404))
                except urllib.error.HTTPError as exc:
                    self.assertIn(exc.code, (400, 403, 404))

    def test_health_and_presets(self) -> None:
        status, _, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body.decode("utf-8")).get("status"), "ok")

        status, _, body = self._get("/api/presets")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        skin_ids = {s["id"] for s in data["minecraft_skins"]}
        tpl_ids = {t["id"] for t in data["studio_templates"]}
        self.assertTrue(set(MINECRAFT_PRESETS).issubset(skin_ids))
        self.assertTrue(set(STUDIO_TEMPLATES).issubset(tpl_ids))

    def test_minecraft_generate_and_all_exports(self) -> None:
        status, _, body = self._post_json(
            "/api/minecraft/generate",
            {
                "preset_id": "royal_knight",
                "options": {
                    "voxel_size_mm": 2.5,
                    "max_colors": 6,
                    "include_outer_layer": True,
                    "separate_by_color": True,
                    "articulated_limbs": True,
                    "clearance_mm": 0.20,
                    "connector_type": "auto",
                },
            },
        )
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn("printability", payload)
        self.assertTrue(payload["printability"].get("watertight", True))
        self.assert_valid_print_bed(payload["print_bed_parts"], label="http:minecraft")

        export_specs = [
            ("assembled", "model/3mf", ".3mf"),
            ("separated", "model/3mf", ".3mf"),
            ("color_pack_zip", "application/zip", ".zip"),
        ]
        for mode, expected_mime, expected_ext in export_specs:
            with self.subTest(export_mode=mode):
                st, headers, blob = self._post_json(
                    "/api/export/3mf",
                    {
                        "export_mode": mode,
                        "source": "minecraft",
                        "preset_id": "royal_knight",
                        "title": "Royal Knight Test",
                        "options": {"voxel_size_mm": 2.5, "connector_type": "auto"},
                    },
                )
                self.assertEqual(st, 200)
                ctype = (headers.get("Content-Type") or "").lower()
                cdisp = headers.get("Content-Disposition") or ""
                self.assertIn(expected_mime, ctype, f"{mode}: Content-Type={ctype!r}")
                self.assertIn("attachment", cdisp.lower(), f"{mode}: Content-Disposition={cdisp!r}")
                self.assertIn(expected_ext, cdisp.lower(), f"{mode}: Content-Disposition={cdisp!r}")
                if mode == "color_pack_zip":
                    self.assert_valid_color_pack_zip(blob, label="http:minecraft:zip")
                else:
                    self.assert_valid_3mf(blob, label=f"http:minecraft:{mode}")

    def test_minecraft_generate_color_tolerance_preserves_accents(self) -> None:
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        _fill_box_uv(rgba, 0, 0, 8, 8, 8, (224, 172, 105, 255))    # Head
        _fill_box_uv(rgba, 16, 16, 8, 4, 12, (255, 96, 16, 255))   # Torso base orange
        _fill_box_uv(rgba, 0, 16, 4, 4, 12, (20, 20, 20, 255))     # Right Leg black
        _fill_box_uv(rgba, 16, 48, 4, 4, 12, (20, 20, 20, 255))    # Left Leg black
        _fill_box_uv(rgba, 40, 16, 4, 4, 12, (255, 96, 16, 255))   # Right Arm orange
        _fill_box_uv(rgba, 32, 48, 4, 4, 12, (255, 96, 16, 255))   # Left Arm orange

        # Add subtle orange shading variations across torso front (should merge into 1 orange)
        for i in range(8):
            rgba[20 + (i % 4), 20 + i] = (255, 86 + i * 3, 10 + i * 2, 255)
        # Add crisp high-contrast accents (must be preserved verbatim)
        rgba[22:24, 44:48] = (255, 0, 0, 255)     # Red armband
        rgba[24:26, 44:48] = (255, 205, 0, 255)   # Yellow armband
        rgba[26, 4] = (33, 29, 153, 255)          # Royal blue pixel on leg
        rgba[26, 5] = (33, 29, 153, 255)

        b64_png = base64.b64encode(_encode_png(rgba)).decode("ascii")
        status, _, body = self._post_json(
            "/api/minecraft/generate",
            {
                "skin_base64": f"data:image/png;base64,{b64_png}",
                "options": {
                    "voxel_size_mm": 2.5,
                    "max_colors": 8,
                    "color_tolerance": 25.0,
                    "include_outer_layer": True,
                    "separate_by_color": True,
                    "articulated_limbs": True,
                },
            },
        )
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        skin_info = payload["skin_info"]
        self.assertEqual(skin_info.get("color_tolerance"), 25.0)
        self.assertEqual(skin_info.get("max_colors"), 8)
        palette_hex = {entry["color"] for entry in payload["palette"]}
        for accent in ("#FF0000", "#FFCD00", "#211D99"):
            self.assertIn(accent, palette_hex, f"Accent {accent} missing from palette: {sorted(palette_hex)}")
        orange_count = sum(
            1
            for hx in palette_hex
            if int(hx[1:3], 16) > 220 and 70 <= int(hx[3:5], 16) <= 130 and int(hx[5:7], 16) < 60
        )
        self.assertEqual(orange_count, 1, f"Expected orange shades to merge into 1, got {sorted(palette_hex)}")
        self.assertTrue(payload["printability"].get("watertight", True))
        self.assert_valid_print_bed(payload["print_bed_parts"], label="http:minecraft:color_tolerance")

    def test_minecraft_generate_outer_layer_scale_flat_relief(self) -> None:
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        _fill_box_uv(rgba, 0, 0, 8, 8, 8, (224, 172, 105, 255))    # Base head
        _fill_box_uv(rgba, 32, 0, 8, 8, 8, (180, 40, 40, 255))     # Full outer hat layer (front+back+sides+top)
        _fill_box_uv(rgba, 16, 16, 8, 4, 12, (40, 120, 190, 255))  # Torso
        _fill_box_uv(rgba, 0, 16, 4, 4, 12, (60, 60, 80, 255))     # Right Leg
        _fill_box_uv(rgba, 16, 48, 4, 4, 12, (60, 60, 80, 255))    # Left Leg
        _fill_box_uv(rgba, 40, 16, 4, 4, 12, (224, 172, 105, 255)) # Right Arm
        _fill_box_uv(rgba, 32, 48, 4, 4, 12, (224, 172, 105, 255)) # Left Arm
        b64_png = base64.b64encode(_encode_png(rgba)).decode("ascii")

        for req_scale, expected_depth in ((None, 22.0), (0.50, 22.5)):
            with self.subTest(outer_layer_scale=req_scale):
                opts: dict[str, Any] = {
                    "voxel_size_mm": 2.5,
                    "include_outer_layer": True,
                    "separate_by_color": True,
                    "articulated_limbs": True,
                }
                if req_scale is not None:
                    opts["outer_layer_scale"] = req_scale
                status, _, body = self._post_json(
                    "/api/minecraft/generate",
                    {"skin_base64": f"data:image/png;base64,{b64_png}", "options": opts},
                )
                self.assertEqual(status, 200)
                payload = json.loads(body.decode("utf-8"))
                expected_scale = 0.40 if req_scale is None else req_scale
                self.assertAlmostEqual(
                    payload["skin_info"].get("outer_layer_scale", -1.0),
                    expected_scale,
                    places=3,
                )
                head_ys = [
                    v[1]
                    for part in payload["assembled_parts"]
                    if part["part_id"].startswith("Head")
                    for v in part["vertices"]
                ]
                self.assertTrue(head_ys, "Expected Head assembled parts")
                head_depth = max(head_ys) - min(head_ys)
                self.assertAlmostEqual(
                    head_depth,
                    expected_depth,
                    delta=0.05,
                    msg=f"Expected flat relief head depth {expected_depth} mm, got {head_depth:.3f} mm",
                )
                self.assertTrue(payload["printability"].get("watertight", True))
                self.assert_valid_print_bed(payload["print_bed_parts"], label=f"http:outer_scale:{expected_scale}")

                for mode in ("assembled", "separated"):
                    st, _, blob = self._post_json(
                        "/api/export/3mf",
                        {
                            "export_mode": mode,
                            "source": "minecraft",
                            "skin_base64": f"data:image/png;base64,{b64_png}",
                            "options": opts,
                        },
                    )
                    self.assertEqual(st, 200)
                    self.assert_valid_3mf(blob, label=f"http:outer_scale:{expected_scale}:{mode}")

    def test_studio_generate_and_all_exports(self) -> None:
        tpl = next(t for t in get_studio_templates() if t["id"] == "emblem_badge")
        req_body = {
            "primitives": tpl["primitives"],
            "voxels": tpl["voxels"],
            "voxel_size_mm": tpl.get("voxel_size_mm", 2.5),
            "separate_by_color": True,
            "clearance_mm": 0.20,
            "connector_type": "auto",
            "bed_size_mm": [220.0, 220.0],
        }
        status, _, body = self._post_json("/api/studio/generate", req_body)
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn("printability", payload)
        self.assert_valid_print_bed(payload["print_bed_parts"], label="http:studio")

        for mode, expected_mime, expected_ext in (
            ("assembled", "model/3mf", ".3mf"),
            ("separated", "model/3mf", ".3mf"),
            ("color_pack_zip", "application/zip", ".zip"),
        ):
            with self.subTest(export_mode=mode):
                export_req = dict(req_body)
                export_req["export_mode"] = mode
                export_req["source"] = "studio"
                export_req["title"] = "Emblem Badge Test"
                st, headers, blob = self._post_json("/api/export/3mf", export_req)
                self.assertEqual(st, 200)
                ctype = (headers.get("Content-Type") or "").lower()
                cdisp = headers.get("Content-Disposition") or ""
                self.assertIn(expected_mime, ctype)
                self.assertIn("attachment", cdisp.lower())
                self.assertIn(expected_ext, cdisp.lower())
                if mode == "color_pack_zip":
                    self.assert_valid_color_pack_zip(blob, label="http:studio:zip")
                else:
                    self.assert_valid_3mf(blob, label=f"http:studio:{mode}")

    def test_studio_dfm_profile_and_stl_export(self) -> None:
        tpl = next(t for t in get_studio_templates() if t["id"] == "cots_servo_mount")
        req_body = {
            "primitives": tpl["primitives"],
            "voxels": tpl["voxels"],
            "voxel_size_mm": tpl.get("voxel_size_mm", 2.5),
            "separate_by_color": True,
            "clearance_mm": 0.23,
            "connector_type": "auto",
            "bed_size_mm": [220.0, 220.0],
            "material": "PETG",
            "nozzle_mm": 0.6,
        }
        status, _, body = self._post_json("/api/studio/generate", req_body)
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assert_valid_print_bed(payload["print_bed_parts"], label="http:cots_servo_mount")
        printability = payload["printability"]
        self.assertEqual(printability.get("material"), "PETG")
        self.assertAlmostEqual(printability.get("nozzle_mm", 0.0), 0.6, places=3)
        dfm = printability.get("dfm")
        self.assertIsInstance(dfm, dict, f"Missing printability.dfm: {printability}")
        self.assertEqual(dfm["material"], "PETG")
        self.assertAlmostEqual(dfm["density_g_cm3"], 1.27, places=3)
        self.assertAlmostEqual(dfm["nozzle_mm"], 0.6, places=3)
        self.assertAlmostEqual(dfm["min_wall_target_mm"], 1.8, places=2)
        self.assertIn(dfm["dfm_status"], ("pass", "advisory", "warning"))

        export_req = dict(req_body)
        export_req["export_mode"] = "stl"
        export_req["source"] = "studio"
        export_req["title"] = "Servo Mount DFM"
        st, headers, blob = self._post_json("/api/export/3mf", export_req)
        self.assertEqual(st, 200)
        ctype = (headers.get("Content-Type") or "").lower()
        cdisp = (headers.get("Content-Disposition") or "").lower()
        self.assertIn("model/stl", ctype)
        self.assertIn("attachment", cdisp)
        self.assertIn(".stl", cdisp)
        self.assertGreater(len(blob), 84)
        n_tris = struct.unpack("<I", blob[80:84])[0]
        self.assertGreater(n_tris, 0)
        self.assertEqual(len(blob), 84 + 50 * n_tris)

    def test_fetch_skin_invalid_username_returns_400(self) -> None:
        for bad_username in ("", "   ", "bad name!", "x" * 17):
            with self.subTest(username=bad_username):
                data = json.dumps({"username": bad_username}).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.base_url}/api/minecraft/fetch-skin",
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    self._opener.open(req, timeout=10.0)
                self.assertEqual(ctx.exception.code, 400)
                err_body = json.loads(ctx.exception.read().decode("utf-8"))
                self.assertIn("error", err_body)
                self.assertTrue(err_body["error"])


class _FakeHttpResponse:
    """Minimal context-manager mock for urllib.request.urlopen responses."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class TestFetchSkinHttpIntegration(unittest.TestCase, TestIntegrationHelpersMixin):
    """In-process server.py handler tests for POST /api/minecraft/fetch-skin with mocked Mojang API."""

    @classmethod
    def setUpClass(cls) -> None:
        import server as app_server

        cls.server = app_server.ThreadingHTTPServer(("127.0.0.1", 0), app_server.PrintForgeHandler)
        cls.port = int(cls.server.server_address[1])
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)

    def _post_fetch_skin(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request(
                "POST",
                "/api/minecraft/fetch-skin",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def _make_mojang_urlopen_mock(self, png_bytes: bytes, *, uuid_hex: str = "a" * 32, canonical_name: str = "AlexTest", model: str = "slim"):
        textures_payload = {
            "textures": {
                "SKIN": {
                    "url": f"http://textures.minecraft.net/texture/{uuid_hex}",
                    **({"metadata": {"model": model}} if model else {}),
                }
            }
        }
        b64_textures = base64.b64encode(json.dumps(textures_payload).encode("utf-8")).decode("ascii")

        def fake_urlopen(req: Any, timeout: float = 8.0) -> _FakeHttpResponse:
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "api.mojang.com/users/profiles/minecraft/" in url:
                return _FakeHttpResponse(json.dumps({"id": uuid_hex, "name": canonical_name}).encode("utf-8"))
            if "sessionserver.mojang.com/session/minecraft/profile/" in url:
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "id": uuid_hex,
                            "name": canonical_name,
                            "properties": [{"name": "textures", "value": b64_textures}],
                        }
                    ).encode("utf-8")
                )
            if "textures.minecraft.net/texture/" in url:
                self.assertTrue(url.startswith("https://"), f"Expected https upgrade, got {url}")
                return _FakeHttpResponse(png_bytes)
            raise AssertionError(f"Unexpected upstream URL: {url}")

        return fake_urlopen

    def test_fetch_skin_generates_watertight_3mf_with_title_and_slim_arms(self) -> None:
        slim_png = _make_alex_slim_64x64_skin()
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=self._make_mojang_urlopen_mock(slim_png, canonical_name="AlexTest", model="slim"),
        ):
            status, body = self._post_fetch_skin(
                {
                    "username": "alextest",
                    "generate": True,
                    "options": {"voxel_size_mm": 2.5, "slim_arms": None, "connector_type": "auto"},
                    "bed_size_mm": [220.0, 220.0],
                }
            )
        self.assertEqual(status, 200, body)
        self.assertEqual(body["skin"]["username"], "AlexTest")
        self.assertTrue(body["skin"]["slim_arms"])
        self.assertTrue(body["skin"]["data_url"].startswith("data:image/png;base64,"))

        project = body["project"]
        self.assertEqual(project["title"], "AlexTest")
        self.assertTrue(project["skin_info"]["slim_arms"])
        self.assertTrue(project["printability"].get("watertight", True))
        self.assert_valid_print_bed(project["print_bed_parts"], label="fetch_skin:AlexTest")
        self.assert_valid_3mf(
            export_3mf_bytes(project["assembled_parts"], mode="assembled", title=project["title"]),
            label="fetch_skin:AlexTest:assembled",
        )
        self.assert_valid_3mf(
            export_3mf_bytes(project["print_bed_parts"], mode="separated", title=project["title"]),
            label="fetch_skin:AlexTest:separated",
        )

    def test_fetch_skin_generate_false_and_explicit_slim_override(self) -> None:
        slim_png = _make_alex_slim_64x64_skin()
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=self._make_mojang_urlopen_mock(slim_png, canonical_name="AlexOverride", model="slim"),
        ):
            status, body = self._post_fetch_skin({"username": "AlexOverride", "generate": False})
            self.assertEqual(status, 200, body)
            self.assertIn("skin", body)
            self.assertNotIn("project", body)
            self.assertTrue(body["skin"]["slim_arms"])

            # Explicit slim_arms=False must override Mojang metadata when generating
            status, body = self._post_fetch_skin(
                {
                    "username": "AlexOverride",
                    "generate": True,
                    "options": {"voxel_size_mm": 2.5, "slim_arms": False},
                }
            )
            self.assertEqual(status, 200, body)
            self.assertFalse(body["project"]["skin_info"]["slim_arms"])
            self.assertEqual(body["project"]["title"], "AlexOverride")

    def test_fetch_skin_404_and_502_error_mapping(self) -> None:
        def fake_404(req: Any, timeout: float = 8.0) -> Any:
            url = req.full_url if hasattr(req, "full_url") else str(req)
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)

        with mock.patch("urllib.request.urlopen", side_effect=fake_404):
            status, body = self._post_fetch_skin({"username": "NoSuchPlayer123"})
        self.assertEqual(status, 404)
        self.assertIn("error", body)

        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            status, body = self._post_fetch_skin({"username": "OfflinePlayer"})
        self.assertEqual(status, 502)
        self.assertIn("error", body)


class TestStaticAssetsOffline(unittest.TestCase):
    """Ensure static assets contain only explicitly allowlisted browser-mode external URLs."""

    EXTERNAL_PATTERNS = [
        re.compile(r"<script[^>]+src\s*=\s*['\"]https?://", re.IGNORECASE),
        re.compile(r"<link[^>]+href\s*=\s*['\"]https?://", re.IGNORECASE),
        re.compile(r"<img[^>]+src\s*=\s*['\"]https?://", re.IGNORECASE),
        re.compile(r"@import\s+(?:url\()?['\"]?https?://", re.IGNORECASE),
        re.compile(r"url\(\s*['\"]?https?://", re.IGNORECASE),
        re.compile(r"\bfetch\(\s*['\"]https?://", re.IGNORECASE),
        re.compile(r"\bimport\s+[^;]*['\"]https?://", re.IGNORECASE),
    ]

    ALLOWED_EXTERNAL_URLS: dict[str, tuple[str, ...]] = {
        "index.html": (),
        "styles.css": (),
        "viewer3d.js": (),
        "app.js": (
            "https://mc-heads.net/skin/",
            "https://minotar.net/skin/",
        ),
        "pyodide_worker.js": (
            "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js",
        ),
    }

    def test_no_external_cdn_links(self) -> None:
        files = [
            ROOT_DIR / "static" / "index.html",
            ROOT_DIR / "static" / "styles.css",
            ROOT_DIR / "static" / "viewer3d.js",
            ROOT_DIR / "static" / "app.js",
            ROOT_DIR / "static" / "pyodide_worker.js",
        ]
        for path in files:
            with self.subTest(file=path.name):
                self.assertTrue(path.exists(), f"Missing static asset: {path}")
                text = path.read_text(encoding="utf-8")
                allowed = self.ALLOWED_EXTERNAL_URLS.get(path.name, ())
                for pat in self.EXTERNAL_PATTERNS:
                    match = pat.search(text)
                    self.assertIsNone(
                        match,
                        f"{path.name} contains disallowed external URL pattern: {match.group(0) if match else ''}",
                    )
                # Catch any stray http(s):// outside SVG/XML namespace URIs, comments, or exact allowlist
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if "http://" in line or "https://" in line:
                        stripped = line.strip()
                        if stripped.startswith(("//", "/*", "*", "<!--")):
                            continue
                        if "www.w3.org/2000/svg" in line or "www.w3.org/1999/xlink" in line:
                            continue
                        if any(url in line for url in allowed):
                            continue
                        self.fail(f"{path.name}:{lineno} contains non-allowlisted external URL: {stripped}")

    def test_github_pages_files_and_relative_paths(self) -> None:
        self.assertTrue((ROOT_DIR / ".nojekyll").exists(), "Missing .nojekyll for GitHub Pages")
        root_index = (ROOT_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("./static/index.html", root_index)
        reqs = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertIn("numpy", reqs)
        self.assertIn("pillow", reqs)
        static_index = (ROOT_DIR / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('href="/static/', static_index)
        self.assertNotIn('src="/static/', static_index)
        self.assertIn('href="styles.css"', static_index)
        self.assertIn('src="app.js"', static_index)

    def test_viewer3d_binds_array_buffer_for_vertex_colors(self) -> None:
        viewer_text = (ROOT_DIR / "static" / "viewer3d.js").read_text(encoding="utf-8")
        self.assertNotIn("gl.bindBuffer(this.meshLoc.aColor", viewer_text)
        self.assertIn("gl.bindBuffer(gl.ARRAY_BUFFER, gp.colBuf)", viewer_text)


def _make_7ey7_equivalent_skin() -> bytes:
    """Deterministic multi-color 7ey7-like skin with drawstrings, 0.40x armband, and two-tone legs."""
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    orange = (255, 95, 8, 255)
    black = (26, 26, 26, 255)
    white = (242, 242, 242, 255)
    red = (255, 0, 0, 255)
    yellow = (255, 205, 0, 255)
    green = (86, 128, 84, 255)
    mouth = (184, 133, 99, 255)
    blue = (33, 29, 153, 255)

    # Head (green base + orange hood outer layer + tan mouth & black eyes)
    _fill_box_uv(rgba, 0, 0, 8, 8, 8, green)
    rgba[11, 10] = black
    rgba[11, 13] = black
    rgba[13:15, 10:14] = mouth
    _fill_box_uv(rgba, 32, 0, 8, 8, 8, orange)
    # Leave front face window open so eyes/mouth show through
    rgba[10:15, 41:47] = (0, 0, 0, 0)

    # Torso (orange hoodie + black top-reaching drawstrings on front)
    _fill_box_uv(rgba, 16, 16, 8, 4, 12, orange)
    rgba[20:25, 22] = black
    rgba[20:25, 25] = black

    # Right Arm (orange sleeve + green hand + 0.40x outer-relief black/red/yellow armband)
    _fill_box_uv(rgba, 40, 16, 4, 4, 12, orange)
    rgba[29:32, 40:56] = green
    # Stacked 1-voxel outer-relief stripes wrapping around right arm (sleeve UV ox=40, oy=32)
    rgba[40, 40:56] = black
    rgba[41, 40:56] = red
    rgba[42, 40:56] = yellow

    # Left Arm (orange sleeve + green hand)
    _fill_box_uv(rgba, 32, 48, 4, 4, 12, orange)
    rgba[61:64, 32:48] = green

    # Right Leg (black upper pants + white lower sneakers + blue accent + white outer cuff)
    _fill_box_uv(rgba, 0, 16, 4, 4, 12, black)
    rgba[27:32, 0:16] = white
    rgba[20:22, 4] = blue
    rgba[44:46, 0:16] = white

    # Left Leg (black upper pants + white lower sneakers + outer cuff)
    _fill_box_uv(rgba, 16, 48, 4, 4, 12, black)
    rgba[59:64, 16:32] = white
    rgba[60:62, 0:16] = white

    return _encode_png(rgba)


def _point_in_closed_mesh(
    point: np.ndarray,
    verts: np.ndarray,
    tris: np.ndarray,
) -> bool:
    """3-ray majority Möller-Trumbore odd-even point-in-mesh test for closed 2-manifolds."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    s = point[None, :] - v0

    rays = (
        np.array([0.713127, 0.529713, 0.459101], dtype=np.float64),
        np.array([-0.381411, 0.812947, 0.440019], dtype=np.float64),
        np.array([0.271933, -0.449117, 0.851113], dtype=np.float64),
    )
    inside_votes = 0
    for d in rays:
        d = d / np.linalg.norm(d)
        h = np.cross(np.broadcast_to(d, e2.shape), e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-9
        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        u = f * np.einsum("ij,ij->i", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)
        q = np.cross(s, e1)
        v = f * np.einsum("j,ij->i", d, q)
        valid &= (v >= 0.0) & (u + v <= 1.0)
        t = f * np.einsum("ij,ij->i", e2, q)
        hits = int(np.sum(valid & (t > 1e-6)))
        if (hits % 2) == 1:
            inside_votes += 1
    return inside_votes >= 2


def _ortho_basis_from_axis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = axis / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    t1 = np.cross(n, ref)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    t2 /= np.linalg.norm(t2)
    return t1, t2


class TestMultiColorConnectorPairingAndNoCollision(unittest.TestCase, TestIntegrationHelpersMixin):
    """Verify 100% paired connectors, zero loose parts, and zero peg-vs-socket plastic collisions."""

    INTER_LIMB_PAIRS = (
        ("Neck Joint", "Neck Socket"),
        ("Right Shoulder Joint", "Right Shoulder Socket"),
        ("Left Shoulder Joint", "Left Shoulder Socket"),
        ("Right Hip Joint", "Right Hip Socket"),
        ("Left Hip Joint", "Left Hip Socket"),
    )

    def _assert_project_connectors_and_collisions(
        self,
        parts: list[dict[str, Any]],
        label: str,
        check_inter_limb: bool = True,
        require_all_connected: bool = True,
    ) -> dict[str, tuple[float, float, float]]:
        self.assertGreater(len(parts), 1, f"[{label}] expected multiple separated parts")
        total_male = 0
        total_female = 0
        named_males: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        named_females: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        all_pegs_male: list[tuple[dict[str, Any], dict[str, Any]]] = []
        all_pegs_female: list[tuple[dict[str, Any], dict[str, Any]]] = []

        mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for p in parts:
            self.assert_valid_mesh_data(p, label=label)
            conns = p.get("connectors") or []
            if require_all_connected:
                self.assertGreaterEqual(len(conns), 1, f"[{label}] loose unattached part: {p['part_id']}")
            mesh_cache[p["part_id"]] = (
                np.asarray(p["vertices"], dtype=np.float64),
                np.asarray(p["triangles"], dtype=np.int64),
            )
            for c in conns:
                role = c.get("role")
                if role == "male":
                    total_male += 1
                elif role == "female":
                    total_female += 1
                cname = c.get("name")
                if cname:
                    if role == "male":
                        named_males[cname] = (p, c)
                    elif role == "female":
                        named_females[cname] = (p, c)
                if c.get("type") in ("snap_peg", "dovetail") and "center_mm" in c and "radius_mm" in c and "length_mm" in c:
                    if role == "male":
                        all_pegs_male.append((p, c))
                    elif role == "female":
                        all_pegs_female.append((p, c))

        self.assertEqual(
            total_male,
            total_female,
            f"[{label}] unbalanced connectors: male={total_male} female={total_female}",
        )

        # Verify all 5 inter-limb joints are 100% paired with exact geometry
        joint_dims: dict[str, tuple[float, float, float]] = {}
        if check_inter_limb:
            for m_name, f_name in self.INTER_LIMB_PAIRS:
                self.assertIn(m_name, named_males, f"[{label}] missing male joint {m_name!r}")
                self.assertIn(f_name, named_females, f"[{label}] missing female socket {f_name!r}")
                mp, mc = named_males[m_name]
                fp, fc = named_females[f_name]
                cm = np.asarray(mc["center_mm"], dtype=np.float64)
                cf = np.asarray(fc["center_mm"], dtype=np.float64)
                am = np.asarray(mc["axis"], dtype=np.float64)
                af = np.asarray(fc["axis"], dtype=np.float64)
                self.assertLessEqual(float(np.linalg.norm(cm - cf)), 0.05, f"[{label}] {m_name} center mismatch")
                self.assertLessEqual(float(np.dot(am, af)), -0.99, f"[{label}] {m_name} axis not opposite")
                self.assertLessEqual(
                    abs(float(mc["radius_mm"]) - float(fc["radius_mm"])),
                    0.02,
                    f"[{label}] {m_name} radius mismatch: {mc['radius_mm']} vs {fc['radius_mm']}",
                )
                self.assertGreaterEqual(
                    float(fc["length_mm"]),
                    float(mc["length_mm"]),
                    f"[{label}] {m_name} female shorter than male: {fc['length_mm']} vs {mc['length_mm']}",
                )
                joint_dims[m_name] = (float(mc["radius_mm"]), float(mc["length_mm"]), float(fc["length_mm"]))

        # Verify every snap_peg / dovetail male peg sits inside its mating female cavity (0 solid collisions)
        for mp, mc in all_pegs_male:
            cm = np.asarray(mc["center_mm"], dtype=np.float64)
            am = np.asarray(mc["axis"], dtype=np.float64)
            am_u = am / np.linalg.norm(am)
            match_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
            for fp, fc in all_pegs_female:
                if fp["part_id"] == mp["part_id"] or fc.get("type") != mc.get("type"):
                    continue
                cf = np.asarray(fc["center_mm"], dtype=np.float64)
                af = np.asarray(fc["axis"], dtype=np.float64)
                if float(np.linalg.norm(cm - cf)) <= 0.05 and float(np.dot(am_u, af / np.linalg.norm(af))) <= -0.99:
                    match_pair = (fp, fc)
                    break
            self.assertIsNotNone(
                match_pair,
                f"[{label}] no mating female socket found for male {mc.get('name', mc['type'])} on {mp['part_id']}",
            )
            assert match_pair is not None
            fp, fc = match_pair
            self.assertLessEqual(abs(float(mc["radius_mm"]) - float(fc["radius_mm"])), 0.02)
            self.assertGreaterEqual(float(fc["length_mm"]), float(mc["length_mm"]))

            f_verts, f_tris = mesh_cache[fp["part_id"]]
            r_half = 0.5 * float(mc["radius_mm"])
            t1, t2 = _ortho_basis_from_axis(am_u)
            m_len = float(mc["length_mm"])
            axial_end = m_len - 0.15
            if axial_end <= 0.35:
                axial_samples = [0.5 * m_len]
            else:
                axial_samples = list(np.linspace(0.35, axial_end, 4))
            for d_ax in axial_samples:
                base_pt = cm + am_u * float(d_ax)
                for pt in (
                    base_pt,
                    base_pt + t1 * r_half,
                    base_pt - t1 * r_half,
                    base_pt + t2 * r_half,
                    base_pt - t2 * r_half,
                ):
                    self.assertFalse(
                        _point_in_closed_mesh(pt, f_verts, f_tris),
                        f"[{label}] peg {mc.get('name', mc['type'])} on {mp['part_id']} collides with solid plastic "
                        f"in {fp['part_id']} at {pt.tolist()} (d={d_ax:.2f} mm)",
                    )
        return joint_dims

    def test_all_5_presets_and_7ey7_equivalent_pairing_and_collision(self) -> None:
        for preset_id in MINECRAFT_PRESETS:
            with self.subTest(preset=preset_id):
                proj = build_minecraft_3mf_project(
                    skin_bytes=None,
                    preset_id=preset_id,
                    options={
                        "voxel_size_mm": 2.5,
                        "max_colors": 12,
                        "color_tolerance": 32.0,
                        "include_outer_layer": True,
                        "outer_layer_scale": 0.40,
                        "separate_by_color": True,
                        "articulated_limbs": True,
                        "clearance_mm": 0.20,
                        "connector_type": "auto",
                    },
                )
                self._assert_project_connectors_and_collisions(
                    proj["assembled_parts"],
                    label=f"preset:{preset_id}",
                    check_inter_limb=True,
                )

        with self.subTest(fixture="7ey7_equivalent"):
            proj = build_minecraft_3mf_project(
                skin_bytes=_make_7ey7_equivalent_skin(),
                preset_id=None,
                options={
                    "voxel_size_mm": 2.5,
                    "max_colors": 12,
                    "color_tolerance": 32.0,
                    "include_outer_layer": True,
                    "outer_layer_scale": 0.40,
                    "separate_by_color": True,
                    "articulated_limbs": True,
                    "clearance_mm": 0.20,
                    "connector_type": "auto",
                },
            )
            dims = self._assert_project_connectors_and_collisions(
                proj["assembled_parts"],
                label="7ey7_equivalent",
                check_inter_limb=True,
            )
            print("\n[7ey7_equivalent joint dims (r, L_m, L_f)]:", dims)

    def _assert_zero_exterior_holes_and_color_warp(
        self,
        skin_bytes: bytes | None,
        preset_id: str | None,
        label: str,
    ) -> None:
        from backend.minecraft_skin import (
            _build_limb_axis_nodes,
            _part_specs,
            get_preset_skins,
            parse_skin_image,
            quantize_skin_palette,
            voxelize_minecraft_character,
        )
        from backend.voxel_cad import _DIRS_6, _cell_span

        if skin_bytes is None:
            chosen = next(p for p in get_preset_skins() if p["id"] == preset_id)
            skin_bytes = base64.b64decode(chosen["png_base64"])

        opts = {
            "voxel_size_mm": 2.5,
            "max_colors": 12,
            "color_tolerance": 32.0,
            "include_outer_layer": True,
            "outer_layer_scale": 0.40,
            "separate_by_color": True,
            "articulated_limbs": True,
            "clearance_mm": 0.20,
            "connector_type": "auto",
        }
        proj = build_minecraft_3mf_project(skin_bytes=skin_bytes, preset_id=None, options=opts)
        parts = proj["assembled_parts"]

        parsed = parse_skin_image(skin_bytes)
        slim = parsed["slim_arms"]
        quant = quantize_skin_palette(
            parsed["rgba"],
            max_colors=12,
            color_tolerance=32.0,
            uv_only=True,
            slim_arms=slim,
        )
        vox = voxelize_minecraft_character(quant["rgba"], slim_arms=slim, include_outer_layer=True)
        specs = {sp["name"]: sp for sp in _part_specs(slim)}
        S = 2.5

        all_occ_union: set[tuple[int, int, int]] = set()
        for g in vox["parts_voxels"].values():
            all_occ_union.update(g.keys())

        holes: list[tuple[str, tuple[int, int, int], tuple[int, int, int], str]] = []
        wrong_colors: list[tuple[str, tuple[int, int, int], tuple[int, int, int], str, list[str]]] = []

        for limb, g in vox["parts_voxels"].items():
            an = _build_limb_axis_nodes(specs[limb], S, 0.40)
            lparts = [pt for pt in parts if pt["part_id"].startswith(limb + "_")]
            tris_data = []
            for pt in lparts:
                vs = np.asarray(pt["vertices"], dtype=np.float64)
                ts = np.asarray(pt["triangles"], dtype=np.int64)
                v0, v1, v2 = vs[ts[:, 0]], vs[ts[:, 1]], vs[ts[:, 2]]
                cr = np.cross(v1 - v0, v2 - v0)
                nlen = np.linalg.norm(cr, axis=1, keepdims=True)
                ns = np.where(nlen > 1e-12, cr / np.maximum(nlen, 1e-12), 0.0)
                tris_data.append((pt["color"], v0, v1, v2, ns))

            for (vx, vy, vz), exp_col in g.items():
                xs = _cell_span(0, vx, S, (0.0, 0.0, 0.0), an)
                ys = _cell_span(1, vy, S, (0.0, 0.0, 0.0), an)
                zs = _cell_span(2, vz, S, (0.0, 0.0, 0.0), an)
                for dx, dy, dz in _DIRS_6:
                    nb = (vx + dx, vy + dy, vz + dz)
                    # Only audit faces truly visible on the assembled whole character
                    if nb in g or nb in all_occ_union:
                        continue
                    fc = np.array([
                        xs[1] if dx > 0 else (xs[0] if dx < 0 else 0.5 * (xs[0] + xs[1])),
                        ys[1] if dy > 0 else (ys[0] if dy < 0 else 0.5 * (ys[0] + ys[1])),
                        zs[1] if dz > 0 else (zs[0] if dz < 0 else 0.5 * (zs[0] + zs[1])),
                    ])
                    fn = np.array([dx, dy, dz], dtype=np.float64)
                    found_cols: list[str] = []
                    for col, v0, v1, v2, ns in tris_data:
                        m = (ns @ fn) > 0.98
                        if not np.any(m):
                            continue
                        d0 = np.abs((v0[m] - fc) @ fn)
                        m2 = d0 < 0.05
                        if not np.any(m2):
                            continue
                        a, b, c = v0[m][m2], v1[m][m2], v2[m][m2]
                        ab = b - a
                        ac = c - a
                        ap = fc - a
                        d00 = np.einsum("ij,ij->i", ab, ab)
                        d01 = np.einsum("ij,ij->i", ab, ac)
                        d11 = np.einsum("ij,ij->i", ac, ac)
                        d20 = np.einsum("ij,ij->i", ap, ab)
                        d21 = np.einsum("ij,ij->i", ap, ac)
                        denom = d00 * d11 - d01 * d01
                        ok = denom > 1e-12
                        u = np.where(ok, (d11 * d20 - d01 * d21) / np.where(ok, denom, 1.0), -1.0)
                        w = np.where(ok, (d00 * d21 - d01 * d20) / np.where(ok, denom, 1.0), -1.0)
                        if np.any((u >= -1e-4) & (w >= -1e-4) & (u + w <= 1.0 + 1e-4)):
                            found_cols.append(col)
                    if not found_cols:
                        holes.append((limb, (vx, vy, vz), (dx, dy, dz), exp_col))
                    elif exp_col not in found_cols:
                        wrong_colors.append((limb, (vx, vy, vz), (dx, dy, dz), exp_col, found_cols))

        self.assertEqual(holes, [], f"[{label}] exterior skin holes found: {holes[:10]}")
        self.assertEqual(wrong_colors, [], f"[{label}] wrong-color exterior faces found: {wrong_colors[:10]}")

    def test_all_5_presets_and_7ey7_equivalent_zero_exterior_holes_and_color_warp(self) -> None:
        for preset_id in MINECRAFT_PRESETS:
            with self.subTest(preset=preset_id):
                self._assert_zero_exterior_holes_and_color_warp(
                    skin_bytes=None,
                    preset_id=preset_id,
                    label=f"preset:{preset_id}",
                )
        with self.subTest(fixture="7ey7_equivalent"):
            self._assert_zero_exterior_holes_and_color_warp(
                skin_bytes=_make_7ey7_equivalent_skin(),
                preset_id=None,
                label="7ey7_equivalent",
            )

    def test_7ey7_legs_slide_vertically_and_zero_loose_parts(self) -> None:
        proj = build_minecraft_3mf_project(
            skin_bytes=_make_7ey7_equivalent_skin(),
            preset_id=None,
            options={
                "voxel_size_mm": 2.5,
                "max_colors": 12,
                "color_tolerance": 32.0,
                "include_outer_layer": True,
                "outer_layer_scale": 0.40,
                "separate_by_color": True,
                "articulated_limbs": True,
                "clearance_mm": 0.20,
                "connector_type": "auto",
            },
        )
        parts = proj["assembled_parts"]
        self.assertEqual([p["part_id"] for p in parts if not p.get("connectors")], [])
        for limb in ("Right_Leg", "Left_Leg"):
            pants = next(
                p for p in parts
                if p["part_id"].startswith(limb + "_") and p["color"] == "#1A1A1A"
            )
            shoe = next(
                p for p in parts
                if p["part_id"].startswith(limb + "_") and p["color"] == "#F2F2F2" and len(p["vertices"]) > 100
            )
            # Between pants & shoe, the joint MUST be vertical ([0,0,±1]), whether snap_peg or tenon_mortise!
            leg_joint = [
                c for c in pants["connectors"]
                if c.get("name", "") not in ("Right Hip Socket", "Left Hip Socket")
                and c.get("type") in ("snap_peg", "tenon_mortise")
                and abs(round(float(c["axis"][2]))) == 1
                and round(float(c["axis"][0])) == 0
                and round(float(c["axis"][1])) == 0
            ]
            self.assertGreaterEqual(len(leg_joint), 1, f"{limb} pants missing vertical joint: {pants['connectors']}")
            shoe_vert = [
                c for c in shoe["connectors"]
                if c.get("type") in ("snap_peg", "tenon_mortise")
                and abs(round(float(c["axis"][2]))) == 1
            ]
            self.assertGreaterEqual(len(shoe_vert), 1, f"{limb} shoe missing vertical mate: {shoe['connectors']}")

    def test_all_5_studio_templates_balanced_and_manifold(self) -> None:
        templates = {t["id"]: t for t in get_studio_templates()}
        for tpl_id in STUDIO_TEMPLATES:
            with self.subTest(template=tpl_id):
                tpl = templates[tpl_id]
                scene = build_studio_scene(
                    primitives=tpl["primitives"],
                    voxels=tpl["voxels"],
                    voxel_size_mm=tpl.get("voxel_size_mm", 2.5),
                    separate_by_color=True,
                    clearance_mm=0.20,
                    connector_type="auto",
                )
                self._assert_project_connectors_and_collisions(
                    scene["assembled_parts"],
                    label=f"studio:{tpl_id}",
                    check_inter_limb=False,
                    require_all_connected=False,
                )


if __name__ == "__main__":
    unittest.main()
