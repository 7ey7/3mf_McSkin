"""3MF mesh repair, manifold validation, multi-color export, and verification.

Exports watertight right-handed Z-up millimeter 3MF archives compatible with
PrusaSlicer, Bambu Studio, OrcaSlicer, and Cura, plus color-grouped print packs
with assembly instructions and JSON manifests.
"""

from __future__ import annotations

import io
import json
import math
import re
import struct
import zipfile
from collections import defaultdict
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

import numpy as np

CORE_NS = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
MATERIAL_NS = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT_TYPES_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

CONTENT_TYPE_RELS = "application/vnd.openxmlformats-package.relationships+xml"
CONTENT_TYPE_3MF_MODEL = "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"

PLA_DENSITY_G_PER_CM3 = 1.24
EFFECTIVE_PLA_FILL_RATIO = 0.35
DEFAULT_OUTER_WALLS = 2
DEFAULT_INFILL_RATIO = 0.15
DEFAULT_NOZZLE_MM = 0.4
DEGENERATE_AREA_EPS = 1e-12
DEFAULT_COLOR = "#CCCCCC"

FDM_MATERIAL_PROFILES: dict[str, dict[str, float]] = {
    "PLA": {"density_g_cm3": 1.24, "recommended_clearance_mm": 0.20, "max_overhang_deg": 45.0},
    "PETG": {"density_g_cm3": 1.27, "recommended_clearance_mm": 0.23, "max_overhang_deg": 40.0},
    "ABS": {"density_g_cm3": 1.04, "recommended_clearance_mm": 0.22, "max_overhang_deg": 42.0},
    "ASA": {"density_g_cm3": 1.07, "recommended_clearance_mm": 0.22, "max_overhang_deg": 42.0},
    "TPU": {"density_g_cm3": 1.21, "recommended_clearance_mm": 0.14, "max_overhang_deg": 40.0},
}

_CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    f'<Types xmlns="{CONTENT_TYPES_NS}">\n'
    f'  <Default Extension="rels" ContentType="{CONTENT_TYPE_RELS}"/>\n'
    f'  <Default Extension="model" ContentType="{CONTENT_TYPE_3MF_MODEL}"/>\n'
    "</Types>\n"
)

_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    f'<Relationships xmlns="{RELS_NS}">\n'
    f'  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="{CORE_NS}"/>\n'
    "</Relationships>\n"
)


def _normalize_hex_color(value: Any) -> str:
    """Normalize #RGB, #RRGGBB, or #RRGGBBAA hex color string to uppercase #RRGGBB."""
    if not isinstance(value, str):
        raise ValueError(f"Expected hex color string, got {type(value).__name__}")
    raw = value.strip()
    if raw.startswith("#"):
        raw = raw[1:]
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    elif len(raw) == 8:
        raw = raw[:6]
    elif len(raw) != 6:
        raise ValueError(f"Invalid hex color format: {value!r}")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", raw):
        raise ValueError(f"Invalid hex color characters: {value!r}")
    return f"#{raw.upper()}"


def _fmt_num(value: float) -> str:
    """Format a float compactly for 3MF XML without scientific notation noise or -0."""
    v = float(value)
    if abs(v) < 1e-12:
        return "0"
    text = f"{v:.6f}".rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def _safe_filename(name: str, fallback: str = "color") -> str:
    """Convert a display name into a filesystem-safe lowercase token."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return cleaned or fallback


def _repair_and_clean_mesh_with_indices(
    vertices: list[list[float]] | np.ndarray,
    triangles: list[list[int]] | np.ndarray,
    quantize_digits: int = 4,
) -> tuple[list[list[float]], list[list[int]], list[int]]:
    """Repair a mesh and also return the original indices of surviving triangles."""
    if len(vertices) == 0 or len(triangles) == 0:
        return [], [], []

    verts_raw = np.asarray(vertices, dtype=np.float64)
    tris_raw = np.asarray(triangles, dtype=np.int64)

    if verts_raw.ndim != 2 or verts_raw.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {verts_raw.shape}")
    if tris_raw.ndim != 2 or tris_raw.shape[1] != 3:
        raise ValueError(f"triangles must have shape (M, 3), got {tris_raw.shape}")
    if not np.all(np.isfinite(verts_raw)):
        raise ValueError("vertices contain non-finite values (NaN or Inf)")

    n_verts = verts_raw.shape[0]
    if int(tris_raw.min()) < 0 or int(tris_raw.max()) >= n_verts:
        raise ValueError("triangle index out of range")

    # 1. Weld coincident vertices rounded to quantize_digits (default 1e-4 mm).
    key_to_welded: dict[tuple[float, float, float], int] = {}
    welded_verts: list[tuple[float, float, float]] = []
    old_to_welded: list[int] = [0] * n_verts

    for i in range(n_verts):
        x, y, z = float(verts_raw[i, 0]), float(verts_raw[i, 1]), float(verts_raw[i, 2])
        key = (
            round(x, quantize_digits) + 0.0,
            round(y, quantize_digits) + 0.0,
            round(z, quantize_digits) + 0.0,
        )
        idx = key_to_welded.get(key)
        if idx is None:
            idx = len(welded_verts)
            key_to_welded[key] = idx
            welded_verts.append((x, y, z))
        old_to_welded[i] = idx

    # 2. Remap triangle indices and drop degenerate triangles.
    welded_arr = np.asarray(welded_verts, dtype=np.float64)
    surviving_tris: list[tuple[int, int, int]] = []
    kept_indices: list[int] = []

    for t_idx in range(tris_raw.shape[0]):
        i0 = old_to_welded[int(tris_raw[t_idx, 0])]
        i1 = old_to_welded[int(tris_raw[t_idx, 1])]
        i2 = old_to_welded[int(tris_raw[t_idx, 2])]
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        v0 = welded_arr[i0]
        v1 = welded_arr[i1]
        v2 = welded_arr[i2]
        cross = np.cross(v1 - v0, v2 - v0)
        area = 0.5 * float(np.linalg.norm(cross))
        if area < DEGENERATE_AREA_EPS:
            continue
        surviving_tris.append((i0, i1, i2))
        kept_indices.append(t_idx)

    if not surviving_tris:
        return [], [], []

    # 3. Compute signed volume; if negative, flip winding on all triangles.
    tri_arr = np.asarray(surviving_tris, dtype=np.int64)
    v0s = welded_arr[tri_arr[:, 0]]
    v1s = welded_arr[tri_arr[:, 1]]
    v2s = welded_arr[tri_arr[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0s, np.cross(v1s, v2s)))) / 6.0
    if signed_vol < 0.0:
        tri_arr = tri_arr[:, [0, 2, 1]]

    # 4. Compact unused vertices in deterministic order of appearance.
    used_map: dict[int, int] = {}
    clean_verts: list[list[float]] = []
    clean_tris: list[list[int]] = []

    for row in tri_arr:
        remapped: list[int] = []
        for old_i in (int(row[0]), int(row[1]), int(row[2])):
            new_i = used_map.get(old_i)
            if new_i is None:
                new_i = len(clean_verts)
                used_map[old_i] = new_i
                vx, vy, vz = welded_verts[old_i]
                clean_verts.append([float(vx), float(vy), float(vz)])
            remapped.append(new_i)
        clean_tris.append(remapped)

    return clean_verts, clean_tris, kept_indices


def repair_and_clean_mesh(
    vertices: list[list[float]] | np.ndarray,
    triangles: list[list[int]] | np.ndarray,
    quantize_digits: int = 4,
) -> tuple[list[list[float]], list[list[int]]]:
    """Weld coincident vertices, drop degenerate faces, ensure positive signed volume, and compact."""
    clean_verts, clean_tris, _ = _repair_and_clean_mesh_with_indices(
        vertices, triangles, quantize_digits=quantize_digits
    )
    return clean_verts, clean_tris


def estimate_fdm_effective_volume_mm3(
    volume_mm3: float,
    surface_area_mm2: float,
    min_bbox_dim_mm: float | None = None,
    nozzle_mm: float = DEFAULT_NOZZLE_MM,
    outer_walls: int = DEFAULT_OUTER_WALLS,
    infill_ratio: float = DEFAULT_INFILL_RATIO,
) -> float:
    """Estimate printed filament volume (mm^3) for N outer walls + infill_ratio."""
    vol = max(0.0, float(volume_mm3))
    if vol <= 0.0:
        return 0.0
    infill = max(0.0, min(1.0, float(infill_ratio)))
    t_shell = max(0.0, float(outer_walls)) * max(0.05, float(nozzle_mm))
    if t_shell <= 0.0:
        return vol * infill
    if min_bbox_dim_mm is not None and float(min_bbox_dim_mm) <= 2.0 * t_shell:
        inner_ratio = 0.0
    elif surface_area_mm2 <= 0.0:
        inner_ratio = 1.0
    else:
        r_h = (3.0 * vol) / float(surface_area_mm2)
        inner_ratio = max(0.0, 1.0 - t_shell / r_h) ** 3
    return vol * (1.0 - (1.0 - infill) * inner_ratio)


def validate_mesh_manifold(
    vertices: list[list[float]] | np.ndarray,
    triangles: list[list[int]] | np.ndarray,
    nozzle_mm: float = DEFAULT_NOZZLE_MM,
    outer_walls: int = DEFAULT_OUTER_WALLS,
    infill_ratio: float = DEFAULT_INFILL_RATIO,
    density_g_cm3: float = PLA_DENSITY_G_PER_CM3,
) -> dict[str, Any]:
    """Validate watertightness, orientable 2-manifoldness, signed volume, bbox, and PLA weights."""
    verts = np.asarray(vertices, dtype=np.float64) if len(vertices) > 0 else np.empty((0, 3), dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64) if len(triangles) > 0 else np.empty((0, 3), dtype=np.int64)

    if verts.size > 0 and (verts.ndim != 2 or verts.shape[1] != 3):
        raise ValueError(f"vertices must have shape (N, 3), got {verts.shape}")
    if tris.size > 0 and (tris.ndim != 2 or tris.shape[1] != 3):
        raise ValueError(f"triangles must have shape (M, 3), got {tris.shape}")

    if verts.shape[0] > 0:
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        vsize = vmax - vmin
        bbox_mm = {
            "min": [float(vmin[0]), float(vmin[1]), float(vmin[2])],
            "max": [float(vmax[0]), float(vmax[1]), float(vmax[2])],
            "size": [float(vsize[0]), float(vsize[1]), float(vsize[2])],
        }
    else:
        bbox_mm = {
            "min": [0.0, 0.0, 0.0],
            "max": [0.0, 0.0, 0.0],
            "size": [0.0, 0.0, 0.0],
        }

    directed_counts: dict[tuple[int, int], int] = defaultdict(int)
    undirected_counts: dict[tuple[int, int], int] = defaultdict(int)
    degenerate_triangles = 0
    signed_volume_mm3 = 0.0
    surface_area_mm2 = 0.0

    n_verts = verts.shape[0]
    for t_idx in range(tris.shape[0]):
        i0, i1, i2 = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            raise ValueError(f"Triangle {t_idx} references out-of-range vertex index")

        if i0 == i1 or i1 == i2 or i2 == i0:
            degenerate_triangles += 1
            continue

        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        cross = np.cross(v1 - v0, v2 - v0)
        area = 0.5 * float(np.linalg.norm(cross))
        if area < DEGENERATE_AREA_EPS:
            degenerate_triangles += 1
        else:
            surface_area_mm2 += area

        signed_volume_mm3 += float(np.dot(v0, np.cross(v1, v2))) / 6.0

        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            directed_counts[(u, v)] += 1
            e = (u, v) if u < v else (v, u)
            undirected_counts[e] += 1

    boundary_edges = 0
    non_manifold_edges = 0
    duplicate_half_edges = sum(1 for c in directed_counts.values() if c > 1)

    for (a, b), count in undirected_counts.items():
        if count == 1:
            boundary_edges += 1
        elif (
            count > 2
            or directed_counts.get((a, b), 0) > 1
            or directed_counts.get((b, a), 0) > 1
        ):
            non_manifold_edges += 1

    tri_count = int(tris.shape[0])
    is_orientable_manifold = non_manifold_edges == 0 and duplicate_half_edges == 0
    is_watertight = (
        boundary_edges == 0
        and non_manifold_edges == 0
        and tri_count >= 4
        and signed_volume_mm3 > 0.0
    )

    vol_pos = max(0.0, signed_volume_mm3)
    min_bbox_dim = min(bbox_mm["size"]) if verts.shape[0] > 0 else 0.0
    eff_vol_mm3 = estimate_fdm_effective_volume_mm3(
        vol_pos,
        surface_area_mm2,
        min_bbox_dim_mm=min_bbox_dim,
        nozzle_mm=nozzle_mm,
        outer_walls=outer_walls,
        infill_ratio=infill_ratio,
    )
    solid_weight_g = (vol_pos / 1000.0) * float(density_g_cm3)
    estimated_weight_g = (eff_vol_mm3 / 1000.0) * float(density_g_cm3)

    return {
        "is_watertight": bool(is_watertight),
        "is_orientable_manifold": bool(is_orientable_manifold),
        "boundary_edges": int(boundary_edges),
        "non_manifold_edges": int(non_manifold_edges),
        "degenerate_triangles": int(degenerate_triangles),
        "signed_volume_mm3": float(signed_volume_mm3),
        "surface_area_mm2": float(surface_area_mm2),
        "effective_volume_mm3": float(eff_vol_mm3),
        "bbox_mm": bbox_mm,
        "estimated_weight_g": float(estimated_weight_g),
        "solid_weight_g": float(solid_weight_g),
    }


def _mesh_bounds(vertices: list[list[float]]) -> tuple[float, float, float, float, float, float]:
    """Return (min_x, max_x, min_y, max_y, min_z, max_z) for non-empty vertex list."""
    arr = np.asarray(vertices, dtype=np.float64)
    vmin = arr.min(axis=0)
    vmax = arr.max(axis=0)
    return (
        float(vmin[0]),
        float(vmax[0]),
        float(vmin[1]),
        float(vmax[1]),
        float(vmin[2]),
        float(vmax[2]),
    )


def export_3mf_bytes(
    parts: list[dict[str, Any]],
    mode: str = "assembled",
    title: str = "PrintForge Model",
    bed_size_mm: tuple[float, float] = (220.0, 220.0),
) -> bytes:
    """Export MeshData parts to an in-memory multi-color .3mf archive."""
    if not parts:
        raise ValueError("Cannot export empty parts list to 3MF")
    if mode not in ("assembled", "separated"):
        raise ValueError(f"Unsupported export mode: {mode!r} (expected 'assembled' or 'separated')")
    if len(bed_size_mm) != 2:
        raise ValueError("bed_size_mm must be a (width_mm, depth_mm) pair")
    bed_w, bed_d = float(bed_size_mm[0]), float(bed_size_mm[1])
    if bed_w <= 0.0 or bed_d <= 0.0 or not math.isfinite(bed_w) or not math.isfinite(bed_d):
        raise ValueError(f"bed_size_mm must be positive finite numbers, got {bed_size_mm!r}")

    color_to_idx: dict[str, int] = {}
    color_names: list[tuple[str, str]] = []

    def _register_color(hex_val: str, display_name: str | None = None) -> int:
        norm = _normalize_hex_color(hex_val)
        idx = color_to_idx.get(norm)
        if idx is None:
            idx = len(color_names)
            color_to_idx[norm] = idx
            label = display_name.strip() if isinstance(display_name, str) and display_name.strip() else norm
            color_names.append((norm, label))
        return idx

    prepared_parts: list[dict[str, Any]] = []
    for p_idx, part in enumerate(parts):
        part_name = str(part.get("name") or part.get("part_id") or f"Part {p_idx + 1}")
        raw_color = part.get("color", DEFAULT_COLOR)
        if raw_color is None:
            raw_color = DEFAULT_COLOR
        norm_color = _normalize_hex_color(raw_color)
        c_idx = _register_color(norm_color, part.get("color_name"))

        raw_verts = part.get("vertices") or []
        raw_tris = part.get("triangles") or []
        clean_verts, clean_tris, kept_indices = _repair_and_clean_mesh_with_indices(
            raw_verts, raw_tris
        )
        if not clean_verts or not clean_tris:
            raise ValueError(f"Part {part_name!r} has no valid triangles after mesh repair")

        raw_tri_colors = part.get("triangle_colors")
        tri_color_indices: list[int] | None = None
        if raw_tri_colors is not None:
            if len(raw_tri_colors) != len(raw_tris):
                raise ValueError(
                    f"Part {part_name!r} triangle_colors length ({len(raw_tri_colors)}) "
                    f"does not match triangles length ({len(raw_tris)})"
                )
            tri_color_indices = [
                _register_color(raw_tri_colors[orig_i]) for orig_i in kept_indices
            ]

        bounds = _mesh_bounds(clean_verts)
        prepared_parts.append(
            {
                "obj_id": p_idx + 2,  # id="1" is reserved for <basematerials>
                "name": part_name,
                "color_idx": c_idx,
                "vertices": clean_verts,
                "triangles": clean_tris,
                "tri_color_indices": tri_color_indices,
                "bounds": bounds,
            }
        )

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<model unit="millimeter" xml:lang="en-US" xmlns="{CORE_NS}" '
            f'xmlns:m="{MATERIAL_NS}">'
        ),
        f'  <metadata name="Title">{escape(str(title))}</metadata>',
        '  <metadata name="Application">PrintForge 3D Studio</metadata>',
        "  <resources>",
        '    <basematerials id="1">',
    ]

    for norm_hex, label in color_names:
        lines.append(
            f'      <base name={quoteattr(label)} displaycolor="{norm_hex}FF"/>'
        )
    lines.append("    </basematerials>")

    for p in prepared_parts:
        lines.append(
            f'    <object id="{p["obj_id"]}" name={quoteattr(p["name"])} '
            f'type="model" pid="1" pindex="{p["color_idx"]}">'
        )
        lines.append("      <mesh>")
        lines.append("        <vertices>")
        for vx, vy, vz in p["vertices"]:
            lines.append(
                f'          <vertex x="{_fmt_num(vx)}" y="{_fmt_num(vy)}" z="{_fmt_num(vz)}"/>'
            )
        lines.append("        </vertices>")
        lines.append("        <triangles>")
        tri_c_indices = p["tri_color_indices"]
        if tri_c_indices is not None:
            for (v1, v2, v3), c_i in zip(p["triangles"], tri_c_indices):
                lines.append(
                    f'          <triangle v1="{v1}" v2="{v2}" v3="{v3}" pid="1" pindex="{c_i}"/>'
                )
        else:
            for v1, v2, v3 in p["triangles"]:
                lines.append(f'          <triangle v1="{v1}" v2="{v2}" v3="{v3}"/>')
        lines.append("        </triangles>")
        lines.append("      </mesh>")
        lines.append("    </object>")

    all_min_x = min(p["bounds"][0] for p in prepared_parts)
    all_max_x = max(p["bounds"][1] for p in prepared_parts)
    all_min_y = min(p["bounds"][2] for p in prepared_parts)
    all_max_y = max(p["bounds"][3] for p in prepared_parts)
    all_min_z = min(p["bounds"][4] for p in prepared_parts)

    bed_cx = bed_w / 2.0
    bed_cy = bed_d / 2.0
    layout_tx = bed_cx - 0.5 * (all_min_x + all_max_x)
    layout_ty = bed_cy - 0.5 * (all_min_y + all_max_y)

    if mode == "assembled" and len(prepared_parts) > 1:
        parent_id = len(prepared_parts) + 2
        lines.append(
            f'    <object id="{parent_id}" name={quoteattr(str(title))} type="model">'
        )
        lines.append("      <components>")
        for p in prepared_parts:
            lines.append(f'        <component objectid="{p["obj_id"]}"/>')
        lines.append("      </components>")
        lines.append("    </object>")
        lines.append("  </resources>")
        lines.append("  <build>")
        tz = -all_min_z
        lines.append(
            f'    <item objectid="{parent_id}" '
            f'transform="1 0 0 0 1 0 0 0 1 {_fmt_num(layout_tx)} {_fmt_num(layout_ty)} {_fmt_num(tz)}"/>'
        )
        lines.append("  </build>")
    else:
        lines.append("  </resources>")
        lines.append("  <build>")
        for p in prepared_parts:
            tz = -p["bounds"][4]
            lines.append(
                f'    <item objectid="{p["obj_id"]}" '
                f'transform="1 0 0 0 1 0 0 0 1 {_fmt_num(layout_tx)} {_fmt_num(layout_ty)} {_fmt_num(tz)}"/>'
            )
        lines.append("  </build>")

    lines.append("</model>")
    model_xml = ("\n".join(lines) + "\n").encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML.encode("utf-8"))
        zf.writestr("_rels/.rels", _RELS_XML.encode("utf-8"))
        zf.writestr("3D/3dmodel.model", model_xml)
    return buf.getvalue()


def _pack_color_group_parts(
    group_parts: list[dict[str, Any]],
    bed_size_mm: tuple[float, float],
    spacing_mm: float = 6.0,
) -> list[dict[str, Any]]:
    """Return copies of parts compactly shelf-packed on Z=0 with no XY overlap."""
    prepared: list[tuple[dict[str, Any], list[list[float]], list[list[int]], tuple[float, ...], float, float]] = []
    for part in group_parts:
        clean_verts, clean_tris, kept_idx = _repair_and_clean_mesh_with_indices(
            part.get("vertices") or [],
            part.get("triangles") or [],
        )
        if not clean_verts or not clean_tris:
            raise ValueError(
                f"Part {part.get('name') or part.get('part_id')!r} has no valid geometry"
            )
        bounds = _mesh_bounds(clean_verts)
        size_x = bounds[1] - bounds[0]
        size_y = bounds[3] - bounds[2]

        part_copy = dict(part)
        if part.get("triangle_colors") is not None:
            raw_tc = part["triangle_colors"]
            part_copy["triangle_colors"] = [raw_tc[i] for i in kept_idx]
        prepared.append((part_copy, clean_verts, clean_tris, bounds, size_x, size_y))

    # Largest footprint first for tighter packing.
    prepared.sort(key=lambda item: (item[4] * item[5], item[4], item[5]), reverse=True)

    total_area = sum((w + spacing_mm) * (d + spacing_mm) for _, _, _, _, w, d in prepared)
    max_part_w = max(w for _, _, _, _, w, _ in prepared)
    bed_w = float(bed_size_mm[0])
    target_row_w = max(max_part_w, min(max(bed_w - 2.0 * spacing_mm, max_part_w), math.sqrt(total_area) * 1.25))

    packed: list[dict[str, Any]] = []
    cursor_x = 0.0
    cursor_y = 0.0
    row_height = 0.0

    for part_copy, verts, tris, bounds, w, d in prepared:
        if cursor_x > 0.0 and cursor_x + w > target_row_w:
            cursor_x = 0.0
            cursor_y += row_height + spacing_mm
            row_height = 0.0

        min_x, _, min_y, _, min_z, _ = bounds
        dx = cursor_x - min_x
        dy = cursor_y - min_y
        dz = -min_z

        shifted_verts = [[vx + dx, vy + dy, vz + dz] for vx, vy, vz in verts]
        part_copy["vertices"] = shifted_verts
        part_copy["triangles"] = tris
        packed.append(part_copy)

        cursor_x += w + spacing_mm
        row_height = max(row_height, d)

    return packed


def export_color_pack_zip(
    parts: list[dict[str, Any]],
    title: str = "PrintForge Model",
    bed_size_mm: tuple[float, float] = (220.0, 220.0),
) -> bytes:
    """Export parts grouped by color into per-color separated 3MF files, guide, and manifest."""
    if not parts:
        raise ValueError("Cannot export empty parts list to color pack ZIP")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for part in parts:
        raw_color = part.get("color", DEFAULT_COLOR)
        norm_color = _normalize_hex_color(DEFAULT_COLOR if raw_color is None else raw_color)
        grouped[norm_color].append(part)

    sorted_colors = sorted(grouped.keys())
    used_filenames: set[str] = set()
    color_entries: list[dict[str, Any]] = []
    all_clearances: set[float] = set()
    generated_files: list[tuple[str, bytes]] = []

    total_volume_mm3 = 0.0
    total_solid_g = 0.0
    total_est_g = 0.0

    for idx, norm_color in enumerate(sorted_colors, start=1):
        group_parts = grouped[norm_color]
        raw_color_name = next(
            (
                str(p["color_name"]).strip()
                for p in group_parts
                if isinstance(p.get("color_name"), str) and p["color_name"].strip()
            ),
            norm_color,
        )
        # Strip trailing hex suffix like " (#00A8AF)" for cleaner filename if present.
        base_label = re.sub(r"\s*\(#[0-9a-fA-F]{3,8}\)\s*$", "", raw_color_name).strip()
        safe_name = _safe_filename(base_label, fallback=norm_color.lstrip("#").lower())
        filename = f"{idx:02d}_{safe_name}.3mf"
        if filename in used_filenames:
            filename = f"{idx:02d}_{safe_name}_{norm_color.lstrip('#').lower()}.3mf"
        used_filenames.add(filename)

        packed_parts = _pack_color_group_parts(group_parts, bed_size_mm=bed_size_mm, spacing_mm=6.0)
        threemf_bytes = export_3mf_bytes(
            packed_parts,
            mode="separated",
            title=f"{title} - {raw_color_name}",
            bed_size_mm=bed_size_mm,
        )
        generated_files.append((filename, threemf_bytes))

        group_volume = 0.0
        group_solid_g = 0.0
        group_est_g = 0.0
        group_clearances: set[float] = set()
        part_ids: list[str] = []
        part_names: list[str] = []

        for p in packed_parts:
            stats = validate_mesh_manifold(p["vertices"], p["triangles"])
            vol = max(0.0, float(stats["signed_volume_mm3"]))
            group_volume += vol
            group_solid_g += float(stats["solid_weight_g"])
            group_est_g += float(stats["estimated_weight_g"])
            part_ids.append(str(p.get("part_id", "")))
            part_names.append(str(p.get("name") or p.get("part_id") or "Part"))

            for conn in p.get("connectors") or []:
                clr = conn.get("clearance_mm")
                if isinstance(clr, (int, float)) and math.isfinite(clr):
                    rounded_clr = round(float(clr), 4)
                    group_clearances.add(rounded_clr)
                    all_clearances.add(rounded_clr)

        total_volume_mm3 += group_volume
        total_solid_g += group_solid_g
        total_est_g += group_est_g

        color_entries.append(
            {
                "index": idx,
                "color": norm_color,
                "color_name": raw_color_name,
                "filename": filename,
                "part_count": len(packed_parts),
                "part_ids": part_ids,
                "part_names": part_names,
                "volume_mm3": round(group_volume, 3),
                "solid_weight_g": round(group_solid_g, 3),
                "estimated_weight_g": round(group_est_g, 3),
                "connector_clearances_mm": sorted(group_clearances),
            }
        )

    file_list = [name for name, _ in generated_files] + ["ASSEMBLY_GUIDE.txt", "manifest.json"]
    manifest = {
        "title": str(title),
        "bed_size_mm": [float(bed_size_mm[0]), float(bed_size_mm[1])],
        "total_colors": len(color_entries),
        "total_parts": len(parts),
        "total_volume_mm3": round(total_volume_mm3, 3),
        "total_solid_weight_g": round(total_solid_g, 3),
        "total_estimated_weight_g": round(total_est_g, 3),
        "connector_clearances_mm": sorted(all_clearances),
        "files": file_list,
        "colors": color_entries,
    }

    guide_lines = [
        f"PRINTFORGE 3D STUDIO - COLOR PACK ASSEMBLY GUIDE",
        "=" * 54,
        f"Model: {title}",
        f"Build Plate: {bed_size_mm[0]:g} x {bed_size_mm[1]:g} mm",
        f"Total Parts: {len(parts)}",
        f"Total Filament Colors: {len(color_entries)}",
        f"Total Volume: {total_volume_mm3:.2f} mm^3",
        f"Estimated Print Weight (2 walls, 15% infill PLA): {total_est_g:.2f} g (solid: {total_solid_g:.2f} g)",
        "",
        "FILAMENT SWAP / COLOR PLATE TABLE",
        "-" * 54,
    ]
    for entry in color_entries:
        clr_str = (
            ", ".join(f"{c:.2f} mm" for c in entry["connector_clearances_mm"])
            if entry["connector_clearances_mm"]
            else "none specified"
        )
        guide_lines.extend(
            [
                f"[{entry['index']:02d}] {entry['filename']}",
                f"     Color: {entry['color_name']} ({entry['color']})",
                f"     Parts ({entry['part_count']}): {', '.join(entry['part_names'])}",
                f"     Volume: {entry['volume_mm3']:.2f} mm^3 | Est. PLA: {entry['estimated_weight_g']:.2f} g",
                f"     Connector Clearances: {clr_str}",
            ]
        )

    guide_lines.extend(
        [
            "",
            "CONNECTOR CLEARANCES SUMMARY",
            "-" * 54,
            (
                "Configured clearances: "
                + ", ".join(f"{c:.2f} mm" for c in sorted(all_clearances))
                if all_clearances
                else "No mechanical connector clearances recorded on input parts."
            ),
            "",
            "GLUE-FREE ASSEMBLY TIPS",
            "-" * 54,
            "1. Print each numbered .3mf plate separately using the listed filament color.",
            "2. Recommended baseline settings: 0.20 mm layer height, 2 outer walls, 15% gyroid infill.",
            "3. Enable slight elephant's foot compensation (0.10-0.15 mm) so base sockets stay true.",
            "4. Remove brims cleanly and test-fit male pegs / dovetails before final snap-in.",
            "5. Align chamfered entry tips straight into their mating sockets and press evenly until seated.",
            "6. If a snap fit feels tight on your printer, lightly deburr the lead-in edge or reprint",
            "   with +0.05 mm clearance.",
            "",
        ]
    )
    guide_text = "\n".join(guide_lines).encode("utf-8")
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in generated_files:
            zf.writestr(fname, content)
        zf.writestr("ASSEMBLY_GUIDE.txt", guide_text)
        zf.writestr("manifest.json", manifest_bytes)
    return buf.getvalue()


def parse_and_verify_3mf(data: bytes) -> dict[str, Any]:
    """Parse .3mf bytes and verify ZIP structure, XML namespaces, colors, and mesh manifoldness."""
    errors: list[str] = []
    colors: list[str] = []
    objects: list[dict[str, Any]] = []
    build_item_count = 0

    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        return {
            "valid": False,
            "object_count": 0,
            "build_item_count": 0,
            "colors": [],
            "all_watertight": False,
            "objects": [],
            "errors": ["Input data is empty or not bytes"],
        }

    try:
        zf = zipfile.ZipFile(io.BytesIO(data), mode="r")
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        return {
            "valid": False,
            "object_count": 0,
            "build_item_count": 0,
            "colors": [],
            "all_watertight": False,
            "objects": [],
            "errors": [f"Invalid ZIP archive: {exc}"],
        }

    with zf:
        names = set(zf.namelist())
        required_entries = ("[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model")
        for entry in required_entries:
            if entry not in names:
                errors.append(f"Missing required 3MF archive entry: {entry}")

        # Verify [Content_Types].xml
        if "[Content_Types].xml" in names:
            try:
                ct_root = ET.fromstring(zf.read("[Content_Types].xml"))
                ext_map: dict[str, str] = {}
                for child in ct_root:
                    if child.tag.endswith("Default"):
                        ext = child.attrib.get("Extension", "").lower()
                        ctype = child.attrib.get("ContentType", "")
                        ext_map[ext] = ctype
                if ext_map.get("rels") != CONTENT_TYPE_RELS:
                    errors.append("Missing or invalid 'rels' content type in [Content_Types].xml")
                if ext_map.get("model") != CONTENT_TYPE_3MF_MODEL:
                    errors.append("Missing or invalid 'model' content type in [Content_Types].xml")
            except ET.ParseError as exc:
                errors.append(f"Malformed [Content_Types].xml: {exc}")

        # Verify _rels/.rels
        if "_rels/.rels" in names:
            try:
                rels_root = ET.fromstring(zf.read("_rels/.rels"))
                found_model_rel = False
                for child in rels_root:
                    if child.tag.endswith("Relationship"):
                        target = child.attrib.get("Target", "").lstrip("/")
                        rel_type = child.attrib.get("Type", "")
                        if target == "3D/3dmodel.model" and rel_type == CORE_NS:
                            found_model_rel = True
                            break
                if not found_model_rel:
                    errors.append("Missing required model relationship in _rels/.rels")
            except ET.ParseError as exc:
                errors.append(f"Malformed _rels/.rels: {exc}")

        # Verify 3D/3dmodel.model
        if "3D/3dmodel.model" in names:
            raw_model_bytes = zf.read("3D/3dmodel.model")
            raw_model_text = raw_model_bytes.decode("utf-8", errors="replace")
            try:
                model_root = ET.fromstring(raw_model_bytes)
            except ET.ParseError as exc:
                errors.append(f"Malformed 3D/3dmodel.model: {exc}")
                model_root = None

            if model_root is not None:
                expected_root_tag = f"{{{CORE_NS}}}model"
                if model_root.tag != expected_root_tag:
                    errors.append(
                        f"Unexpected model root tag {model_root.tag!r} (expected {expected_root_tag!r})"
                    )
                if f'xmlns:m="{MATERIAL_NS}"' not in raw_model_text and f"xmlns:m='{MATERIAL_NS}'" not in raw_model_text:
                    errors.append(f"Missing material namespace declaration xmlns:m={MATERIAL_NS!r}")

                ns = {"c": CORE_NS}
                resources_el = model_root.find("c:resources", ns)
                if resources_el is None:
                    errors.append("Missing <resources> element in 3D/3dmodel.model")
                else:
                    # Parse <basematerials>
                    color_lookup: dict[tuple[str, int], str] = {}
                    seen_colors: set[str] = set()
                    for bm_el in resources_el.findall("c:basematerials", ns):
                        bm_id = bm_el.attrib.get("id", "")
                        for idx, base_el in enumerate(bm_el.findall("c:base", ns)):
                            raw_disp = base_el.attrib.get("displaycolor", "")
                            try:
                                norm_hex = _normalize_hex_color(raw_disp)
                            except ValueError:
                                errors.append(
                                    f"Invalid displaycolor {raw_disp!r} in basematerials id={bm_id!r}"
                                )
                                continue
                            color_lookup[(bm_id, idx)] = norm_hex
                            if norm_hex not in seen_colors:
                                seen_colors.add(norm_hex)
                                colors.append(norm_hex)

                    all_object_ids: set[str] = set()
                    component_refs: list[tuple[str, str]] = []

                    for obj_el in resources_el.findall("c:object", ns):
                        obj_id = obj_el.attrib.get("id", "")
                        obj_name = obj_el.attrib.get("name", "")
                        all_object_ids.add(obj_id)

                        obj_pid = obj_el.attrib.get("pid")
                        obj_pindex = obj_el.attrib.get("pindex")
                        obj_color: str | None = None
                        if obj_pid is not None and obj_pindex is not None:
                            try:
                                obj_color = color_lookup.get((obj_pid, int(obj_pindex)))
                            except ValueError:
                                errors.append(f"Invalid pindex {obj_pindex!r} on object id={obj_id!r}")

                        components_el = obj_el.find("c:components", ns)
                        if components_el is not None:
                            for comp_el in components_el.findall("c:component", ns):
                                ref_id = comp_el.attrib.get("objectid", "")
                                component_refs.append((obj_id, ref_id))

                        mesh_el = obj_el.find("c:mesh", ns)
                        if mesh_el is None:
                            continue

                        verts: list[list[float]] = []
                        verts_el = mesh_el.find("c:vertices", ns)
                        if verts_el is not None:
                            for v_el in verts_el.findall("c:vertex", ns):
                                try:
                                    verts.append(
                                        [
                                            float(v_el.attrib["x"]),
                                            float(v_el.attrib["y"]),
                                            float(v_el.attrib["z"]),
                                        ]
                                    )
                                except (KeyError, ValueError) as exc:
                                    errors.append(f"Invalid vertex in object id={obj_id!r}: {exc}")

                        tris: list[list[int]] = []
                        tri_colors: list[str] = []
                        has_tri_colors = False
                        tris_el = mesh_el.find("c:triangles", ns)
                        if tris_el is not None:
                            for t_el in tris_el.findall("c:triangle", ns):
                                try:
                                    tris.append(
                                        [
                                            int(t_el.attrib["v1"]),
                                            int(t_el.attrib["v2"]),
                                            int(t_el.attrib["v3"]),
                                        ]
                                    )
                                except (KeyError, ValueError) as exc:
                                    errors.append(f"Invalid triangle in object id={obj_id!r}: {exc}")
                                    continue

                                t_pid = t_el.attrib.get("pid")
                                t_pindex = t_el.attrib.get("pindex")
                                if t_pid is not None and t_pindex is not None:
                                    has_tri_colors = True
                                    try:
                                        tc = color_lookup.get((t_pid, int(t_pindex)), obj_color or "")
                                    except ValueError:
                                        tc = ""
                                    tri_colors.append(tc)
                                elif obj_color is not None:
                                    tri_colors.append(obj_color)

                        try:
                            validation = validate_mesh_manifold(verts, tris)
                        except ValueError as exc:
                            errors.append(f"Mesh validation error in object id={obj_id!r}: {exc}")
                            validation = {
                                "is_watertight": False,
                                "is_orientable_manifold": False,
                                "boundary_edges": 0,
                                "non_manifold_edges": 0,
                                "degenerate_triangles": 0,
                                "signed_volume_mm3": 0.0,
                                "surface_area_mm2": 0.0,
                                "effective_volume_mm3": 0.0,
                                "bbox_mm": {
                                    "min": [0.0, 0.0, 0.0],
                                    "max": [0.0, 0.0, 0.0],
                                    "size": [0.0, 0.0, 0.0],
                                },
                                "estimated_weight_g": 0.0,
                                "solid_weight_g": 0.0,
                            }

                        objects.append(
                            {
                                "id": obj_id,
                                "name": obj_name,
                                "color": obj_color,
                                "vertex_count": len(verts),
                                "triangle_count": len(tris),
                                "has_triangle_colors": has_tri_colors,
                                "triangle_colors": tri_colors if has_tri_colors else None,
                                "validation": validation,
                            }
                        )

                    for parent_id, ref_id in component_refs:
                        if ref_id not in all_object_ids:
                            errors.append(
                                f"Component in object id={parent_id!r} references missing object id={ref_id!r}"
                            )

                build_el = model_root.find("c:build", ns)
                if build_el is None:
                    errors.append("Missing <build> element in 3D/3dmodel.model")
                else:
                    items = build_el.findall("c:item", ns)
                    build_item_count = len(items)
                    valid_obj_ids = (
                        {o.attrib.get("id", "") for o in resources_el.findall("c:object", ns)}
                        if resources_el is not None
                        else set()
                    )
                    for item_el in items:
                        ref_id = item_el.attrib.get("objectid", "")
                        if ref_id not in valid_obj_ids:
                            errors.append(f"Build item references missing object id={ref_id!r}")

    all_watertight = bool(objects) and all(o["validation"]["is_watertight"] for o in objects)
    valid = (len(errors) == 0) and (len(objects) > 0) and (build_item_count > 0)

    return {
        "valid": bool(valid),
        "object_count": len(objects),
        "build_item_count": build_item_count,
        "colors": colors,
        "all_watertight": bool(all_watertight),
        "objects": objects,
        "errors": errors,
    }


def analyze_fdm_dfm(
    print_bed_parts: list[dict[str, Any]],
    nozzle_mm: float = 0.4,
    layer_height_mm: float = 0.2,
    material: str = "PLA",
) -> dict[str, Any]:
    """Run GemCAD-style FDM Additive DFM checks on bed-oriented parts."""
    mat_raw = material.strip().upper() if isinstance(material, str) else "PLA"
    mat_key = mat_raw if mat_raw in FDM_MATERIAL_PROFILES else "PLA"
    profile = FDM_MATERIAL_PROFILES[mat_key]

    try:
        nozzle_val = float(nozzle_mm)
        if not math.isfinite(nozzle_val):
            nozzle_val = 0.4
    except (TypeError, ValueError):
        nozzle_val = 0.4
    nozzle_clamped = min(1.2, max(0.15, nozzle_val))

    try:
        layer_val = float(layer_height_mm)
        if not math.isfinite(layer_val):
            layer_val = 0.2
    except (TypeError, ValueError):
        layer_val = 0.2
    layer_clamped = min(0.6, max(0.05, layer_val))

    min_wall_target_mm = round(3.0 * nozzle_clamped, 2)
    max_overhang_deg = float(profile["max_overhang_deg"])
    overhang_nz_limit = -math.cos(math.radians(max_overhang_deg))
    overhang_z_exempt = max(0.45, 2.0 * layer_clamped)

    total_parts = len(print_bed_parts)
    support_free_parts = 0
    overhang_warning_count = 0
    thin_feature_count = 0
    brim_recommended_count = 0
    max_overhang_pct = 0.0
    min_bed_contact_mm2 = float("inf")
    warnings: list[str] = []

    for idx, part in enumerate(print_bed_parts):
        part_name = str(part.get("name") or part.get("part_id") or f"Part {idx + 1}")
        raw_verts = part.get("vertices") or []
        raw_tris = part.get("triangles") or []

        if len(raw_verts) == 0 or len(raw_tris) == 0:
            bed_contact_area_mm2 = 0.0
            unsupported_overhang_area_mm2 = 0.0
            overhang_fraction = 0.0
            min_xy_mm = 0.0
            volume_mm3 = 0.0
        else:
            verts = np.asarray(raw_verts, dtype=np.float64)
            tris = np.asarray(raw_tris, dtype=np.int64)
            v0 = verts[tris[:, 0]]
            v1 = verts[tris[:, 1]]
            v2 = verts[tris[:, 2]]
            cross = np.cross(v1 - v0, v2 - v0)
            dbl_areas = np.linalg.norm(cross, axis=1)
            areas = 0.5 * dbl_areas
            valid_mask = dbl_areas > DEGENERATE_AREA_EPS

            nz = np.zeros(tris.shape[0], dtype=np.float64)
            nz[valid_mask] = cross[valid_mask, 2] / dbl_areas[valid_mask]

            min_z = float(verts[:, 2].min())
            bbox_size = verts.max(axis=0) - verts.min(axis=0)
            min_xy_mm = min(float(bbox_size[0]), float(bbox_size[1]))

            max_tri_z = np.maximum.reduce([v0[:, 2], v1[:, 2], v2[:, 2]])
            centroid_z = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0

            bed_mask = valid_mask & (nz < -0.95) & (max_tri_z <= min_z + 0.15)
            bed_contact_area_mm2 = float(areas[bed_mask].sum())

            overhang_mask = (
                valid_mask
                & (nz < overhang_nz_limit)
                & (centroid_z > min_z + overhang_z_exempt)
            )
            unsupported_overhang_area_mm2 = float(areas[overhang_mask].sum())

            total_area_mm2 = float(areas[valid_mask].sum())
            overhang_fraction = unsupported_overhang_area_mm2 / max(total_area_mm2, 1e-6)
            volume_mm3 = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0)

        max_overhang_pct = max(max_overhang_pct, overhang_fraction * 100.0)
        min_bed_contact_mm2 = min(min_bed_contact_mm2, bed_contact_area_mm2)

        if overhang_fraction > 0.05 and unsupported_overhang_area_mm2 > 8.0:
            overhang_warning_count += 1
            if len(warnings) < 15:
                warnings.append(
                    f"{part_name}: {overhang_fraction * 100.0:.1f}% unsupported overhang "
                    f"({unsupported_overhang_area_mm2:.1f} mm² > {max_overhang_deg:g}° limit)"
                )
        else:
            support_free_parts += 1

        if min_xy_mm < min_wall_target_mm - 1e-3:
            thin_feature_count += 1
            if len(warnings) < 15:
                warnings.append(
                    f"{part_name}: thin feature {min_xy_mm:.2f} mm < "
                    f"{min_wall_target_mm:.2f} mm (3x {nozzle_clamped:g} mm nozzle)"
                )

        if bed_contact_area_mm2 < 12.0 and volume_mm3 > 80.0:
            brim_recommended_count += 1
            if len(warnings) < 15:
                warnings.append(
                    f"{part_name}: low bed contact ({bed_contact_area_mm2:.1f} mm²); "
                    "brim recommended"
                )

    if total_parts == 0:
        support_free_pct = 100.0
        min_bed_contact_out = 0.0
    else:
        support_free_pct = round((support_free_parts / total_parts) * 100.0, 1)
        min_bed_contact_out = round(min_bed_contact_mm2, 2)

    if overhang_warning_count > 0:
        dfm_status = "warning"
    elif thin_feature_count > 0 or brim_recommended_count > 0:
        dfm_status = "advisory"
    else:
        dfm_status = "pass"

    return {
        "material": mat_key,
        "density_g_cm3": float(profile["density_g_cm3"]),
        "nozzle_mm": float(round(nozzle_clamped, 4)),
        "layer_height_mm": float(round(layer_clamped, 4)),
        "min_wall_target_mm": float(min_wall_target_mm),
        "recommended_clearance_mm": float(profile["recommended_clearance_mm"]),
        "max_overhang_limit_deg": float(max_overhang_deg),
        "total_parts": int(total_parts),
        "support_free_parts": int(support_free_parts),
        "support_free_pct": float(support_free_pct),
        "max_overhang_pct": float(round(max_overhang_pct, 2)),
        "min_bed_contact_mm2": float(min_bed_contact_out),
        "overhang_warning_count": int(overhang_warning_count),
        "thin_feature_count": int(thin_feature_count),
        "brim_recommended_count": int(brim_recommended_count),
        "dfm_status": dfm_status,
        "warnings": warnings[:15],
    }


def export_stl_bytes(
    parts: list[dict[str, Any]],
    title: str = "PrintForge Model",
) -> bytes:
    """Export MeshData parts as a binary little-endian STL shifted to Z=0."""
    if not parts:
        raise ValueError("Cannot export empty parts list to STL")

    cleaned_parts: list[tuple[np.ndarray, np.ndarray]] = []
    min_z = float("inf")

    for p_idx, part in enumerate(parts):
        part_name = str(part.get("name") or part.get("part_id") or f"Part {p_idx + 1}")
        clean_verts, clean_tris = repair_and_clean_mesh(
            part.get("vertices") or [],
            part.get("triangles") or [],
        )
        if not clean_verts or not clean_tris:
            raise ValueError(f"Part {part_name!r} has no valid triangles after mesh repair")
        v_arr = np.asarray(clean_verts, dtype=np.float64)
        t_arr = np.asarray(clean_tris, dtype=np.int64)
        part_min_z = float(v_arr[:, 2].min())
        if part_min_z < min_z:
            min_z = part_min_z
        cleaned_parts.append((v_arr, t_arr))

    total_tris = sum(int(t_arr.shape[0]) for _, t_arr in cleaned_parts)

    header_str = f"PrintForge STL - {str(title).strip()}"
    header_bytes = header_str.encode("ascii", errors="replace")[:80].ljust(80, b"\x00")

    buf = io.BytesIO()
    buf.write(header_bytes)
    buf.write(struct.pack("<I", total_tris))

    pack_tri = struct.Struct("<12fH").pack
    for v_arr, t_arr in cleaned_parts:
        shifted = v_arr.copy()
        shifted[:, 2] -= min_z
        v0s = shifted[t_arr[:, 0]]
        v1s = shifted[t_arr[:, 1]]
        v2s = shifted[t_arr[:, 2]]
        crosses = np.cross(v1s - v0s, v2s - v0s)
        norms = np.linalg.norm(crosses, axis=1)

        for i in range(t_arr.shape[0]):
            n_len = float(norms[i])
            if n_len > 0.0:
                nx = float(crosses[i, 0] / n_len)
                ny = float(crosses[i, 1] / n_len)
                nz = float(crosses[i, 2] / n_len)
            else:
                nx = ny = nz = 0.0
            v0 = v0s[i]
            v1 = v1s[i]
            v2 = v2s[i]
            buf.write(
                pack_tri(
                    nx, ny, nz,
                    float(v0[0]), float(v0[1]), float(v0[2]),
                    float(v1[0]), float(v1[1]), float(v1[2]),
                    float(v2[0]), float(v2[1]), float(v2[2]),
                    0,
                )
            )

    return buf.getvalue()
