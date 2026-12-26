"""
PrintForge 3D Studio — Watertight Voxel & Primitive CAD Engine.

Generates 100% watertight, orientable, 2-manifold triangle meshes (right-handed,
Z-up, millimeter units, outward CCW winding) with glue-free 3D-printable connectors:

  1. Inward Pixel Mortise & Clearance-Inset Tenon Plugs using a Non-Uniform
     Rectilinear Sub-Grid ``[0, tol, S - tol, S]`` with chamfered insertion tips.
  2. Planar Collar-Stitched Snap-Fit Pegs/Sockets and Sliding Dovetails with
     exact two-pointer angular collar triangulation and T-junction-free edge splitting.

Canonical MeshData dict schema:
    {
        "part_id": str,
        "name": str,
        "group": str,
        "color": str,                         # uppercase 7-char "#RRGGBB"
        "color_name": str,
        "vertices": list[list[float]],        # [[x, y, z], ...] mm, right-handed Z-up
        "triangles": list[list[int]],         # [[i0, i1, i2], ...] 0-based, outward CCW
        "triangle_colors": list[str] | None,  # len == len(triangles) or None
        "explode_dir": list[float],           # [dx, dy, dz] mm at 100% explode
        "connectors": list[dict],             # [{"type", "role", "axis", "clearance_mm", ...}]
        "volume_mm3": float,
        "bbox_mm": list[float],               # [size_x, size_y, size_z] mm
    }

Canonical ``extra_joints`` dict schema accepted by ``separate_voxels_by_color_glue_free``:
    {
        "name": str,                          # optional label, e.g. "Neck Joint"
        "role": "male" | "female",            # required: peg/rail vs socket/slot
        "axis": [nx, ny, nz],                 # required: outward unit normal on THIS part
        "center_mm": [x, y, z],               # optional if target_voxel_face is provided
        "patch_size_mm": [w, h],              # optional max flat patch size to stitch
        "connector_type": str,                # optional: "auto" | "snap_peg" | "dovetail"
        "clearance_mm": float,                # optional override
        "peg_radius_mm": float,               # optional override (auto-clamped)
        "peg_length_mm": float,               # optional override (auto-clamped to backing depth)
        "target_voxel_face": {                # optional alternative to center_mm
            "voxel": [x, y, z],               # integer voxel coordinate in voxel_grid
            "normal": [nx, ny, nz],           # integer outward normal
        },
    }
"""

from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict, deque
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Color Utilities
# ---------------------------------------------------------------------------

_NAMED_COLORS: list[tuple[str, tuple[int, int, int]]] = [
    ("Pure White", (255, 255, 255)),
    ("Off White", (240, 240, 235)),
    ("Light Gray", (198, 202, 208)),
    ("Silver", (166, 174, 184)),
    ("Slate Gray", (112, 122, 134)),
    ("Charcoal", (58, 63, 71)),
    ("Jet Black", (24, 26, 30)),
    ("Crimson", (214, 48, 49)),
    ("Red", (229, 57, 53)),
    ("Coral", (240, 108, 92)),
    ("Orange", (245, 130, 48)),
    ("Amber", (245, 176, 46)),
    ("Yellow", (245, 215, 66)),
    ("Lime", (134, 206, 56)),
    ("Emerald", (46, 184, 114)),
    ("Forest Green", (38, 125, 72)),
    ("Teal", (0, 150, 136)),
    ("Cyan", (0, 168, 175)),
    ("Sky Blue", (74, 178, 235)),
    ("Royal Blue", (52, 108, 214)),
    ("Indigo", (59, 53, 136)),
    ("Navy", (30, 46, 102)),
    ("Purple", (132, 74, 198)),
    ("Magenta", (216, 62, 152)),
    ("Pink", (244, 143, 177)),
    ("Warm Skin", (217, 160, 102)),
    ("Peach Skin", (238, 189, 148)),
    ("Sand", (212, 186, 138)),
    ("Gold", (224, 180, 56)),
    ("Brown", (126, 78, 44)),
    ("Dark Brown", (78, 48, 28)),
]


def _normalize_hex(hex_color: str | None) -> str:
    """Normalize a hex color string to uppercase '#RRGGBB'."""
    if not hex_color:
        return "#CCCCCC"
    s = str(hex_color).strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    elif len(s) >= 6:
        s = s[:6]
    else:
        return "#CCCCCC"
    try:
        int(s, 16)
    except ValueError:
        return "#CCCCCC"
    return f"#{s.upper()}"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = _normalize_hex(hex_color)
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def color_name_from_hex(hex_color: str) -> str:
    """Normalize hex color to uppercase '#RRGGBB' and return a friendly name."""
    norm = _normalize_hex(hex_color)
    r, g, b = _hex_to_rgb(norm)
    best_name = "Custom"
    best_dist = float("inf")
    for name, (nr, ng, nb) in _NAMED_COLORS:
        # Perceptually weighted RGB distance
        d = 2.0 * (r - nr) ** 2 + 4.0 * (g - ng) ** 2 + 3.0 * (b - nb) ** 2
        if d < best_dist:
            best_dist = d
            best_name = name
    return f"{best_name} ({norm})"


# ---------------------------------------------------------------------------
# Low-level Geometry & Mesh Helpers
# ---------------------------------------------------------------------------

_DIRS_6: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)

_OPPOSITE_DIR: dict[tuple[int, int, int], tuple[int, int, int]] = {
    (1, 0, 0): (-1, 0, 0),
    (-1, 0, 0): (1, 0, 0),
    (0, 1, 0): (0, -1, 0),
    (0, -1, 0): (0, 1, 0),
    (0, 0, 1): (0, 0, -1),
    (0, 0, -1): (0, 0, 1),
}

# CCW outward quad vertex offsets (in integer corner coordinates) for each normal
_FACE_CORNERS: dict[tuple[int, int, int], tuple[tuple[int, int, int], ...]] = {
    (1, 0, 0): ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
    (-1, 0, 0): ((0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)),
    (0, 1, 0): ((1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    (0, -1, 0): ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    (0, 0, 1): ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    (0, 0, -1): ((0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0)),
}


def _v_sub(a: tuple[float, float, float] | list[float], b: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_add(a: tuple[float, float, float] | list[float], b: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_scale(a: tuple[float, float, float] | list[float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: tuple[float, float, float] | list[float], b: tuple[float, float, float] | list[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: tuple[float, float, float] | list[float], b: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_len(a: tuple[float, float, float] | list[float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_norm(a: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    l = _v_len(a)
    if l < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def _basis_from_normal(n: tuple[float, float, float] | list[float]) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return right-handed orthonormal frame (t1, t2, nn) with t1 x t2 == nn."""
    nn = _v_norm(n)
    if abs(nn[2]) > 0.9:
        ref = (1.0, 0.0, 0.0)
    else:
        ref = (0.0, 0.0, 1.0)
    t1 = _v_norm(_v_cross(ref, nn))
    # For cardinal Z axes make t1, t2 super clean
    if abs(nn[2] - 1.0) < 1e-6:
        t1, t2 = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    elif abs(nn[2] + 1.0) < 1e-6:
        t1, t2 = (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)
    elif abs(nn[0] - 1.0) < 1e-6:
        t1, t2 = (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    elif abs(nn[0] + 1.0) < 1e-6:
        t1, t2 = (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)
    elif abs(nn[1] - 1.0) < 1e-6:
        t1, t2 = (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    elif abs(nn[1] + 1.0) < 1e-6:
        t1, t2 = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    else:
        t2 = _v_norm(_v_cross(nn, t1))
    return t1, t2, nn


def _compute_signed_volume(vertices: list[list[float]], triangles: list[list[int]]) -> float:
    vol = 0.0
    for i0, i1, i2 in triangles:
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]
        vol += (
            v0[0] * (v1[1] * v2[2] - v1[2] * v2[1])
            + v0[1] * (v1[2] * v2[0] - v1[0] * v2[2])
            + v0[2] * (v1[0] * v2[1] - v1[1] * v2[0])
        )
    return vol / 6.0


def _compute_bbox(vertices: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    if not vertices:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    arr = np.asarray(vertices, dtype=np.float64)
    mn = arr.min(axis=0)
    mx = arr.max(axis=0)
    sz = mx - mn
    return (
        [float(mn[0]), float(mn[1]), float(mn[2])],
        [float(mx[0]), float(mx[1]), float(mx[2])],
        [float(sz[0]), float(sz[1]), float(sz[2])],
    )


def _compact_and_clean(
    vertices: list[list[float]],
    triangles: list[list[int]],
    triangle_colors: list[str] | None = None,
    ensure_positive_volume: bool = True,
) -> tuple[list[list[float]], list[list[int]], list[str] | None]:
    """Remove degenerate triangles, compact unused vertices, and enforce outward CCW."""
    new_tris: list[list[int]] = []
    new_cols: list[str] | None = [] if triangle_colors is not None else None
    for idx, tri in enumerate(triangles):
        a, b, c = tri
        if a == b or b == c or c == a:
            continue
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        cr = _v_cross(_v_sub(vb, va), _v_sub(vc, va))
        if _v_len(cr) < 1e-11:
            continue
        new_tris.append([int(a), int(b), int(c)])
        if new_cols is not None and triangle_colors is not None:
            new_cols.append(triangle_colors[idx])

    if ensure_positive_volume and new_tris and _compute_signed_volume(vertices, new_tris) < 0.0:
        new_tris = [[t[0], t[2], t[1]] for t in new_tris]

    used: dict[int, int] = {}
    new_verts: list[list[float]] = []
    remapped: list[list[int]] = []
    for a, b, c in new_tris:
        ra = []
        for vi in (a, b, c):
            ni = used.get(vi)
            if ni is None:
                ni = len(new_verts)
                used[vi] = ni
                v = vertices[vi]
                new_verts.append([float(v[0]), float(v[1]), float(v[2])])
            ra.append(ni)
        remapped.append(ra)
    return new_verts, remapped, new_cols


def _weld_vertices_and_clean(
    vertices: list[list[float]],
    triangles: list[list[int]],
    triangle_colors: list[str] | None = None,
    digits: int = 5,
) -> tuple[list[list[float]], list[list[int]], list[str] | None]:
    vmap: dict[tuple[float, float, float], int] = {}
    wverts: list[list[float]] = []
    remap: list[int] = []
    for v in vertices:
        key = (round(float(v[0]), digits), round(float(v[1]), digits), round(float(v[2]), digits))
        ni = vmap.get(key)
        if ni is None:
            ni = len(wverts)
            vmap[key] = ni
            wverts.append([float(v[0]), float(v[1]), float(v[2])])
        remap.append(ni)
    wtris = [[remap[a], remap[b], remap[c]] for a, b, c in triangles]
    return _compact_and_clean(wverts, wtris, triangle_colors)


def _make_part_dict(
    part_id: str,
    name: str,
    group: str,
    color: str,
    vertices: list[list[float]],
    triangles: list[list[int]],
    triangle_colors: list[str] | None = None,
    explode_dir: list[float] | None = None,
    connectors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    norm_col = _normalize_hex(color)
    verts, tris, tcols = _compact_and_clean(vertices, triangles, triangle_colors)
    vol = max(0.0, _compute_signed_volume(verts, tris))
    _, _, sz = _compute_bbox(verts)
    return {
        "part_id": str(part_id),
        "name": str(name),
        "group": str(group),
        "color": norm_col,
        "color_name": color_name_from_hex(norm_col),
        "vertices": verts,
        "triangles": tris,
        "triangle_colors": tcols,
        "explode_dir": [float(explode_dir[0]), float(explode_dir[1]), float(explode_dir[2])] if explode_dir else [0.0, 0.0, 0.0],
        "connectors": copy.deepcopy(connectors) if connectors else [],
        "volume_mm3": float(vol),
        "bbox_mm": sz,
    }


def _merge_meshes(
    meshes: list[tuple[list[list[float]], list[list[int]], str | None]],
) -> tuple[list[list[float]], list[list[int]], list[str]]:
    """Combine multiple disjoint watertight meshes into one multi-color mesh."""
    all_verts: list[list[float]] = []
    all_tris: list[list[int]] = []
    all_cols: list[str] = []
    for verts, tris, col in meshes:
        offset = len(all_verts)
        all_verts.extend([float(v[0]), float(v[1]), float(v[2])] for v in verts)
        c = _normalize_hex(col)
        for a, b, d in tris:
            all_tris.append([a + offset, b + offset, d + offset])
            all_cols.append(c)
    return all_verts, all_tris, all_cols


# ---------------------------------------------------------------------------
# Manifold Voxel & Non-Uniform Rectilinear Grid Mesher
# ---------------------------------------------------------------------------

def _mesh_rectilinear_grid(
    occupied: set[tuple[int, int, int]],
    xs: list[float],
    ys: list[float],
    zs: list[float],
    sep_eps_mm: float = 0.004,
) -> tuple[list[list[float]], list[list[int]], list[tuple[int, int, int, tuple[int, int, int]]]]:
    """
    Emit a 100% watertight 2-manifold mesh from occupied cells in a rectilinear grid
    with node coordinates ``xs``, ``ys``, ``zs`` (len = max_idx + 2).

    Handles diagonal edge pinches and corner vertex pinches by decomposing vertex
    stars using manifold-adjacency (faces sharing a 4-face edge are paired ONLY
    within the same owning cell) and displacing separated copies toward their
    owning cell centroids by ``sep_eps_mm`` (> 40x the 1e-4 mm 3MF weld tolerance)
    while preserving exact flat minimum Z when possible.

    Returns ``(vertices, triangles, tri_meta)`` where ``tri_meta[t] = (ix, iy, iz, normal)``
    maps each emitted triangle ``t`` to its owning cell and outward normal.
    """
    if not occupied:
        return [], [], []

    # Collect exposed quads with their integer grid corner indices and owning cell
    quads: list[tuple[tuple[tuple[int, int, int], ...], tuple[int, int, int], tuple[int, int, int]]] = []
    edge_to_quads: dict[tuple[tuple[int, int, int], tuple[int, int, int]], list[int]] = defaultdict(list)

    for cell in sorted(occupied):
        cx, cy, cz = cell
        for d in _DIRS_6:
            nb = (cx + d[0], cy + d[1], cz + d[2])
            if nb in occupied:
                continue
            corners = tuple((cx + ox, cy + oy, cz + oz) for ox, oy, oz in _FACE_CORNERS[d])
            qi = len(quads)
            quads.append((corners, cell, d))
            for k in range(4):
                u = corners[k]
                v = corners[(k + 1) % 4]
                ek = (u, v) if u < v else (v, u)
                edge_to_quads[ek].append(qi)

    # Map each grid corner vertex to the list of incident quads
    corner_to_quads: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for qi, (corners, _cell, _d) in enumerate(quads):
        for c in corners:
            corner_to_quads[c].append(qi)

    # Build manifold adjacency between quads at each edge:
    # - 2-face edges always link the 2 quads.
    # - 4-face (pinched diagonal) edges ONLY link quads belonging to the SAME cell.
    quad_neighbors_at_corner: dict[tuple[int, int, int], dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for (eu, ev), qlist in edge_to_quads.items():
        if len(qlist) == 2:
            qa, qb = qlist
            quad_neighbors_at_corner[eu][qa].append(qb)
            quad_neighbors_at_corner[eu][qb].append(qa)
            quad_neighbors_at_corner[ev][qa].append(qb)
            quad_neighbors_at_corner[ev][qb].append(qa)
        elif len(qlist) > 2:
            by_cell: dict[tuple[int, int, int], list[int]] = defaultdict(list)
            for qi in qlist:
                by_cell[quads[qi][1]].append(qi)
            for clist in by_cell.values():
                if len(clist) == 2:
                    qa, qb = clist
                    quad_neighbors_at_corner[eu][qa].append(qb)
                    quad_neighbors_at_corner[eu][qb].append(qa)
                    quad_neighbors_at_corner[ev][qa].append(qb)
                    quad_neighbors_at_corner[ev][qb].append(qa)

    min_z_idx = min(cz for _, _, cz in occupied)

    # Assign unique vertex index per manifold fan component at each grid corner
    vertices: list[list[float]] = []
    quad_vert_ids: list[list[int]] = [[0, 0, 0, 0] for _ in range(len(quads))]
    quad_corner_pos: list[dict[tuple[int, int, int], int]] = [
        {c: k for k, c in enumerate(corners)} for corners, _, _ in quads
    ]

    for corner, qlist in corner_to_quads.items():
        gx, gy, gz = corner
        base_pos = (xs[gx], ys[gy], zs[gz])
        visited: set[int] = set()
        components: list[list[int]] = []
        adj = quad_neighbors_at_corner[corner]
        for q0 in qlist:
            if q0 in visited:
                continue
            comp: list[int] = []
            stack = [q0]
            visited.add(q0)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            components.append(comp)

        if len(components) == 1:
            vi = len(vertices)
            vertices.append([float(base_pos[0]), float(base_pos[1]), float(base_pos[2])])
            for qi in components[0]:
                quad_vert_ids[qi][quad_corner_pos[qi][corner]] = vi
        else:
            # Pinched edge or corner vertex: split into manifold fans displaced toward
            # each fan's owning cell centroids so 3MF 1e-4 mm welding never re-pinches them.
            for comp in components:
                cells = {quads[qi][1] for qi in comp}
                sx = sy = sz = 0.0
                for cx, cy, cz in cells:
                    mcx = 0.5 * (xs[cx] + xs[cx + 1])
                    mcy = 0.5 * (ys[cy] + ys[cy + 1])
                    mcz = 0.5 * (zs[cz] + zs[cz + 1])
                    sx += mcx - base_pos[0]
                    sy += mcy - base_pos[1]
                    sz += mcz - base_pos[2]
                # Preserve exact flat bottom Z if vertex sits on global min_z
                if gz == min_z_idx and math.hypot(sx, sy) > 1e-9:
                    sz = 0.0
                slen = math.sqrt(sx * sx + sy * sy + sz * sz)
                if slen < 1e-9:
                    off = (0.0, 0.0, 0.0)
                else:
                    min_cell_w = 1e9
                    for cx, cy, cz in cells:
                        min_cell_w = min(
                            min_cell_w,
                            xs[cx + 1] - xs[cx],
                            ys[cy + 1] - ys[cy],
                            zs[cz + 1] - zs[cz],
                        )
                    eps = min(sep_eps_mm, 0.08 * min_cell_w)
                    off = (sx / slen * eps, sy / slen * eps, sz / slen * eps)
                vi = len(vertices)
                vertices.append([
                    float(base_pos[0] + off[0]),
                    float(base_pos[1] + off[1]),
                    float(base_pos[2] + off[2]),
                ])
                for qi in comp:
                    quad_vert_ids[qi][quad_corner_pos[qi][corner]] = vi

    # Resolve ANY remaining bridged 4-face pinched edges (where solid layers above/below
    # bridged the corner BFS components so both endpoints share identical vertex IDs).
    # Splits each quad edge incident to a bridged pinch using a per-cell offset midpoint
    # vertex so all other edges remain untouched (zero T-junctions, strictly 2-manifold!).
    vid_edge_quads: dict[tuple[int, int], list[int]] = defaultdict(list)
    for qi in range(len(quads)):
        qvs = quad_vert_ids[qi]
        for k in range(4):
            a, b = qvs[k], qvs[(k + 1) % 4]
            ek = (a, b) if a < b else (b, a)
            vid_edge_quads[ek].append(qi)

    # Map quad index -> list of midpoint splits [(edge_pos_k, mid_vid), ...]
    quad_edge_splits: dict[int, dict[int, int]] = defaultdict(dict)
    for (va, vb), qlist in vid_edge_quads.items():
        if len(qlist) <= 2:
            continue
        pa, pb = vertices[va], vertices[vb]
        mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])]
        # Direction unit vector of the pinched edge (zero offset along edge axis!)
        ex, ey, ez = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        elen = math.sqrt(ex * ex + ey * ey + ez * ez)
        eux, euy, euz = (ex / elen, ey / elen, ez / elen) if elen > 1e-12 else (0.0, 0.0, 1.0)

        by_cell: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for qi in qlist:
            by_cell[quads[qi][1]].append(qi)
        for cell, clist in by_cell.items():
            cx, cy, cz = cell
            mcx = 0.5 * (xs[cx] + xs[cx + 1])
            mcy = 0.5 * (ys[cy] + ys[cy + 1])
            mcz = 0.5 * (zs[cz] + zs[cz + 1])
            # Vector from edge midpoint to cell center, projected perpendicular to edge
            dx, dy, dz = mcx - mid[0], mcy - mid[1], mcz - mid[2]
            proj = dx * eux + dy * euy + dz * euz
            dx -= proj * eux
            dy -= proj * euy
            dz -= proj * euz
            dl = math.sqrt(dx * dx + dy * dy + dz * dz)
            min_cw = min(xs[cx + 1] - xs[cx], ys[cy + 1] - ys[cy], zs[cz + 1] - zs[cz])
            eps = min(sep_eps_mm, 0.08 * min_cw)
            if dl > 1e-12:
                m_pt = [mid[0] + dx / dl * eps, mid[1] + dy / dl * eps, mid[2] + dz / dl * eps]
            else:
                m_pt = list(mid)
            m_vid = len(vertices)
            vertices.append([float(m_pt[0]), float(m_pt[1]), float(m_pt[2])])
            for qi in clist:
                qvs = quad_vert_ids[qi]
                for k in range(4):
                    a, b = qvs[k], qvs[(k + 1) % 4]
                    if (a == va and b == vb) or (a == vb and b == va):
                        quad_edge_splits[qi][k] = m_vid
                        break

    triangles: list[list[int]] = []
    tri_meta: list[tuple[int, int, int, tuple[int, int, int]]] = []
    for qi, (_corners, cell, d) in enumerate(quads):
        qvs = quad_vert_ids[qi]
        meta = (cell[0], cell[1], cell[2], d)
        splits = quad_edge_splits.get(qi)
        if not splits:
            v0, v1, v2, v3 = qvs
            triangles.append([v0, v1, v2])
            tri_meta.append(meta)
            triangles.append([v0, v2, v3])
            tri_meta.append(meta)
        else:
            # Expand subdivided polygon perimeter (5..8 vertices) & fan from first midpoint
            poly: list[int] = []
            for k in range(4):
                poly.append(qvs[k])
                mv = splits.get(k)
                if mv is not None:
                    poly.append(mv)
            # Rotate so poly[0] is one of the newly inserted midpoint vertices (clean non-degenerate fan)
            start = next(i for i, vid in enumerate(poly) if vid in splits.values())
            rot_poly = poly[start:] + poly[:start]
            for j in range(1, len(rot_poly) - 1):
                triangles.append([rot_poly[0], rot_poly[j], rot_poly[j + 1]])
                tri_meta.append(meta)

    return vertices, triangles, tri_meta


def _cell_span(
    axis_idx: int,
    idx: int,
    voxel_size_mm: float,
    origin_mm: tuple[float, float, float],
    axis_nodes_mm: tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]] | None = None,
) -> tuple[float, float]:
    """
    Return the physical millimeter interval ``(lo, hi)`` for integer cell ``idx``
    along ``axis_idx`` (0=X, 1=Y, 2=Z). Uses ``axis_nodes_mm[axis_idx][idx]`` when
    provided and present; otherwise falls back to uniform ``origin + idx * S``.
    """
    if axis_nodes_mm is not None:
        node_map = axis_nodes_mm[axis_idx]
        if idx in node_map:
            lo_raw, hi_raw = node_map[idx]
            lo, hi = float(lo_raw), float(hi_raw)
            if hi <= lo + 1e-6:
                raise ValueError(
                    f"Invalid axis_nodes_mm span on axis {axis_idx}, index {idx}: ({lo}, {hi})"
                )
            return (lo, hi)
    S = float(voxel_size_mm)
    base = float(origin_mm[axis_idx])
    return (base + idx * S, base + (idx + 1) * S)


def _build_axis_nodes(
    axis_idx: int,
    lo_idx: int,
    hi_idx: int,
    voxel_size_mm: float,
    origin_mm: tuple[float, float, float],
    axis_nodes_mm: tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]] | None = None,
) -> list[float]:
    """Build contiguous rectilinear node coordinates covering indices ``lo_idx..hi_idx``."""
    nodes: list[float] = []
    for i in range(lo_idx, hi_idx + 1):
        c0, c1 = _cell_span(axis_idx, i, voxel_size_mm, origin_mm, axis_nodes_mm)
        if nodes and c0 < nodes[-1] - 1e-6:
            raise ValueError(
                f"Non-monotonic axis_nodes_mm on axis {axis_idx} at index {i}: {c0} < {nodes[-1]}"
            )
        nodes.append(c0)
    _, last_hi = _cell_span(axis_idx, hi_idx, voxel_size_mm, origin_mm, axis_nodes_mm)
    if nodes and last_hi <= nodes[-1] + 1e-6:
        raise ValueError(
            f"Invalid final axis_nodes_mm node on axis {axis_idx} at index {hi_idx}: {last_hi} <= {nodes[-1]}"
        )
    nodes.append(last_hi)
    return nodes


def _mesh_uniform_voxels(
    voxels: set[tuple[int, int, int]],
    voxel_size_mm: float,
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis_nodes_mm: tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]] | None = None,
) -> tuple[list[list[float]], list[list[int]]]:
    """Mesh an integer voxel set (uniform or rectilinear via ``axis_nodes_mm``) into a watertight 2-manifold mesh."""
    if not voxels:
        return [], []
    min_x = min(v[0] for v in voxels)
    max_x = max(v[0] for v in voxels)
    min_y = min(v[1] for v in voxels)
    max_y = max(v[1] for v in voxels)
    min_z = min(v[2] for v in voxels)
    max_z = max(v[2] for v in voxels)

    S = float(voxel_size_mm)
    xs = _build_axis_nodes(0, min_x, max_x, S, origin_mm, axis_nodes_mm)
    ys = _build_axis_nodes(1, min_y, max_y, S, origin_mm, axis_nodes_mm)
    zs = _build_axis_nodes(2, min_z, max_z, S, origin_mm, axis_nodes_mm)
    shifted = {(x - min_x, y - min_y, z - min_z) for x, y, z in voxels}
    verts, tris, _ = _mesh_rectilinear_grid(shifted, xs, ys, zs)
    cv, ct, _ = _compact_and_clean(verts, tris)
    return cv, ct


def _effective_tenon_clearance(
    clearance_mm: float,
    stem_cells: dict[tuple[int, int, int], int] | set[tuple[int, int, int]],
    axis: tuple[int, int, int],
) -> float:
    """
    Boost per-side clearance for small voxel tenon plugs where 4 FDM nozzle corners
    tighten the mating mortise pocket (1-2 cross-section cells: +0.10 mm, 3-4: +0.06 mm,
    larger: +0.03 mm).
    """
    ax_idx = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
    u_idx, v_idx = [i for i in range(3) if i != ax_idx]
    cross_n = len({(p[u_idx], p[v_idx]) for p in stem_cells})
    small_boost = 0.10 if cross_n <= 2 else (0.06 if cross_n <= 4 else 0.03)
    return max(0.05, float(clearance_mm)) + small_boost


def _effective_collar_clearance(r_m: float, clearance_mm: float) -> float:
    """
    Boost radial clearance smoothly on small snap pegs/dovetails (r_m < 2.2 mm)
    so small FDM holes remain effortless to assemble without snapping pegs.
    """
    small_boost = max(0.0, min(0.10, (2.2 - float(r_m)) * 0.08))
    return max(0.05, float(clearance_mm)) + small_boost


def _is_linearly_slide_free(
    moving: set[tuple[int, int, int]],
    obstacle: set[tuple[int, int, int]],
    axis: tuple[int, int, int],
) -> bool:
    """
    Exact O(|moving| + |obstacle|) check: can ``moving`` translate rigidly to
    +infinity along ``axis`` without colliding with any voxel in ``obstacle``?
    """
    if not moving or not obstacle:
        return True
    ax_idx = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
    ax_sign = axis[ax_idx]
    u_idx, v_idx = [i for i in range(3) if i != ax_idx]

    obs_ext: dict[tuple[int, int], int] = {}
    if ax_sign > 0:
        for p in obstacle:
            key = (p[u_idx], p[v_idx])
            w = p[ax_idx]
            prev = obs_ext.get(key)
            if prev is None or w > prev:
                obs_ext[key] = w
        for p in moving:
            prev = obs_ext.get((p[u_idx], p[v_idx]))
            if prev is not None and p[ax_idx] <= prev:
                return False
    else:
        for p in obstacle:
            key = (p[u_idx], p[v_idx])
            w = p[ax_idx]
            prev = obs_ext.get(key)
            if prev is None or w < prev:
                obs_ext[key] = w
        for p in moving:
            prev = obs_ext.get((p[u_idx], p[v_idx]))
            if prev is not None and p[ax_idx] >= prev:
                return False
    return True


def _mesh_subgrid_tenon_child(
    cap_voxels: set[tuple[int, int, int]],
    stem_cells: dict[tuple[int, int, int], int],  # voxel -> layer depth >= 1 (1 = just behind surface)
    axis: tuple[int, int, int],  # outward normal (+n) pointing from parent toward child
    voxel_size_mm: float,
    origin_mm: tuple[float, float, float],
    clearance_mm: float,
    axis_nodes_mm: tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]] | None = None,
) -> tuple[list[list[float]], list[list[int]]]:
    """
    Build child part mesh combining full-width outer pixel cap voxels and
    clearance-inset tenon stem voxels using the exact Non-Uniform Rectilinear
    Sub-Grid ``[c0, c0 + t_loc, c1 - t_loc, c1]`` perpendicular to ``axis``
    (supporting non-uniform ``axis_nodes_mm`` cell spans).

    Adds a crisp axial shortening (clamped to ``<= 0.20 * deepest_stem_width``)
    and chamfered tip rim on the deepest tenon face(s) while preserving 100%
    2-manifold topology with zero T-junctions.
    """
    all_voxels = set(cap_voxels) | set(stem_cells.keys())
    if not all_voxels:
        return [], []

    S = float(voxel_size_mm)
    tol = _effective_tenon_clearance(clearance_mm, stem_cells, axis)
    origin = (float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2]))

    # Identify which world axis is W (along `axis`) and which two are U, V (lateral)
    ax_idx = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
    ax_sign = axis[ax_idx]
    uv_axes = [i for i in range(3) if i != ax_idx]
    u_idx, v_idx = uv_axes[0], uv_axes[1]

    min_c = [min(p[k] for p in all_voxels) for k in range(3)]
    max_c = [max(p[k] for p in all_voxels) for k in range(3)]

    def _sub_coords(axis_k: int, lo: int, hi: int) -> list[float]:
        coords: list[float] = []
        last_hi = 0.0
        for i in range(lo, hi + 1):
            c0, c1 = _cell_span(axis_k, i, S, origin, axis_nodes_mm)
            w = c1 - c0
            t_loc = min(tol, 0.32 * w)
            coords.extend([c0, c0 + t_loc, c1 - t_loc])
            last_hi = c1
        coords.append(last_hi)
        return coords

    node_coords: list[list[float]] = [[], [], []]
    node_coords[u_idx] = _sub_coords(u_idx, min_c[u_idx], max_c[u_idx])
    node_coords[v_idx] = _sub_coords(v_idx, min_c[v_idx], max_c[v_idx])
    node_coords[ax_idx] = _build_axis_nodes(ax_idx, min_c[ax_idx], max_c[ax_idx], S, origin, axis_nodes_mm)

    # Group stem cells by W slice so neighbor checks use the same slice
    stem_by_w: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for p in stem_cells:
        stem_by_w[p[ax_idx]].add((p[u_idx], p[v_idx]))

    # Also treat cap voxels on the same W slice as fully occupied when connecting stem
    cap_by_w: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for p in cap_voxels:
        cap_by_w[p[ax_idx]].add((p[u_idx], p[v_idx]))

    # Shorten the deepest stem slice by min(0.35, 0.22 * deepest_stem_width) along -axis
    # ONLY when no cap voxel shares that slice (never shrink an exterior skin cap face!).
    deepest_stem_w = S
    if stem_cells:
        if ax_sign > 0:
            deep_w = min(p[ax_idx] for p in stem_cells)
            d_lo, d_hi = _cell_span(ax_idx, deep_w, S, origin, axis_nodes_mm)
            deepest_stem_w = d_hi - d_lo
            tip_pull = min(0.35, 0.22 * deepest_stem_w)
            tip_plane_idx = deep_w - min_c[ax_idx]
            if tip_plane_idx == 0 and deep_w not in cap_by_w:
                node_coords[ax_idx][tip_plane_idx] += tip_pull
        else:
            deep_w = max(p[ax_idx] for p in stem_cells)
            d_lo, d_hi = _cell_span(ax_idx, deep_w, S, origin, axis_nodes_mm)
            deepest_stem_w = d_hi - d_lo
            tip_pull = min(0.35, 0.22 * deepest_stem_w)
            tip_plane_idx = deep_w - min_c[ax_idx] + 1
            if tip_plane_idx == len(node_coords[ax_idx]) - 1 and deep_w not in cap_by_w:
                node_coords[ax_idx][tip_plane_idx] -= tip_pull

    sub_occupied: set[tuple[int, int, int]] = set()
    stem_sub_cells: set[tuple[int, int, int]] = set()

    def _add_sub(u_base: int, v_base: int, w_local: int, su: int, sv: int, is_stem: bool = False) -> None:
        idx = [0, 0, 0]
        idx[u_idx] = u_base + su
        idx[v_idx] = v_base + sv
        idx[ax_idx] = w_local
        key = (idx[0], idx[1], idx[2])
        sub_occupied.add(key)
        if is_stem:
            stem_sub_cells.add(key)

    # Fill cap voxels (all 3x3 sub-cells)
    for p in cap_voxels:
        ub = (p[u_idx] - min_c[u_idx]) * 3
        vb = (p[v_idx] - min_c[v_idx]) * 3
        wl = p[ax_idx] - min_c[ax_idx]
        for su in range(3):
            for sv in range(3):
                _add_sub(ub, vb, wl, su, sv)

    # Fill stem voxels using the exact 3x3 rectilinear sub-grid occupancy rule
    for p in stem_cells:
        pw = p[ax_idx]
        pu, pv = p[u_idx], p[v_idx]
        ub = (pu - min_c[u_idx]) * 3
        vb = (pv - min_c[v_idx]) * 3
        wl = pw - min_c[ax_idx]
        layer_set = stem_by_w[pw] | cap_by_w.get(pw, set())

        # Center always occupied
        _add_sub(ub, vb, wl, 1, 1, is_stem=True)
        # Edge sub-cells occupied iff orthogonal neighbor occupied in same slice
        if (pu + 1, pv) in layer_set:
            _add_sub(ub, vb, wl, 2, 1, is_stem=True)
        if (pu - 1, pv) in layer_set:
            _add_sub(ub, vb, wl, 0, 1, is_stem=True)
        if (pu, pv + 1) in layer_set:
            _add_sub(ub, vb, wl, 1, 2, is_stem=True)
        if (pu, pv - 1) in layer_set:
            _add_sub(ub, vb, wl, 1, 0, is_stem=True)
        # Corner sub-cells occupied iff all 3 corner neighbors occupied in same slice
        for su in (0, 2):
            du = su - 1
            for sv in (0, 2):
                dv = sv - 1
                if (
                    (pu + du, pv) in layer_set
                    and (pu, pv + dv) in layer_set
                    and (pu + du, pv + dv) in layer_set
                ):
                    _add_sub(ub, vb, wl, su, sv, is_stem=True)

    verts, tris, tri_meta = _mesh_rectilinear_grid(
        sub_occupied, node_coords[0], node_coords[1], node_coords[2]
    )

    # Apply subtle chamfer ONLY on true stem insertion tip face(s) — never on exterior cap voxels!
    if stem_cells:
        neg_axis = _OPPOSITE_DIR[axis]
        tip_w = min(p[ax_idx] for p in stem_cells) if ax_sign > 0 else max(p[ax_idx] for p in stem_cells)
        tip_wl = tip_w - min_c[ax_idx]
        tip_tri_indices: list[int] = [
            ti for ti, (ix, iy, iz, d) in enumerate(tri_meta)
            if d == neg_axis
            and (ix, iy, iz)[ax_idx] == tip_wl
            and (ix, iy, iz) in stem_sub_cells
        ]
        # Skip chamfer when the tip face borders a cap voxel (prevents distorting exterior walls)
        if tip_tri_indices and tip_w not in cap_by_w:
            min_lat_stem_w = float("inf")
            for p in stem_cells:
                for lk in (u_idx, v_idx):
                    l0, l1 = _cell_span(lk, p[lk], S, origin, axis_nodes_mm)
                    lw = l1 - l0
                    min_lat_stem_w = min(min_lat_stem_w, lw - 2.0 * min(tol, 0.30 * lw))
            if min_lat_stem_w == float("inf"):
                min_lat_stem_w = max(0.3, S - 2.0 * min(tol, 0.30 * S))
            chamfer_h = min(0.28, 0.22 * deepest_stem_w)
            chamfer_w = min(0.22, 0.20 * max(0.1, min_lat_stem_w))
            if chamfer_h >= 0.02 and chamfer_w >= 0.02:
                verts, tris = _apply_tip_chamfer(verts, tris, tip_tri_indices, neg_axis, chamfer_w, chamfer_h)

    cv, ct, _ = _compact_and_clean(verts, tris)
    return cv, ct


def _apply_tip_chamfer(
    vertices: list[list[float]],
    triangles: list[list[int]],
    cap_tri_indices: list[int],
    out_normal: tuple[int, int, int],
    chamfer_w: float,
    chamfer_h: float,
) -> tuple[list[list[float]], list[list[int]]]:
    """
    Replace a flat cap region (subset of coplanar triangles facing ``out_normal``)
    with a beveled frustum ring + raised/extended flat cap. Guaranteed 100% 2-manifold
    for arbitrary shapes (including concave regions and holes).
    """
    cap_set = set(cap_tri_indices)
    cap_tris = [triangles[i] for i in cap_tri_indices]
    kept_tris = [t for i, t in enumerate(triangles) if i not in cap_set]

    t1, t2, nn = _basis_from_normal(out_normal)

    # Directed half-edges in the cap region
    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in cap_tris:
        edge_counts[(a, b)] += 1
        edge_counts[(b, c)] += 1
        edge_counts[(c, a)] += 1

    boundary_edges: list[tuple[int, int]] = [
        (u, v) for (u, v), cnt in edge_counts.items() if cnt == 1 and edge_counts.get((v, u), 0) == 0
    ]
    if not boundary_edges:
        return vertices, triangles

    # Collect interior & boundary vertices of cap
    cap_verts: set[int] = set()
    for a, b, c in cap_tris:
        cap_verts.update((a, b, c))
    boundary_verts: set[int] = set()
    inward_sum: dict[int, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
    min_edge_len = float("inf")

    for u, v in boundary_edges:
        boundary_verts.add(u)
        boundary_verts.add(v)
        vu, vv = vertices[u], vertices[v]
        d = _v_sub(vv, vu)
        du, dv = _v_dot(d, t1), _v_dot(d, t2)
        elen = math.hypot(du, dv)
        if elen < 1e-9:
            continue
        min_edge_len = min(min_edge_len, elen)
        # Leftward normal in (t1, t2) points inward for CCW cap boundary
        nu, nv = -dv / elen, du / elen
        inward_sum[u] = (inward_sum[u][0] + nu, inward_sum[u][1] + nv)
        inward_sum[v] = (inward_sum[v][0] + nu, inward_sum[v][1] + nv)

    if min_edge_len == float("inf") or min_edge_len < 1e-4:
        return vertices, triangles

    # Clamp chamfer width so short edges never flip
    cw = min(chamfer_w, 0.28 * min_edge_len)
    if cw < 0.02 or chamfer_h < 0.02:
        return vertices, triangles

    new_verts = list(vertices)
    shifted_map: dict[int, int] = {}
    for vi in cap_verts:
        p = vertices[vi]
        px, py, pz = p[0] + nn[0] * chamfer_h, p[1] + nn[1] * chamfer_h, p[2] + nn[2] * chamfer_h
        if vi in boundary_verts:
            iu, iv = inward_sum[vi]
            ilen = math.hypot(iu, iv)
            if ilen > 1e-9:
                # Cap bisector length on sharp 90° corners to sqrt(2) * cw
                scale = cw * min(1.42, 2.0 / ilen)
                if ilen < 1e-3:
                    scale = 0.0
                shift_u, shift_v = (iu / ilen) * scale, (iv / ilen) * scale
                px += t1[0] * shift_u + t2[0] * shift_u * 0.0 + t2[0] * shift_v
                py += t1[1] * shift_u + t2[1] * shift_v
                pz += t1[2] * shift_u + t2[2] * shift_v
        ni = len(new_verts)
        new_verts.append([float(px), float(py), float(pz)])
        shifted_map[vi] = ni

    # Build chamfer side quads & shifted cap triangles
    new_tris = list(kept_tris)
    for u, v in boundary_edges:
        su, sv = shifted_map[u], shifted_map[v]
        new_tris.append([u, v, sv])
        new_tris.append([u, sv, su])
    for a, b, c in cap_tris:
        new_tris.append([shifted_map[a], shifted_map[b], shifted_map[c]])

    # Safety check: verify no shifted cap triangle inverted relative to out_normal
    for a, b, c in cap_tris:
        va, vb, vc = new_verts[shifted_map[a]], new_verts[shifted_map[b]], new_verts[shifted_map[c]]
        cr = _v_cross(_v_sub(vb, va), _v_sub(vc, va))
        if _v_dot(cr, nn) <= 1e-10:
            return vertices, triangles

    return new_verts, new_tris


# ---------------------------------------------------------------------------
# Planar Collar-Stitched Snap-Fit Pegs/Sockets & Sliding Dovetails
# ---------------------------------------------------------------------------

def _split_mesh_edge_inplace(
    vertices: list[list[float]],
    triangles: list[list[int]],
    edge_u: int,
    edge_v: int,
    split_point: list[float],
) -> int:
    """Split a shared manifold edge (u, v) at split_point with ZERO T-junctions."""
    mid_idx = len(vertices)
    vertices.append([float(split_point[0]), float(split_point[1]), float(split_point[2])])

    target = (edge_u, edge_v) if edge_u < edge_v else (edge_v, edge_u)
    new_tris: list[list[int]] = []
    for tri in triangles:
        a, b, c = tri
        found = -1
        for k, (x, y) in enumerate(((a, b), (b, c), (c, a))):
            ek = (x, y) if x < y else (y, x)
            if ek == target:
                found = k
                break
        if found == -1:
            new_tris.append(tri)
        elif found == 0:
            new_tris.append([a, mid_idx, c])
            new_tris.append([mid_idx, b, c])
        elif found == 1:
            new_tris.append([b, mid_idx, a])
            new_tris.append([mid_idx, c, a])
        else:
            new_tris.append([c, mid_idx, b])
            new_tris.append([mid_idx, a, b])
    triangles[:] = new_tris
    return mid_idx


def _clip_poly_halfplane(
    poly: list[tuple[float, float, int | None]],
    keep_le: bool,
    split_val: float,
    tol: float = 1e-5,
) -> list[tuple[float, float, int | None]]:
    """
    Sutherland-Hodgman clip of a 2D polygon [(u, v, vert_id_or_None)] against
    either u <= split_val (keep_le=True) or u >= split_val (keep_le=False).
    """
    if not poly:
        return []
    out: list[tuple[float, float, int | None]] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = p1[0] - split_val
        d2 = p2[0] - split_val
        in1 = (d1 <= tol) if keep_le else (d1 >= -tol)
        in2 = (d2 <= tol) if keep_le else (d2 >= -tol)
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            t = d1 / (d1 - d2)
            out.append((split_val, p1[1] + t * (p2[1] - p1[1]), None))
        elif not in1 and in2:
            t = d1 / (d1 - d2)
            out.append((split_val, p1[1] + t * (p2[1] - p1[1]), None))
            out.append(p2)
    return out


def _split_coplanar_patch_by_line(
    vertices: list[list[float]],
    triangles: list[list[int]],
    normal: tuple[float, float, float],
    plane_d: float,
    line_axis: tuple[float, float, float],
    line_val: float,
    plane_tol: float = 0.08,
) -> None:
    """
    Bisect a flat face (matching ``normal``, ``plane_d``) strictly along the
    cutting line ``dot(p, line_axis) == line_val`` with ZERO T-junctions on
    adjacent walls and ZERO triangles straddling the split line.
    """
    nn = _v_norm(normal)
    la = _v_norm(line_axis)
    lb = _v_norm(_v_cross(nn, la))

    def _on_face(tri: list[int]) -> bool:
        a, b, c = tri
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        if (
            abs(_v_dot(va, nn) - plane_d) > plane_tol
            or abs(_v_dot(vb, nn) - plane_d) > plane_tol
            or abs(_v_dot(vc, nn) - plane_d) > plane_tol
        ):
            return False
        fn = _v_norm(_v_cross(_v_sub(vb, va), _v_sub(vc, va)))
        return _v_dot(fn, nn) > 0.99

    face_indices = [ti for ti, tri in enumerate(triangles) if _on_face(tri)]
    if not face_indices:
        return

    # 1. Split ONLY boundary edges of the face crossing line_val (updates adjacent walls cleanly!)
    ec: Counter[tuple[int, int]] = Counter()
    for ti in face_indices:
        a, b, c = triangles[ti]
        ec[(a, b)] += 1
        ec[(b, c)] += 1
        ec[(c, a)] += 1
    bedges = [(u, v) for (u, v), cnt in ec.items() if cnt == 1 and ec.get((v, u), 0) == 0]

    eps = 1e-4
    split_pt_vid: dict[tuple[int, int], int] = {}
    for u, v in bedges:
        du = _v_dot(vertices[u], la) - line_val
        dv = _v_dot(vertices[v], la) - line_val
        if (du < -eps and dv > eps) or (du > eps and dv < -eps):
            t = du / (du - dv)
            vu, vv = vertices[u], vertices[v]
            pt = [
                vu[0] + t * (vv[0] - vu[0]),
                vu[1] + t * (vv[1] - vu[1]),
                vu[2] + t * (vv[2] - vu[2]),
            ]
            # Split the edge in-place (this splits the adjacent side wall AND the face triangle!)
            mid_id = _split_mesh_edge_inplace(vertices, triangles, u, v, pt)
            key_uv = (round(pt[0], 4), round(pt[1], 4), round(pt[2], 4))
            split_pt_vid[key_uv] = mid_id

    # 2. Re-gather all triangles currently on this flat face and strictly clip them
    #    to left (<= line_val) and right (>= line_val), reusing split-line vertices by position.
    new_face_indices = [ti for ti, tri in enumerate(triangles) if _on_face(tri)]
    face_set = set(new_face_indices)
    kept_tris = [t for ti, t in enumerate(triangles) if ti not in face_set]

    # Collect existing vertices on plane near line_val for reuse
    def _get_or_make_vid(u_val: float, v_val: float, orig_id: int | None) -> int:
        if orig_id is not None:
            return orig_id
        pt = [
            float(la[0] * u_val + lb[0] * v_val + nn[0] * plane_d),
            float(la[1] * u_val + lb[1] * v_val + nn[1] * plane_d),
            float(la[2] * u_val + lb[2] * v_val + nn[2] * plane_d),
        ]
        k = (round(pt[0], 4), round(pt[1], 4), round(pt[2], 4))
        existing = split_pt_vid.get(k)
        if existing is not None:
            return existing
        ni = len(vertices)
        vertices.append(pt)
        split_pt_vid[k] = ni
        return ni

    # Also register any original vertices that already sit on line_val
    for ti in new_face_indices:
        for vi in triangles[ti]:
            p = vertices[vi]
            if abs(_v_dot(p, la) - line_val) < 1e-3:
                k = (round(p[0], 4), round(p[1], 4), round(p[2], 4))
                split_pt_vid.setdefault(k, vi)

    def _emit_poly(poly: list[tuple[float, float, int | None]]) -> None:
        if len(poly) < 3:
            return
        ids: list[int] = []
        for u_val, v_val, oid in poly:
            vi = _get_or_make_vid(u_val, v_val, oid)
            if not ids or ids[-1] != vi:
                ids.append(vi)
        if len(ids) >= 3 and ids[0] == ids[-1]:
            ids.pop()
        if len(ids) < 3:
            return
        for k in range(1, len(ids) - 1):
            a, b, c = ids[0], ids[k], ids[k + 1]
            if a == b or b == c or c == a:
                continue
            va, vb, vc = vertices[a], vertices[b], vertices[c]
            cr = _v_cross(_v_sub(vb, va), _v_sub(vc, va))
            if _v_len(cr) > 1e-10:
                if _v_dot(cr, nn) > 0:
                    kept_tris.append([a, b, c])
                else:
                    kept_tris.append([a, c, b])

    for ti in new_face_indices:
        a, b, c = triangles[ti]
        poly = [
            (_v_dot(vertices[vi], la), _v_dot(vertices[vi], lb), vi)
            for vi in (a, b, c)
        ]
        # Fast path: triangle already strictly on one side
        us = [p[0] for p in poly]
        if max(us) <= line_val + 1e-4 or min(us) >= line_val - 1e-4:
            kept_tris.append([a, b, c])
            continue
        _emit_poly(_clip_poly_halfplane(poly, True, line_val))
        _emit_poly(_clip_poly_halfplane(poly, False, line_val))

    triangles[:] = kept_tris


def _snap_oct_ring(rad: float, role: str, is_mouth: bool = False) -> list[tuple[float, float]]:
    """
    8-vertex chamfered octagon ring oriented flat-to-axes.
    For ``role == 'female'``, adds a subtle self-supporting bridge-sag teardrop
    peak (+min(0.22, 0.14 * rad)) on the top two vertices (sin(ang) > 0.8) so
    horizontally printed sockets resist top-layer FDM sag while keeping lateral
    retention tight, and uses a larger elephant's-foot-friendly mouth lead-in.
    """
    r = float(rad)
    if is_mouth and role == "female":
        r += min(0.40, 0.28 * max(r, 0.5))
    peak = min(0.22, 0.14 * r) if role == "female" else 0.0
    pts: list[tuple[float, float]] = []
    for k in range(8):
        ang = (k + 0.5) * (2.0 * math.pi / 8.0)
        sa = math.sin(ang)
        rk = r + (peak if (peak > 0.0 and sa > 0.8) else 0.0)
        pts.append((rk * math.cos(ang), rk * sa))
    return pts


def _connector_polygon_2d(
    connector_type: str,
    r_m: float,
    clearance_mm: float,
    role: str,
    is_mouth: bool = False,
) -> list[tuple[float, float]]:
    """Return CCW 2D profile polygon centered at (0, 0)."""
    eff_tol = _effective_collar_clearance(r_m, clearance_mm)
    if connector_type == "dovetail":
        # Trapezoidal rail/slot footprint on contact plane
        half_neck = r_m * 0.72 + (eff_tol if role == "female" else 0.0)
        half_len = r_m * 1.15 + (eff_tol if role == "female" else 0.0)
        if is_mouth and role == "female":
            half_neck += 0.22
            half_len += 0.22
        ch = min(0.28, 0.25 * min(half_neck, half_len))
        return [
            (-half_neck + ch, -half_len),
            (half_neck - ch, -half_len),
            (half_neck, -half_len + ch),
            (half_neck, half_len - ch),
            (half_neck - ch, half_len),
            (-half_neck + ch, half_len),
            (-half_neck, half_len - ch),
            (-half_neck, -half_len + ch),
        ]
    # Octagonal chamfered-square snap peg (with teardrop peak & chamfer lead-in on female)
    r = r_m + (eff_tol if role == "female" else 0.0)
    return _snap_oct_ring(r, role=role, is_mouth=is_mouth)


def _connector_rings_local(
    connector_type: str,
    role: str,
    r_m: float,
    length_mm: float,
    clearance_mm: float,
) -> list[tuple[float, list[tuple[float, float]]]]:
    """
    Return ordered loft rings ``[(z_local, poly_2d), ...]`` starting at z_local=0.
    For ``role == 'male'``, z_local increases from 0 -> +length_mm (outward).
    For ``role == 'female'``, z_local decreases from 0 -> -(length_mm + max(0.40, eff_tol + 0.15)) (inward).
    """
    L = max(0.8, float(length_mm))
    eff_tol = _effective_collar_clearance(r_m, clearance_mm)

    def _rect8(hx: float, hy: float) -> list[tuple[float, float]]:
        ch = min(0.28, 0.25 * min(hx, hy))
        return [
            (-hx + ch, -hy),
            (hx - ch, -hy),
            (hx, -hy + ch),
            (hx, hy - ch),
            (hx - ch, hy),
            (-hx + ch, hy),
            (-hx, hy - ch),
            (-hx, -hy + ch),
        ]

    if connector_type == "dovetail":
        d_depth = max(0.8, L * 0.72)
        neck = r_m * 0.72
        head = r_m
        hlen = r_m * 1.15
        if role == "male":
            return [
                (0.0, _rect8(neck, hlen)),
                (d_depth * 0.80, _rect8(head, hlen)),
                (d_depth, _rect8(max(0.35, head - 0.20), max(0.35, hlen - 0.20))),
            ]
        # female dovetail slot (wider inside than neck opening)
        d_f = d_depth + eff_tol
        return [
            (0.0, _rect8(neck + eff_tol + 0.22, hlen + eff_tol + 0.22)),
            (-min(0.30, 0.22 * d_f), _rect8(neck + eff_tol, hlen + eff_tol)),
            (-d_f, _rect8(head + eff_tol, hlen + eff_tol)),
        ]

    # Snap peg (default)
    if role == "male":
        ridge = min(0.085, 0.055 * r_m)
        ch = min(0.55, 0.25 * L, 0.35 * r_m)
        tip_r = max(0.30, r_m - ch)
        return [
            (0.0, _snap_oct_ring(r_m, "male")),
            (0.50 * L, _snap_oct_ring(r_m, "male")),
            (0.65 * L, _snap_oct_ring(r_m + ridge, "male")),
            (0.80 * L, _snap_oct_ring(r_m, "male")),
            (L - ch, _snap_oct_ring(r_m, "male")),
            (L, _snap_oct_ring(tip_r, "male")),
        ]
    # female snap socket (with teardrop bridge-sag relief & elephant's-foot lead-in chamfer)
    r_f = r_m + eff_tol
    L_f = L + max(0.40, eff_tol + 0.15)
    groove = min(0.12, 0.10 * r_m)
    mouth_ch = min(0.36, 0.24 * L_f)
    return [
        (0.0, _snap_oct_ring(r_f, "female", is_mouth=True)),
        (-mouth_ch, _snap_oct_ring(r_f, "female")),
        (-0.50 * L, _snap_oct_ring(r_f, "female")),
        (-0.65 * L, _snap_oct_ring(r_f + groove, "female")),
        (-0.80 * L, _snap_oct_ring(r_f, "female")),
        (-L_f, _snap_oct_ring(r_f, "female")),
    ]


def _order_single_boundary_loop(
    directed_edges: list[tuple[int, int]],
) -> list[int] | None:
    """Chain directed boundary edges into a single simple closed cycle, else None."""
    if len(directed_edges) < 3:
        return None
    nxt_map: dict[int, int] = {}
    for u, v in directed_edges:
        if u in nxt_map:
            return None  # non-simple pinch
        nxt_map[u] = v
    if len(nxt_map) != len(directed_edges):
        return None
    start = directed_edges[0][0]
    loop = [start]
    cur = nxt_map[start]
    for _ in range(len(directed_edges)):
        if cur == start:
            return loop if len(loop) == len(directed_edges) else None
        if cur not in nxt_map:
            return None
        loop.append(cur)
        cur = nxt_map[cur]
    return None


def _unwrap_angles(angles: list[float]) -> list[float]:
    out = [angles[0]]
    for a in angles[1:]:
        diff = a - out[-1]
        while diff <= -math.pi:
            diff += 2.0 * math.pi
        while diff > math.pi:
            diff -= 2.0 * math.pi
        out.append(out[-1] + diff)
    return out


def _triangulate_collar_2d(
    outer_uv: list[tuple[float, float]],
    inner_uv: list[tuple[float, float]],
) -> list[tuple[tuple[str, int], tuple[str, int], tuple[str, int]]] | None:
    """
    Two-pointer angular collar stitcher connecting CCW outer ring ``outer_uv``
    to strictly contained CCW inner convex polygon ``inner_uv``.
    Returns list of triangles using ('o', idx) / ('i', idx) references.
    """
    m = len(outer_uv)
    k = len(inner_uv)
    if m < 3 or k < 3:
        return None

    o_ang_raw = [math.atan2(v, u) for u, v in outer_uv]
    i_ang_raw = [math.atan2(v, u) for u, v in inner_uv]

    # Rotate inner polygon so inner[0] aligns closest to outer[0]
    def _ang_dist(a: float, b: float) -> float:
        d = (b - a) % (2.0 * math.pi)
        return min(d, 2.0 * math.pi - d)

    shift = min(range(k), key=lambda j: _ang_dist(o_ang_raw[0], i_ang_raw[j]))
    i_order = [(shift + s) % k for s in range(k)]

    o_ang = _unwrap_angles(o_ang_raw)
    # Start inner angles near o_ang[0]
    i_raw_shifted = [i_ang_raw[idx] for idx in i_order]
    d0 = i_raw_shifted[0] - o_ang[0]
    while d0 > math.pi:
        d0 -= 2.0 * math.pi
    while d0 <= -math.pi:
        d0 += 2.0 * math.pi
    i_ang = _unwrap_angles([o_ang[0] + d0] + i_raw_shifted[1:])

    def _pt(ref: tuple[str, int]) -> tuple[float, float]:
        return outer_uv[ref[1]] if ref[0] == "o" else inner_uv[ref[1]]

    def _area2(r0: tuple[str, int], r1: tuple[str, int], r2: tuple[str, int]) -> float:
        x0, y0 = _pt(r0)
        x1, y1 = _pt(r1)
        x2, y2 = _pt(r2)
        return (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

    tris: list[tuple[tuple[str, int], tuple[str, int], tuple[str, int]]] = []
    oi = 0
    ii = 0
    while oi < m or ii < k:
        cur_o = ("o", oi % m)
        cur_i = ("i", i_order[ii % k])
        if oi >= m:
            # Must advance inner
            nxt_i = ("i", i_order[(ii + 1) % k])
            t = (cur_o, nxt_i, cur_i)
            if _area2(*t) <= 1e-10:
                return None
            tris.append(t)
            ii += 1
        elif ii >= k:
            # Must advance outer
            nxt_o = ("o", (oi + 1) % m)
            t = (cur_o, nxt_o, cur_i)
            if _area2(*t) <= 1e-10:
                return None
            tris.append(t)
            oi += 1
        else:
            next_o_ang = o_ang[oi + 1] if (oi + 1) < m else o_ang[0] + 2.0 * math.pi
            next_i_ang = i_ang[ii + 1] if (ii + 1) < k else i_ang[0] + 2.0 * math.pi
            nxt_o = ("o", (oi + 1) % m)
            nxt_i = ("i", i_order[(ii + 1) % k])
            t_o = (cur_o, nxt_o, cur_i)
            t_i = (cur_o, cur_i, cur_i)  # placeholder
            t_i = (cur_o, nxt_i, cur_i)
            a_o = _area2(*t_o)
            a_i = _area2(*t_i)
            prefer_o = next_o_ang <= next_i_ang
            if prefer_o and a_o > 1e-10:
                tris.append(t_o)
                oi += 1
            elif a_i > 1e-10:
                tris.append(t_i)
                ii += 1
            elif a_o > 1e-10:
                tris.append(t_o)
                oi += 1
            else:
                return None
    return tris


def _point_in_poly_2d(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-30) + x1):
            inside = not inside
    return inside


def _min_dist_to_poly_edges_2d(pt: tuple[float, float], poly: list[tuple[float, float]]) -> float:
    px, py = pt
    best = float("inf")
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-18:
            d = math.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
            d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        if d < best:
            best = d
    return best


def _find_coplanar_patch_component(
    vertices: list[list[float]],
    triangles: list[list[int]],
    normal: tuple[float, float, float],
    center_mm: tuple[float, float, float],
    plane_tol: float = 0.12,
    max_extent_uv: tuple[float, float] | None = None,
    clip_ranges: list[tuple[tuple[float, float, float], float, float]] | None = None,
) -> tuple[list[int], list[int], float] | None:
    """
    Find a connected coplanar patch of triangles facing ``normal`` whose plane
    passes near ``center_mm`` and whose outer loop encloses ``center_mm``.
    Returns ``(tri_indices, outer_loop_vert_ids, plane_d)``.
    """
    t1, t2, nn = _basis_from_normal(normal)
    d_target = _v_dot(center_mm, nn)

    # Filter candidate triangles coplanar with (nn, d_target) and aligned with +nn
    cands: list[int] = []
    for ti, (a, b, c) in enumerate(triangles):
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        da, db, dc = _v_dot(va, nn), _v_dot(vb, nn), _v_dot(vc, nn)
        if (
            abs(da - d_target) > plane_tol
            or abs(db - d_target) > plane_tol
            or abs(dc - d_target) > plane_tol
        ):
            continue
        fn = _v_norm(_v_cross(_v_sub(vb, va), _v_sub(vc, va)))
        if _v_dot(fn, nn) < 0.99:
            continue
        if clip_ranges:
            inside_clip = True
            for cax, clo, chi in clip_ranges:
                cu_mid = (_v_dot(va, cax) + _v_dot(vb, cax) + _v_dot(vc, cax)) / 3.0
                if cu_mid < clo or cu_mid > chi:
                    inside_clip = False
                    break
            if not inside_clip:
                continue
        if max_extent_uv is not None:
            hw, hh = max_extent_uv[0] * 0.65, max_extent_uv[1] * 0.65
            # Require ALL 3 vertices inside box so complete voxel quads are selected cleanly (no zig-zags!)
            inside_all = True
            for vp in (va, vb, vc):
                rel = (vp[0] - center_mm[0], vp[1] - center_mm[1], vp[2] - center_mm[2])
                if abs(_v_dot(rel, t1)) > hw + 1e-3 or abs(_v_dot(rel, t2)) > hh + 1e-3:
                    inside_all = False
                    break
            if not inside_all:
                continue
        cands.append(ti)

    if not cands:
        return None

    # Build edge adjacency among candidate triangles
    cand_set = set(cands)
    edge_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti in cands:
        a, b, c = triangles[ti]
        for x, y in ((a, b), (b, c), (c, a)):
            ek = (x, y) if x < y else (y, x)
            edge_tris[ek].append(ti)

    # Pick the connected component whose boundary contains center_mm (or closest centroid)
    visited: set[int] = set()
    best_comp: tuple[list[int], list[int], float] | None = None
    best_dist = float("inf")

    for start in cands:
        if start in visited:
            continue
        comp: list[int] = []
        q = deque([start])
        visited.add(start)
        while q:
            cur = q.popleft()
            comp.append(cur)
            a, b, c = triangles[cur]
            for x, y in ((a, b), (b, c), (c, a)):
                ek = (x, y) if x < y else (y, x)
                for nb in edge_tris[ek]:
                    if nb not in visited and nb in cand_set:
                        visited.add(nb)
                        q.append(nb)

        ec: Counter[tuple[int, int]] = Counter()
        for ti in comp:
            a, b, c = triangles[ti]
            ec[(a, b)] += 1
            ec[(b, c)] += 1
            ec[(c, a)] += 1
        bedges = [(u, v) for (u, v), cnt in ec.items() if cnt == 1 and ec.get((v, u), 0) == 0]
        loop = _order_single_boundary_loop(bedges)
        if loop is None:
            continue

        # Check projected containment of center_mm (at (0, 0))
        loop_uv = []
        d_sum = 0.0
        for vi in loop:
            rel = _v_sub(vertices[vi], center_mm)
            loop_uv.append((_v_dot(rel, t1), _v_dot(rel, t2)))
            d_sum += _v_dot(vertices[vi], nn)
        if not _point_in_poly_2d((0.0, 0.0), loop_uv):
            continue
        avg_d = d_sum / len(loop)
        if abs(avg_d - d_target) < best_dist:
            best_dist = abs(avg_d - d_target)
            best_comp = (comp, loop, avg_d)

    return best_comp


def _point_in_tri_2d(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    eps: float = 1e-4,
) -> bool:
    v0x, v0y = b[0] - a[0], b[1] - a[1]
    v1x, v1y = c[0] - a[0], c[1] - a[1]
    v2x, v2y = pt[0] - a[0], pt[1] - a[1]
    den = v0x * v1y - v1x * v0y
    if abs(den) < 1e-12:
        return False
    u = (v2x * v1y - v1x * v2y) / den
    v = (v0x * v2y - v2x * v0y) / den
    return u >= -eps and v >= -eps and (u + v) <= 1.0 + eps


def _seg_intersects_open_box_2d(
    p0: tuple[float, float],
    p1: tuple[float, float],
    half_box: float,
) -> bool:
    """Liang-Barsky test: does segment p0->p1 enter open square (-hb, +hb)^2?"""
    hb = half_box
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, p0[0] + hb), (dx, hb - p0[0]), (-dy, p0[1] + hb), (dy, hb - p0[1])):
        if abs(p) < 1e-12:
            if q <= 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t1 > t0 + 1e-6


def _quick_local_manifold_ok(vertices: list[list[float]], triangles: list[list[int]]) -> bool:
    """Fast check for 0 boundary edges, 0 non-manifold edges, 0 duplicate directed half-edges."""
    directed: Counter[tuple[int, int]] = Counter()
    undirected: Counter[tuple[int, int]] = Counter()
    for a, b, c in triangles:
        if a == b or b == c or c == a:
            return False
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1
            undirected[(u, v) if u < v else (v, u)] += 1
    if any(cnt != 1 for cnt in directed.values()):
        return False
    if any(cnt != 2 for cnt in undirected.values()):
        return False
    return True


def _stitch_planar_connector(
    vertices: list[list[float]],
    triangles: list[list[int]],
    normal: tuple[float, float, float],
    center_mm: tuple[float, float, float],
    role: str,
    connector_type: str,
    clearance_mm: float,
    r_m: float,
    length_mm: float,
    patch_max_uv: tuple[float, float] | None = None,
    clip_ranges: list[tuple[tuple[float, float, float], float, float]] | None = None,
    exact_r_m: bool = False,
) -> tuple[list[list[float]], list[list[int]], dict[str, Any]] | None:
    """
    Stitch a 100% 2-manifold planar collar connector (snap_peg or dovetail,
    male or female) onto the coplanar face of ``(vertices, triangles)`` facing
    ``normal`` around ``center_mm``.

    When ``exact_r_m=True``, rejects candidate patches that would shrink ``r_eff``
    below ``r_m`` (preserving matched male/female radii across paired joints).

    Returns ``(new_verts, new_tris, connector_meta)`` or ``None`` if the patch
    cannot safely accommodate the connector.
    """
    ctype = "dovetail" if connector_type == "dovetail" else "snap_peg"
    t1, t2, nn = _basis_from_normal(normal)
    eff_tol = _effective_collar_clearance(r_m, clearance_mm)

    if role == "female":
        if ctype == "dovetail":
            req_outer_r = float(r_m) * 1.22 + eff_tol + 0.28
        else:
            req_outer_r = float(r_m) + eff_tol + 0.38
    else:
        req_outer_r = (float(r_m) * 1.15 if ctype == "dovetail" else float(r_m)) + 0.15

    # Try candidate coplanar patches: requested extent -> full face -> compact local rectangles
    # (the local fallback handles concave/holed walls where a mortise was carved nearby).
    extent_candidates: list[tuple[float, float] | None] = []
    if patch_max_uv is not None:
        extent_candidates.append(patch_max_uv)
    extent_candidates.append(None)
    for factor in (1.55, 1.85, 2.2, 2.6, 3.2, 4.4):
        pad = max(1.15, req_outer_r * factor)
        extent_candidates.append((pad * 2.0, pad * 2.0))

    def _try_stitch_on_mesh(
        m_verts: list[list[float]],
        m_tris: list[list[int]],
        exts: list[tuple[float, float] | None],
        c_ranges: list[tuple[tuple[float, float, float], float, float]] | None,
    ) -> tuple[list[list[float]], list[list[int]], dict[str, Any]] | None:
        chosen = None
        for ext in exts:
            found = _find_coplanar_patch_component(
                m_verts,
                m_tris,
                nn,
                center_mm,
                plane_tol=0.12,
                max_extent_uv=ext,
                clip_ranges=c_ranges,
            )
            if found is None:
                continue
            cand_tris, cand_loop, cand_d = found
            c_on_plane = _v_add(center_mm, _v_scale(nn, cand_d - _v_dot(center_mm, nn)))
            outer_uv: list[tuple[float, float]] = []
            for vi in cand_loop:
                rel = _v_sub(m_verts[vi], c_on_plane)
                outer_uv.append((_v_dot(rel, t1), _v_dot(rel, t2)))

            min_bound = _min_dist_to_poly_edges_2d((0.0, 0.0), outer_uv)
            if min_bound < 0.75:
                continue
            max_inner_r = min_bound - 0.30
            if ctype == "dovetail":
                max_r = (max_inner_r - (eff_tol + 0.25 if role == "female" else 0.0)) / 1.22
            else:
                max_r = max_inner_r - (eff_tol + 0.28 if role == "female" else 0.0)
            r_eff = min(float(r_m), max_r)
            if exact_r_m and r_eff < float(r_m) - 1e-4:
                continue
            if exact_r_m:
                r_eff = float(r_m)
            if r_eff < 0.45:
                continue

            rings = _connector_rings_local(ctype, role, r_eff, length_mm, clearance_mm)
            inner_uv = rings[0][1]
            if any(
                (not _point_in_poly_2d(pt, outer_uv)) or (_min_dist_to_poly_edges_2d(pt, outer_uv) < 0.04)
                for pt in inner_uv
            ):
                continue
            collar_refs = _triangulate_collar_2d(outer_uv, inner_uv)
            if collar_refs is None:
                continue
            chosen = (cand_tris, cand_loop, cand_d, c_on_plane, outer_uv, r_eff, rings, collar_refs)
            break

        if chosen is None:
            return None

        patch_tris, outer_loop, _plane_d, c_on_plane, _outer_uv, r_eff, rings, collar_refs = chosen

        new_verts = [list(v) for v in m_verts]
        patch_set = set(patch_tris)
        new_tris = [list(t) for i, t in enumerate(m_tris) if i not in patch_set]

        def _to_world(u: float, v: float, z: float) -> list[float]:
            return [
                float(c_on_plane[0] + t1[0] * u + t2[0] * v + nn[0] * z),
                float(c_on_plane[1] + t1[1] * u + t2[1] * v + nn[1] * z),
                float(c_on_plane[2] + t1[2] * u + t2[2] * v + nn[2] * z),
            ]

        ring_vert_ids: list[list[int]] = []
        for z_loc, poly in rings:
            ids: list[int] = []
            for u, v in poly:
                ids.append(len(new_verts))
                new_verts.append(_to_world(u, v, z_loc))
            ring_vert_ids.append(ids)

        base_inner_ids = ring_vert_ids[0]
        for r0, r1, r2 in collar_refs:
            v0 = outer_loop[r0[1]] if r0[0] == "o" else base_inner_ids[r0[1]]
            v1 = outer_loop[r1[1]] if r1[0] == "o" else base_inner_ids[r1[1]]
            v2 = outer_loop[r2[1]] if r2[0] == "o" else base_inner_ids[r2[1]]
            new_tris.append([v0, v1, v2])

        k = len(base_inner_ids)
        for ri in range(len(ring_vert_ids) - 1):
            ra = ring_vert_ids[ri]
            rb = ring_vert_ids[ri + 1]
            for j in range(k):
                jn = (j + 1) % k
                new_tris.append([ra[j], ra[jn], rb[jn]])
                new_tris.append([ra[j], rb[jn], rb[j]])

        z_end = rings[-1][0]
        cap_center_id = len(new_verts)
        new_verts.append(_to_world(0.0, 0.0, z_end))
        last_ring = ring_vert_ids[-1]
        for j in range(k):
            jn = (j + 1) % k
            new_tris.append([last_ring[j], last_ring[jn], cap_center_id])

        actual_depth = abs(z_end)
        meta = {
            "type": ctype,
            "role": role,
            "axis": [round(float(nn[0]), 6), round(float(nn[1]), 6), round(float(nn[2]), 6)],
            "clearance_mm": round(float(_effective_collar_clearance(r_eff, clearance_mm)), 4),
            "radius_mm": round(float(r_eff), 3),
            "length_mm": round(float(actual_depth), 3),
            "center_mm": [round(float(c_on_plane[0]), 3), round(float(c_on_plane[1]), 3), round(float(c_on_plane[2]), 3)],
        }
        return new_verts, new_tris, meta

    res = _try_stitch_on_mesh(vertices, triangles, extent_candidates, clip_ranges)
    if res is not None:
        return res

    # Split-Window Fallback: isolate a clean convex square around center_mm by bisecting
    # coplanar face triangles along 4 lines (handles U-notched neck decks / nearby mortise holes).
    d_target = _v_dot(center_mm, nn)
    coplanar_tris: list[int] = []
    d_sum = 0.0
    for ti, (a, b, c) in enumerate(triangles):
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        da, db, dc = _v_dot(va, nn), _v_dot(vb, nn), _v_dot(vc, nn)
        if abs(da - d_target) > 0.12 or abs(db - d_target) > 0.12 or abs(dc - d_target) > 0.12:
            continue
        fn = _v_norm(_v_cross(_v_sub(vb, va), _v_sub(vc, va)))
        if _v_dot(fn, nn) > 0.99:
            coplanar_tris.append(ti)
            d_sum += (da + db + dc) / 3.0
    if not coplanar_tris:
        return None
    plane_d = d_sum / len(coplanar_tris)
    c_on_plane = _v_add(center_mm, _v_scale(nn, plane_d - _v_dot(center_mm, nn)))

    # Project coplanar triangles & their boundary edges onto (t1, t2) centered at c_on_plane
    ec: Counter[tuple[int, int]] = Counter()
    tri_uvs: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    for ti in coplanar_tris:
        a, b, c = triangles[ti]
        pts_uv = tuple(
            (_v_dot(_v_sub(vertices[vi], c_on_plane), t1), _v_dot(_v_sub(vertices[vi], c_on_plane), t2))
            for vi in (a, b, c)
        )
        tri_uvs.append(pts_uv)  # type: ignore[arg-type]
        ec[(a, b)] += 1
        ec[(b, c)] += 1
        ec[(c, a)] += 1
    bedges_uv = [
        (
            (_v_dot(_v_sub(vertices[u], c_on_plane), t1), _v_dot(_v_sub(vertices[u], c_on_plane), t2)),
            (_v_dot(_v_sub(vertices[v], c_on_plane), t1), _v_dot(_v_sub(vertices[v], c_on_plane), t2)),
        )
        for (u, v), cnt in ec.items()
        if cnt == 1 and ec.get((v, u), 0) == 0
    ]

    # Try compact half_box around req_outer_r (+extra margin for female teardrop peak)
    extra_td = 0.22 if (role == "female" and ctype == "snap_peg") else 0.0
    hb_candidates = [req_outer_r + 0.32 + extra_td]
    if extra_td == 0.0:
        hb_candidates.append(req_outer_r + 0.50)

    c1 = _v_dot(c_on_plane, t1)
    c2 = _v_dot(c_on_plane, t2)
    for half_box in hb_candidates:
        if half_box < 0.85:
            continue
        inner_hb = max(0.05, half_box - 0.04)
        # 13-point coverage test: 3x3 grid + 4 mid-edges
        test_pts = [
            (sx * half_box, sy * half_box)
            for sx in (-1.0, 0.0, 1.0)
            for sy in (-1.0, 0.0, 1.0)
        ] + [
            (-0.5 * half_box, 0.0),
            (0.5 * half_box, 0.0),
            (0.0, -0.5 * half_box),
            (0.0, 0.5 * half_box),
        ]
        if not all(any(_point_in_tri_2d(pt, a, b, c) for a, b, c in tri_uvs) for pt in test_pts):
            continue
        if any(_seg_intersects_open_box_2d(p0, p1, inner_hb) for p0, p1 in bedges_uv):
            continue

        # Copy mesh, bisect along 4 square lines, and stitch onto isolated square patch
        w_verts = [list(v) for v in vertices]
        w_tris = [list(t) for t in triangles]
        _split_coplanar_patch_by_line(w_verts, w_tris, nn, plane_d, t1, c1 - half_box)
        _split_coplanar_patch_by_line(w_verts, w_tris, nn, plane_d, t1, c1 + half_box)
        _split_coplanar_patch_by_line(w_verts, w_tris, nn, plane_d, t2, c2 - half_box)
        _split_coplanar_patch_by_line(w_verts, w_tris, nn, plane_d, t2, c2 + half_box)

        sq_ranges = [
            (t1, c1 - half_box - 0.02, c1 + half_box + 0.02),
            (t2, c2 - half_box - 0.02, c2 + half_box + 0.02),
        ]
        if clip_ranges:
            sq_ranges = list(clip_ranges) + sq_ranges
        sq_res = _try_stitch_on_mesh(w_verts, w_tris, [None], sq_ranges)
        if sq_res is not None and _quick_local_manifold_ok(sq_res[0], sq_res[1]):
            return sq_res

    return None


def _measure_voxel_backing_depth(
    voxels: set[tuple[int, int, int]],
    voxel_size_mm: float,
    origin_mm: tuple[float, float, float],
    center_mm: tuple[float, float, float],
    inward_axis: tuple[int, int, int],
    axis_nodes_mm: tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]] | None = None,
) -> float:
    """
    Measure contiguous solid backing depth (mm) in ``voxels`` starting at
    ``center_mm`` going along ``inward_axis``, summing exact ``_cell_span``
    widths when ``axis_nodes_mm`` is provided.
    """
    if not voxels:
        return 0.0
    S = float(voxel_size_mm)
    origin = (float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2]))

    if axis_nodes_mm is None:
        ox, oy, oz = origin
        ix = int(math.floor((center_mm[0] - ox + inward_axis[0] * 0.1 * S) / S))
        iy = int(math.floor((center_mm[1] - oy + inward_axis[1] * 0.1 * S) / S))
        iz = int(math.floor((center_mm[2] - oz + inward_axis[2] * 0.1 * S) / S))
        count = 0
        while (ix + count * inward_axis[0], iy + count * inward_axis[1], iz + count * inward_axis[2]) in voxels:
            count += 1
            if count > 200:
                break
        return count * S

    # Non-uniform rectilinear lookup: pick the cell index along each axis containing the probe point
    ax_idx = 0 if inward_axis[0] != 0 else (1 if inward_axis[1] != 0 else 2)
    ax_sign = inward_axis[ax_idx]
    probe_shift = 0.02 * S * ax_sign

    def _find_idx(ak: int, coord: float) -> int:
        # Check exact bounds across mapped indices and fallback range
        idx_set = {v[ak] for v in voxels}
        for ci in sorted(idx_set):
            lo, hi = _cell_span(ak, ci, S, origin, axis_nodes_mm)
            if lo - 1e-5 <= coord <= hi + 1e-5:
                return ci
        return int(math.floor((coord - origin[ak]) / S))

    cur = [
        _find_idx(0, center_mm[0] + (probe_shift if ax_idx == 0 else 0.0)),
        _find_idx(1, center_mm[1] + (probe_shift if ax_idx == 1 else 0.0)),
        _find_idx(2, center_mm[2] + (probe_shift if ax_idx == 2 else 0.0)),
    ]
    total_mm = 0.0
    steps = 0
    while (cur[0], cur[1], cur[2]) in voxels and steps < 200:
        lo, hi = _cell_span(ax_idx, cur[ax_idx], S, origin, axis_nodes_mm)
        total_mm += hi - lo
        cur[ax_idx] += ax_sign
        steps += 1
    return total_mm


def _measure_mesh_backing_depth(
    vertices: list[list[float]],
    triangles: list[list[int]],
    origin: tuple[float, float, float],
    inward_dir: tuple[float, float, float],
) -> float:
    """Raycast from slightly inside ``origin`` along ``inward_dir`` to estimate solid thickness."""
    d = _v_norm(inward_dir)
    o = _v_add(origin, _v_scale(d, 0.05))
    best_t = float("inf")
    for a, b, c in triangles:
        v0, v1, v2 = vertices[a], vertices[b], vertices[c]
        e1 = _v_sub(v1, v0)
        e2 = _v_sub(v2, v0)
        h = _v_cross(d, e2)
        det = _v_dot(e1, h)
        if abs(det) < 1e-10:
            continue
        inv_det = 1.0 / det
        s = _v_sub(o, v0)
        u = inv_det * _v_dot(s, h)
        if u < -1e-5 or u > 1.0 + 1e-5:
            continue
        q = _v_cross(s, e1)
        v = inv_det * _v_dot(d, q)
        if v < -1e-5 or u + v > 1.0 + 1e-5:
            continue
        t = inv_det * _v_dot(e2, q)
        if t > 0.05 and t < best_t:
            best_t = t
    return 0.0 if best_t == float("inf") else best_t


# ---------------------------------------------------------------------------
# Connected Components & Voxel Helpers
# ---------------------------------------------------------------------------

def _connected_components_6(voxels: set[tuple[int, int, int]]) -> list[set[tuple[int, int, int]]]:
    visited: set[tuple[int, int, int]] = set()
    comps: list[set[tuple[int, int, int]]] = []
    for start in sorted(voxels):
        if start in visited:
            continue
        comp: set[tuple[int, int, int]] = set()
        q = deque([start])
        visited.add(start)
        while q:
            cur = q.popleft()
            comp.add(cur)
            cx, cy, cz = cur
            for dx, dy, dz in _DIRS_6:
                nb = (cx + dx, cy + dy, cz + dz)
                if nb in voxels and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        comps.append(comp)
    comps.sort(key=lambda s: (-len(s), min(s)))
    return comps


def _is_6_connected(voxels: set[tuple[int, int, int]]) -> bool:
    if len(voxels) <= 1:
        return True
    start = next(iter(voxels))
    seen: set[tuple[int, int, int]] = {start}
    q = deque([start])
    while q:
        cx, cy, cz = q.popleft()
        for dx, dy, dz in _DIRS_6:
            nb = (cx + dx, cy + dy, cz + dz)
            if nb in voxels and nb not in seen:
                seen.add(nb)
                q.append(nb)
    return len(seen) == len(voxels)


def _snap_axis_to_cardinal(axis: list[float] | tuple[float, float, float]) -> tuple[int, int, int]:
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    m = max(abs(ax), abs(ay), abs(az))
    if m < 1e-9:
        return (0, 0, 1)
    if abs(ax) == m:
        return (1, 0, 0) if ax > 0 else (-1, 0, 0)
    if abs(ay) == m:
        return (0, 1, 0) if ay > 0 else (0, -1, 0)
    return (0, 0, 1) if az > 0 else (0, 0, -1)


# ---------------------------------------------------------------------------
# Public API: Orientation & Print Bed Packing
# ---------------------------------------------------------------------------

def _all_proper_cube_rotations() -> list[np.ndarray]:
    """Generate all 24 right-handed 90-degree orthogonal rotation matrices (det == +1)."""
    mats: list[np.ndarray] = []
    axes = [
        np.array([1, 0, 0], dtype=np.float64),
        np.array([-1, 0, 0], dtype=np.float64),
        np.array([0, 1, 0], dtype=np.float64),
        np.array([0, -1, 0], dtype=np.float64),
        np.array([0, 0, 1], dtype=np.float64),
        np.array([0, 0, -1], dtype=np.float64),
    ]
    for x in axes:
        for y in axes:
            if abs(float(np.dot(x, y))) > 0.1:
                continue
            z = np.cross(x, y)
            R = np.stack([x, y, z], axis=0)
            if round(float(np.linalg.det(R))) == 1:
                mats.append(R)
    return mats


_CUBE_ROTATIONS_24 = _all_proper_cube_rotations()


def _rotate_part_best_for_bed(part: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied part rotated by the best orthogonal 90° matrix (det=+1) with min_z=0."""
    p = copy.deepcopy(part)
    verts = np.asarray(p["vertices"], dtype=np.float64)
    tris = np.asarray(p["triangles"], dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return p

    # Precompute triangle normals & areas
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    safe_norms = np.where(areas[:, None] > 1e-12, cr / np.maximum(2.0 * areas[:, None], 1e-12), 0.0)
    tri_z_min = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])

    male_axes = [
        np.asarray(c["axis"], dtype=np.float64)
        for c in p.get("connectors", [])
        if c.get("role") == "male" and "axis" in c
    ]
    female_axes = [
        np.asarray(c["axis"], dtype=np.float64)
        for c in p.get("connectors", [])
        if c.get("role") == "female" and "axis" in c
    ]

    best_score = -float("inf")
    best_R = _CUBE_ROTATIONS_24[0]

    for R in _CUBE_ROTATIONS_24:
        r_verts = verts @ R.T
        min_z = float(r_verts[:, 2].min())
        max_z = float(r_verts[:, 2].max())
        height = max_z - min_z

        # Flat bottom contact area
        r_norms = safe_norms @ R.T
        rv0 = r_verts[tris[:, 0]]
        rv1 = r_verts[tris[:, 1]]
        rv2 = r_verts[tris[:, 2]]
        tri_min_z = np.minimum(np.minimum(rv0[:, 2], rv1[:, 2]), rv2[:, 2])
        tri_max_z = np.maximum(np.maximum(rv0[:, 2], rv1[:, 2]), rv2[:, 2])
        on_bed = (r_norms[:, 2] < -0.95) & (tri_min_z <= min_z + 0.08) & (tri_max_z <= min_z + 0.12)
        contact_area = float(areas[on_bed].sum())

        # Penalize unsupported downward overhangs (>45 deg from vertical, elevated above bed chamfer)
        tri_cz = (rv0[:, 2] + rv1[:, 2] + rv2[:, 2]) / 3.0
        overhang_mask = (r_norms[:, 2] < -0.7071) & (tri_cz > min_z + 0.45)
        overhang_area = float(areas[overhang_mask].sum())

        score = contact_area * 10.0 - overhang_area * 12.0 - height * 2.0

        # Avoid male pegs pointing straight down (-Z); prefer +Z!
        for ax in male_axes:
            raz = float((R @ ax)[2])
            if raz < -0.5:
                score -= 5000.0
            elif raz > 0.5:
                score += 600.0
            else:
                score -= 40.0

        # Prefer female sockets facing up or sideways over facing straight down
        for ax in female_axes:
            raz = float((R @ ax)[2])
            if raz < -0.5:
                score -= 120.0
            elif raz > 0.5:
                score += 80.0

        if score > best_score:
            best_score = score
            best_R = R

    r_verts = verts @ best_R.T
    mn = r_verts.min(axis=0)
    r_verts[:, 0] -= mn[0]
    r_verts[:, 1] -= mn[1]
    r_verts[:, 2] -= mn[2]
    p["vertices"] = [[float(x), float(y), float(z)] for x, y, z in r_verts]

    # Update connector axes and explode_dir with the same rotation
    for c in p.get("connectors", []):
        if "axis" in c:
            rax = best_R @ np.asarray(c["axis"], dtype=np.float64)
            c["axis"] = [round(float(rax[0]), 6), round(float(rax[1]), 6), round(float(rax[2]), 6)]
        if "center_mm" in c:
            rc = best_R @ np.asarray(c["center_mm"], dtype=np.float64) - mn
            c["center_mm"] = [round(float(rc[0]), 3), round(float(rc[1]), 3), round(float(rc[2]), 3)]

    ed = p.get("explode_dir", [0.0, 0.0, 0.0])
    red = best_R @ np.asarray(ed, dtype=np.float64)
    p["explode_dir"] = [float(red[0]), float(red[1]), float(red[2])]

    mx = r_verts.max(axis=0)
    p["bbox_mm"] = [float(mx[0]), float(mx[1]), float(mx[2])]
    return p


def orient_and_pack_parts_for_bed(
    parts: list[dict[str, Any]],
    bed_size_mm: tuple[float, float] = (220.0, 220.0),
    spacing_mm: float = 6.0,
) -> list[dict[str, Any]]:
    """
    Orient each part flat for support-free printing (avoiding male pegs pointing -Z),
    shift each part's ``min_z`` to exact ``0.0``, sort by color then footprint area,
    and pack cleanly with zero XY bounding box overlap centered on the print bed.

    Never mutates the input ``parts`` list or its dicts.
    """
    if not parts:
        return []

    oriented = [_rotate_part_best_for_bed(part) for part in parts]
    oriented.sort(
        key=lambda p: (
            _normalize_hex(p.get("color", "#CCCCCC")),
            -(p["bbox_mm"][0] * p["bbox_mm"][1]),
            p.get("part_id", ""),
        )
    )

    bed_w, bed_d = float(bed_size_mm[0]), float(bed_size_mm[1])
    gap = max(1.0, float(spacing_mm))

    # Choose packing width: prefer bed width minus margins, expand if a single part or total area needs it
    total_area = sum((p["bbox_mm"][0] + gap) * (p["bbox_mm"][1] + gap) for p in oriented)
    max_part_w = max(p["bbox_mm"][0] for p in oriented)
    usable_w = max(bed_w - 2.0 * gap, max_part_w)
    if total_area > usable_w * max(bed_d - 2.0 * gap, 1.0):
        usable_w = max(usable_w, math.sqrt(total_area) * 1.25)

    # 2D shelf packing
    placed: list[tuple[dict[str, Any], float, float]] = []
    cur_x = 0.0
    cur_y = 0.0
    row_h = 0.0
    for p in oriented:
        pw, pd, _ph = p["bbox_mm"]
        if cur_x > 0.0 and cur_x + pw > usable_w:
            cur_x = 0.0
            cur_y += row_h + gap
            row_h = 0.0
        placed.append((p, cur_x, cur_y))
        cur_x += pw + gap
        row_h = max(row_h, pd)

    layout_w = max(px + p["bbox_mm"][0] for p, px, _py in placed)
    layout_d = max(py + p["bbox_mm"][1] for p, _px, py in placed)
    off_x = (bed_w - layout_w) * 0.5
    off_y = (bed_d - layout_d) * 0.5

    result: list[dict[str, Any]] = []
    for p, px, py in placed:
        tx = px + off_x
        ty = py + off_y
        new_verts = [[float(v[0] + tx), float(v[1] + ty), float(v[2])] for v in p["vertices"]]
        # Guarantee exact min_z == 0.0
        mz = min(v[2] for v in new_verts) if new_verts else 0.0
        if mz != 0.0:
            for v in new_verts:
                v[2] -= mz
        p["vertices"] = new_verts
        for c in p.get("connectors", []):
            if "center_mm" in c:
                c["center_mm"] = [
                    round(float(c["center_mm"][0] + tx), 3),
                    round(float(c["center_mm"][1] + ty), 3),
                    round(float(c["center_mm"][2] - mz), 3),
                ]
        _, _, sz = _compute_bbox(new_verts)
        p["bbox_mm"] = sz
        result.append(p)

    return result


def _mesh_region_blind_subgrid(
    voxels: set[tuple[int, int, int]],
    blind_mortises: dict[tuple[int, int, int], dict[str, Any]],
    blind_tenons: dict[tuple[int, int, int], dict[str, Any]],
    voxel_size_mm: float,
    origin_mm: tuple[float, float, float],
    axis_nodes_mm: tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]] | None = None,
    stem_cells: dict[tuple[int, int, int], int] | None = None,
    tenon_axis: tuple[int, int, int] | None = None,
    clearance_mm: float = 0.20,
) -> tuple[list[list[float]], list[list[int]]]:
    """
    Mesh a voxel region containing half-voxel blind mortise pockets (parent),
    clearance-inset blind tenon plugs (child), and/or full-voxel Mechanism 1a
    ``stem_cells`` on a shared rectilinear sub-grid where affected indices
    subdivide into 3 contiguous slices ``[c0, c0 + lo_off, c1 - hi_off, c1]``.
    Guaranteed 100% closed 2-manifold.
    """
    stem_set = set(stem_cells.keys()) if (stem_cells and tenon_axis is not None) else set()
    all_cells = set(voxels) | set(blind_tenons.keys()) | stem_set
    if not all_cells:
        return [], []

    S = float(voxel_size_mm)
    tol = max(0.05, float(clearance_mm))
    origin = (float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2]))
    min_c = [min(p[k] for p in all_cells) for k in range(3)]
    max_c = [max(p[k] for p in all_cells) for k in range(3)]

    # Per (axis_idx, cell_idx): (lo_off, hi_off) sub-split widths inside [c0, c1]
    axis_lo_off: list[dict[int, float]] = [{}, {}, {}]
    axis_hi_off: list[dict[int, float]] = [{}, {}, {}]

    def _register_split(ak: int, ci: int, lo_off: float, hi_off: float) -> None:
        c0, c1 = _cell_span(ak, ci, S, origin, axis_nodes_mm)
        w = c1 - c0
        lo_c = max(0.05, min(float(lo_off), 0.44 * w))
        hi_c = max(0.05, min(float(hi_off), 0.44 * w))
        if lo_c + hi_c >= w - 0.04:
            scale = (0.86 * w) / (lo_c + hi_c)
            lo_c *= scale
            hi_c *= scale
        axis_lo_off[ak][ci] = max(axis_lo_off[ak].get(ci, 0.0), lo_c)
        axis_hi_off[ak][ci] = max(axis_hi_off[ak].get(ci, 0.0), hi_c)

    if stem_set and tenon_axis is not None:
        eff_stem_tol = _effective_tenon_clearance(tol, stem_set, tenon_axis)
        t_ax = 0 if tenon_axis[0] != 0 else (1 if tenon_axis[1] != 0 else 2)
        t_u, t_v = [k for k in range(3) if k != t_ax]
        for p in stem_set:
            u0, u1 = _cell_span(t_u, p[t_u], S, origin, axis_nodes_mm)
            v0, v1 = _cell_span(t_v, p[t_v], S, origin, axis_nodes_mm)
            lu = min(eff_stem_tol, 0.32 * (u1 - u0))
            lv = min(eff_stem_tol, 0.32 * (v1 - v0))
            _register_split(t_u, p[t_u], lu, lu)
            _register_split(t_v, p[t_v], lv, lv)

    for p0, bm in blind_mortises.items():
        ax = bm["axis"]
        ax_i = 0 if ax[0] != 0 else (1 if ax[1] != 0 else 2)
        u_i, v_i = [k for k in range(3) if k != ax_i]
        _register_split(u_i, p0[u_i], bm["m_u"], bm["m_u"])
        _register_split(v_i, p0[v_i], bm["m_v"], bm["m_v"])
        # Cap axial pocket depth to 0.44 * aw so opposing pockets on the same slice always leave a solid mid-wall
        c0, c1 = _cell_span(ax_i, p0[ax_i], S, origin, axis_nodes_mm)
        aw = c1 - c0
        d = min(bm["depth_mm"], 0.44 * aw)
        if ax[ax_i] > 0:
            axis_hi_off[ax_i][p0[ax_i]] = max(axis_hi_off[ax_i].get(p0[ax_i], 0.0), d)
            axis_lo_off[ax_i].setdefault(p0[ax_i], 0.0)
        else:
            axis_lo_off[ax_i][p0[ax_i]] = max(axis_lo_off[ax_i].get(p0[ax_i], 0.0), d)
            axis_hi_off[ax_i].setdefault(p0[ax_i], 0.0)

    for p0, bt in blind_tenons.items():
        ax = bt["axis"]
        ax_i = 0 if ax[0] != 0 else (1 if ax[1] != 0 else 2)
        u_i, v_i = [k for k in range(3) if k != ax_i]
        _register_split(u_i, p0[u_i], bt["ins_u"], bt["ins_u"])
        _register_split(v_i, p0[v_i], bt["ins_v"], bt["ins_v"])
        c0, c1 = _cell_span(ax_i, p0[ax_i], S, origin, axis_nodes_mm)
        aw = c1 - c0
        t_len = max(0.16, min(bt["t_len"], 0.42 * aw))
        if ax[ax_i] > 0:
            axis_hi_off[ax_i][p0[ax_i]] = max(axis_hi_off[ax_i].get(p0[ax_i], 0.0), t_len)
            axis_lo_off[ax_i].setdefault(p0[ax_i], 0.0)
        else:
            axis_lo_off[ax_i][p0[ax_i]] = max(axis_lo_off[ax_i].get(p0[ax_i], 0.0), t_len)
            axis_hi_off[ax_i].setdefault(p0[ax_i], 0.0)

    # Build contiguous node arrays and map each integer cell index -> list of sub-indices
    node_coords: list[list[float]] = [[], [], []]
    cell_sub_ranges: list[dict[int, list[int]]] = [{}, {}, {}]
    cell_slice_kind: list[dict[int, list[str]]] = [{}, {}, {}]  # 'lo', 'mid', 'hi', or 'full'
    for ak in range(3):
        coords: list[float] = []
        last_hi = 0.0
        for ci in range(min_c[ak], max_c[ak] + 1):
            c0, c1 = _cell_span(ak, ci, S, origin, axis_nodes_mm)
            w = c1 - c0
            lo_o = axis_lo_off[ak].get(ci, 0.0)
            hi_o = axis_hi_off[ak].get(ci, 0.0)
            if lo_o > 1e-4 and hi_o > 1e-4 and lo_o + hi_o >= w - 0.02:
                scale = (0.88 * w) / (lo_o + hi_o)
                lo_o *= scale
                hi_o *= scale
            cuts: list[float] = [c0]
            kinds: list[str] = []
            if lo_o > 1e-4 and hi_o > 1e-4 and lo_o + hi_o < w - 1e-3:
                cuts.extend([c0 + lo_o, c1 - hi_o])
                kinds = ["lo", "mid", "hi"]
            elif lo_o > 1e-4 and lo_o < w - 1e-3:
                cuts.append(c0 + lo_o)
                kinds = ["lo", "hi"]
            elif hi_o > 1e-4 and hi_o < w - 1e-3:
                cuts.append(c1 - hi_o)
                kinds = ["lo", "hi"]
            else:
                kinds = ["full"]
            start_s = len(coords)
            coords.extend(cuts)
            cell_sub_ranges[ak][ci] = list(range(start_s, start_s + len(kinds)))
            cell_slice_kind[ak][ci] = kinds
            last_hi = c1
        coords.append(last_hi)
        node_coords[ak] = coords

    # Optional tip-pull on deepest stem slice if no cap voxel or blind op shares that slice
    if stem_set and tenon_axis is not None:
        t_ax = 0 if tenon_axis[0] != 0 else (1 if tenon_axis[1] != 0 else 2)
        t_sign = tenon_axis[t_ax]
        deep_w = min(p[t_ax] for p in stem_set) if t_sign > 0 else max(p[t_ax] for p in stem_set)
        has_cap_or_blind = any(p[t_ax] == deep_w for p in voxels) or any(p[t_ax] == deep_w for p in blind_tenons)
        if not has_cap_or_blind:
            d_lo, d_hi = _cell_span(t_ax, deep_w, S, origin, axis_nodes_mm)
            tip_pull = min(0.25, 0.20 * (d_hi - d_lo))
            if t_sign > 0 and deep_w == min_c[t_ax]:
                if node_coords[t_ax][1] - (node_coords[t_ax][0] + tip_pull) > 0.05:
                    node_coords[t_ax][0] += tip_pull
            elif t_sign < 0 and deep_w == max_c[t_ax]:
                if (node_coords[t_ax][-1] - tip_pull) - node_coords[t_ax][-2] > 0.05:
                    node_coords[t_ax][-1] -= tip_pull

    # Populate occupied sub-cells
    sub_occupied: set[tuple[int, int, int]] = set()
    for vx, vy, vz in voxels:
        bm = blind_mortises.get((vx, vy, vz))
        xs_r = cell_sub_ranges[0][vx]
        ys_r = cell_sub_ranges[1][vy]
        zs_r = cell_sub_ranges[2][vz]
        if bm is None:
            for sx in xs_r:
                for sy in ys_r:
                    for sz in zs_r:
                        sub_occupied.add((sx, sy, sz))
        else:
            ax = bm["axis"]
            ax_i = 0 if ax[0] != 0 else (1 if ax[1] != 0 else 2)
            u_i, v_i = [k for k in range(3) if k != ax_i]
            ukinds = cell_slice_kind[u_i][(vx, vy, vz)[u_i]]
            vkinds = cell_slice_kind[v_i][(vx, vy, vz)[v_i]]
            akinds = cell_slice_kind[ax_i][(vx, vy, vz)[ax_i]]
            front_kind = "hi" if ax[ax_i] > 0 else "lo"
            for ix_k, sx in enumerate(xs_r):
                for iy_k, sy in enumerate(ys_r):
                    for iz_k, sz in enumerate(zs_r):
                        ks = (
                            cell_slice_kind[0][vx][ix_k],
                            cell_slice_kind[1][vy][iy_k],
                            cell_slice_kind[2][vz][iz_k],
                        )
                        is_pocket = (
                            ks[u_i] == "mid"
                            and ks[v_i] == "mid"
                            and ks[ax_i] == front_kind
                            and "mid" in ukinds
                            and "mid" in vkinds
                            and front_kind in akinds
                        )
                        if not is_pocket:
                            sub_occupied.add((sx, sy, sz))

    # Add full-voxel Mechanism 1a stem_cells if present (never drop them when blind_mortises coexist!)
    if stem_set and tenon_axis is not None:
        t_ax = 0 if tenon_axis[0] != 0 else (1 if tenon_axis[1] != 0 else 2)
        t_u, t_v = [k for k in range(3) if k != t_ax]
        stem_by_w: dict[int, set[tuple[int, int]]] = defaultdict(set)
        for p in stem_set:
            stem_by_w[p[t_ax]].add((p[t_u], p[t_v]))
        cap_by_w: dict[int, set[tuple[int, int]]] = defaultdict(set)
        for p in voxels:
            cap_by_w[p[t_ax]].add((p[t_u], p[t_v]))
        for p in stem_set:
            pw, pu, pv = p[t_ax], p[t_u], p[t_v]
            layer_set = stem_by_w[pw] | cap_by_w.get(pw, set())
            xs_r = cell_sub_ranges[0][p[0]]
            ys_r = cell_sub_ranges[1][p[1]]
            zs_r = cell_sub_ranges[2][p[2]]
            for ix_k, sx in enumerate(xs_r):
                for iy_k, sy in enumerate(ys_r):
                    for iz_k, sz in enumerate(zs_r):
                        ks = (
                            cell_slice_kind[0][p[0]][ix_k],
                            cell_slice_kind[1][p[1]][iy_k],
                            cell_slice_kind[2][p[2]][iz_k],
                        )
                        ku, kv = ks[t_u], ks[t_v]
                        du = -1 if ku == "lo" else (1 if ku == "hi" else 0)
                        dv = -1 if kv == "lo" else (1 if kv == "hi" else 0)
                        if du == 0 and dv == 0:
                            ok = True
                        elif dv == 0:
                            ok = (pu + du, pv) in layer_set
                        elif du == 0:
                            ok = (pu, pv + dv) in layer_set
                        else:
                            ok = (
                                (pu + du, pv) in layer_set
                                and (pu, pv + dv) in layer_set
                                and (pu + du, pv + dv) in layer_set
                            )
                        if ok:
                            sub_occupied.add((sx, sy, sz))

    # Add blind tenon plugs on child
    for p0, bt in blind_tenons.items():
        ax = bt["axis"]
        ax_i = 0 if ax[0] != 0 else (1 if ax[1] != 0 else 2)
        u_i, v_i = [k for k in range(3) if k != ax_i]
        front_kind = "hi" if ax[ax_i] > 0 else "lo"
        xs_r = cell_sub_ranges[0][p0[0]]
        ys_r = cell_sub_ranges[1][p0[1]]
        zs_r = cell_sub_ranges[2][p0[2]]
        for ix_k, sx in enumerate(xs_r):
            for iy_k, sy in enumerate(ys_r):
                for iz_k, sz in enumerate(zs_r):
                    ks = (
                        cell_slice_kind[0][p0[0]][ix_k],
                        cell_slice_kind[1][p0[1]][iy_k],
                        cell_slice_kind[2][p0[2]][iz_k],
                    )
                    if ks[u_i] == "mid" and ks[v_i] == "mid" and ks[ax_i] == front_kind:
                        sub_occupied.add((sx, sy, sz))

    verts, tris, _ = _mesh_rectilinear_grid(
        sub_occupied, node_coords[0], node_coords[1], node_coords[2]
    )
    cv, ct, _ = _compact_and_clean(verts, tris)
    return cv, ct


def _resolve_ej_center_mm(
    ej: dict[str, Any],
    S: float,
    origin: tuple[float, float, float],
    axis_nodes_mm: tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]] | None,
    axis_card: tuple[int, int, int],
) -> tuple[float, float, float] | None:
    if ej.get("center_mm") is not None:
        cm = ej["center_mm"]
        return (float(cm[0]), float(cm[1]), float(cm[2]))
    if ej.get("target_voxel_face") is not None:
        tvf = ej["target_voxel_face"]
        vx, vy, vz = tvf["voxel"]
        fn = _snap_axis_to_cardinal(tvf.get("normal", axis_card))
        xs0, xs1 = _cell_span(0, int(vx), S, origin, axis_nodes_mm)
        ys0, ys1 = _cell_span(1, int(vy), S, origin, axis_nodes_mm)
        zs0, zs1 = _cell_span(2, int(vz), S, origin, axis_nodes_mm)
        cx_mm = xs1 if fn[0] > 0 else (xs0 if fn[0] < 0 else 0.5 * (xs0 + xs1))
        cy_mm = ys1 if fn[1] > 0 else (ys0 if fn[1] < 0 else 0.5 * (ys0 + ys1))
        cz_mm = zs1 if fn[2] > 0 else (zs0 if fn[2] < 0 else 0.5 * (zs0 + zs1))
        return (cx_mm, cy_mm, cz_mm)
    return None

def _optimize_interior_voxels(grid: dict[tuple[int, int, int], str]) -> dict[tuple[int, int, int], str]:
    """
    Step 1: Local multi-source surface-BFS inward propagation within each
    6-connected solid component. Horizontal neighbors carry weight 2 and vertical
    neighbors weight 1 so two-tone vertical limbs fill each half cleanly with its
    surrounding surface color, while uniform-shell solids collapse 100% to shell color.
    """
    out = dict(grid)
    vset = set(grid.keys())
    for comp in _connected_components_6(vset):
        surface = {
            v for v in comp
            if any((v[0] + dx, v[1] + dy, v[2] + dz) not in vset for dx, dy, dz in _DIRS_6)
        }
        unassigned = set(comp) - surface
        if not unassigned:
            continue
        surf_freq = Counter(grid[v] for v in surface)
        while unassigned:
            updates: dict[tuple[int, int, int], str] = {}
            for v in unassigned:
                cx, cy, cz = v
                weights: Counter[str] = Counter()
                for dx, dy, dz in _DIRS_6:
                    nb = (cx + dx, cy + dy, cz + dz)
                    if nb in comp and nb not in unassigned:
                        w = 2 if dz == 0 else 1
                        weights[out[nb]] += w
                if weights:
                    best_col = min(
                        weights.keys(),
                        key=lambda col: (-weights[col], -surf_freq[col], col),
                    )
                    updates[v] = best_col
            if not updates:
                fallback = surf_freq.most_common(1)[0][0] if surf_freq else out[next(iter(comp))]
                for v in unassigned:
                    out[v] = fallback
                break
            out.update(updates)
            unassigned.difference_update(updates.keys())
    return out


def _merge_micro_islands(
    grid: dict[tuple[int, int, int], str],
    min_island_voxels: int,
) -> dict[tuple[int, int, int], str]:
    """Step 2: Recolor 6-connected same-color islands smaller than ``min_island_voxels``."""
    if min_island_voxels <= 1:
        return dict(grid)
    out = dict(grid)
    for _ in range(12):
        changed = False
        by_color: dict[str, set[tuple[int, int, int]]] = defaultdict(set)
        for v, col in out.items():
            by_color[col].add(v)
        small: list[tuple[int, set[tuple[int, int, int]], str]] = []
        for col, vset in by_color.items():
            for comp in _connected_components_6(vset):
                if len(comp) < min_island_voxels:
                    small.append((len(comp), comp, col))
        if not small:
            break
        small.sort(key=lambda item: item[0])
        for _sz, comp, col in small:
            nb_colors: Counter[str] = Counter()
            for vx, vy, vz in comp:
                for dx, dy, dz in _DIRS_6:
                    nb = (vx + dx, vy + dy, vz + dz)
                    if nb in out and out[nb] != col:
                        nb_colors[out[nb]] += 1
            if nb_colors:
                target = nb_colors.most_common(1)[0][0]
                for v in comp:
                    out[v] = target
                changed = True
        if not changed:
            break
    return out


def _find_best_contact_patch(
    child_voxels: set[tuple[int, int, int]],
    parent_voxels: set[tuple[int, int, int]],
    axis: tuple[int, int, int],
) -> list[tuple[int, int, int]]:
    """
    Return all child voxels that directly touch ``parent_voxels`` along ``-axis``
    (i.e. ``c - axis in parent_voxels``).
    """
    neg = _OPPOSITE_DIR[axis]
    return [
        c for c in sorted(child_voxels)
        if (c[0] + neg[0], c[1] + neg[1], c[2] + neg[2]) in parent_voxels
    ]


def _pick_attachment_axis(
    child_voxels: set[tuple[int, int, int]],
    parent_voxels: set[tuple[int, int, int]],
    all_occupied: set[tuple[int, int, int]] | None = None,
) -> tuple[tuple[int, int, int], list[tuple[int, int, int]]] | None:
    """
    Choose the single best outward unit axis ``n`` (child pulls off along +n).
    Prioritizes directions with exposed outer faces (critical so flush pixel
    inlays like eyes/mouths/hearts pull out of their visible face normal!),
    then parent contact face count, then friendly orientation tie-breaker.
    """
    priority = {
        (0, 0, 1): 6,
        (0, -1, 0): 5,
        (0, 1, 0): 4,
        (1, 0, 0): 3,
        (-1, 0, 0): 2,
        (0, 0, -1): 1,
    }
    best_axis: tuple[int, int, int] | None = None
    best_contacts: list[tuple[int, int, int]] = []
    best_key = (-1, -1, -1)
    for d in _DIRS_6:
        contacts = _find_best_contact_patch(child_voxels, parent_voxels, d)
        if not contacts:
            continue
        if all_occupied is not None:
            exposed = sum(
                1 for cx, cy, cz in child_voxels
                if (cx + d[0], cy + d[1], cz + d[2]) not in all_occupied
            )
            # Only count child voxels whose +d face is open air (surface-accessible pull axis)
            has_open = 1 if exposed > 0 else 0
            key = (has_open, exposed, len(contacts) * 2 + priority[d])
        else:
            key = (1, len(contacts), priority[d])
        if key > best_key:
            best_key = key
            best_axis = d
            best_contacts = contacts
    if best_axis is None:
        return None
    return best_axis, best_contacts


def _find_largest_contact_rectangle(
    contacts: list[tuple[int, int, int]],
    axis: tuple[int, int, int],
) -> tuple[tuple[int, int, int], int, int, tuple[float, float, float]]:
    """
    Find the largest axis-aligned rectangular sub-patch of contact voxels.
    Returns ``(anchor_voxel, width_u, height_v, center_offset_in_voxel_units)``.
    """
    ax_idx = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
    uv_axes = [i for i in range(3) if i != ax_idx]
    u_idx, v_idx = uv_axes[0], uv_axes[1]

    # Group by W plane and pick the plane with most contacts
    by_w: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for c in contacts:
        by_w[c[ax_idx]].add((c[u_idx], c[v_idx]))
    best_w = max(by_w.keys(), key=lambda w: len(by_w[w]))
    pts = by_w[best_w]

    u_min = min(p[0] for p in pts)
    u_max = max(p[0] for p in pts)
    v_min = min(p[1] for p in pts)
    v_max = max(p[1] for p in pts)

    # Histogram maximal rectangle algorithm
    heights = [0] * (u_max - u_min + 1)
    best_area = 0
    best_rect = (u_min, v_min, 1, 1)
    for vv in range(v_min, v_max + 1):
        for ui in range(len(heights)):
            uu = u_min + ui
            heights[ui] = heights[ui] + 1 if (uu, vv) in pts else 0
        # Largest rectangle in histogram
        stack: list[int] = []
        for i in range(len(heights) + 1):
            cur_h = heights[i] if i < len(heights) else 0
            while stack and heights[stack[-1]] > cur_h:
                h = heights[stack.pop()]
                left = stack[-1] + 1 if stack else 0
                w = i - left
                area = w * h
                if area > best_area:
                    best_area = area
                    best_rect = (u_min + left, vv - h + 1, w, h)
            stack.append(i)

    ru, rv, rw, rh = best_rect
    anchor = [0, 0, 0]
    anchor[ax_idx] = best_w
    anchor[u_idx] = ru
    anchor[v_idx] = rv
    # Plane between parent (best_w - sign) and child (best_w)
    sign = axis[ax_idx]
    center = [0.0, 0.0, 0.0]
    center[ax_idx] = best_w + (0.0 if sign > 0 else 1.0)
    center[u_idx] = ru + rw * 0.5
    center[v_idx] = rv + rh * 0.5
    return (anchor[0], anchor[1], anchor[2]), rw, rh, (center[0], center[1], center[2])


def separate_voxels_by_color_glue_free(
    voxel_grid: dict[tuple[int, int, int], str],
    voxel_size_mm: float = 3.0,
    clearance_mm: float = 0.20,
    connector_type: str = "auto",
    group_name: str = "Model",
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    min_island_voxels: int = 1,
    extra_joints: list[dict[str, Any]] | None = None,
    axis_nodes_mm: tuple[
        dict[int, tuple[float, float]],
        dict[int, tuple[float, float]],
        dict[int, tuple[float, float]],
    ] | None = None,
) -> dict[str, Any]:
    """
    Separate a multi-color integer voxel grid into 100% watertight, 2-manifold,
    glue-free 3D-printable parts using:
      - Mechanism 1: Inward Pixel Mortise & Clearance-Inset Tenon Plugs
        (non-uniform rectilinear sub-grid ``[c0, c0 + t_loc, c1 - t_loc, c1]``).
      - Mechanism 2: Planar Collar-Stitched Snap-Fit Pegs/Sockets & Sliding Dovetails
        (for block-to-block interfaces and ``extra_joints``).

    Optional ``axis_nodes_mm`` specifies physical ``(lo, hi)`` millimeter spans per
    integer cell index along each axis ``(x_map, y_map, z_map)`` (e.g. thinner
    outer-layer Minecraft skin relief).

    See module docstring for the exact ``extra_joints`` schema.
    """
    if not voxel_grid:
        return {
            "assembled_parts": [],
            "print_bed_parts": [],
            "unified_mesh": None,
            "palette": [],
            "connectors_summary": [],
        }

    S = max(0.8, float(voxel_size_mm))
    tol = max(0.05, float(clearance_mm))
    ox, oy, oz = float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2])
    origin = (ox, oy, oz)

    norm_grid: dict[tuple[int, int, int], str] = {
        (int(k[0]), int(k[1]), int(k[2])): _normalize_hex(v)
        for k, v in voxel_grid.items()
    }

    # Build single shared unified multi-color mesh from original surface colors
    all_occ = set(norm_grid.keys())
    # Strictly interior voxels (all 6 neighbors occupied): ONLY these may ever be
    # full-voxel carved by Mechanism 1a, guaranteeing 0 exterior skin holes and 0 warped colors!
    interior_voxels: set[tuple[int, int, int]] = {
        v for v in all_occ
        if all((v[0] + dx, v[1] + dy, v[2] + dz) in all_occ for dx, dy, dz in _DIRS_6)
    }
    min_x = min(v[0] for v in all_occ)
    max_x = max(v[0] for v in all_occ)
    min_y = min(v[1] for v in all_occ)
    max_y = max(v[1] for v in all_occ)
    min_z = min(v[2] for v in all_occ)
    max_z = max(v[2] for v in all_occ)
    u_xs = _build_axis_nodes(0, min_x, max_x, S, origin, axis_nodes_mm)
    u_ys = _build_axis_nodes(1, min_y, max_y, S, origin, axis_nodes_mm)
    u_zs = _build_axis_nodes(2, min_z, max_z, S, origin, axis_nodes_mm)
    u_shifted = {(x - min_x, y - min_y, z - min_z) for x, y, z in all_occ}
    u_verts, u_tris, u_tmeta = _mesh_rectilinear_grid(u_shifted, u_xs, u_ys, u_zs)
    u_tcols: list[str] = [
        norm_grid[(ix + min_x, iy + min_y, iz + min_z)]
        for ix, iy, iz, _d in u_tmeta
    ]
    unified_mesh = _make_part_dict(
        part_id=f"{group_name.lower().replace(' ', '_')}_unified",
        name=f"{group_name} (Unified)",
        group=group_name,
        color=Counter(norm_grid.values()).most_common(1)[0][0],
        vertices=u_verts,
        triangles=u_tris,
        triangle_colors=u_tcols,
        explode_dir=[0.0, 0.0, 0.0],
        connectors=[],
    )

    # Step 1: Optimize strictly interior voxels
    opt_grid = _optimize_interior_voxels(norm_grid)
    # Step 2: Merge micro islands if requested
    opt_grid = _merge_micro_islands(opt_grid, min_island_voxels)

    # Step 3: Find 6-connected same-color components
    by_color: dict[str, set[tuple[int, int, int]]] = defaultdict(set)
    for pos, col in opt_grid.items():
        by_color[col].add(pos)

    regions: list[dict[str, Any]] = []
    for col, vset in by_color.items():
        for comp in _connected_components_6(vset):
            regions.append({
                "color": col,
                "voxels": set(comp),
                "orig_voxels": set(comp),
                "stem_cells": {},       # voxel -> depth int (for Mechanism 1a tenon)
                "tenon_axis": None,     # outward unit axis +n
                "blind_mortises": {},   # p0 -> {axis, depth_mm, m_u, m_v} (Mechanism 1b parent)
                "blind_tenons": {},     # p0 -> {axis, depth_mm, t_len, ins_u, ins_v} (Mechanism 1b child)
                "parent_idx": None,
                "attach_axis": None,
                "explode_dir": [0.0, 0.0, 0.0],
                "connectors": [],
            })

    regions.sort(key=lambda r: (-len(r["voxels"]), r["color"], min(r["voxels"])))

    # Protect extra_joints keep-out voxel volumes from Mechanism 1 carving
    protected_joint_voxels: set[tuple[int, int, int]] = set()
    used_blind_voxels: set[tuple[int, int, int]] = set()
    collar_joint_pairs: list[dict[str, Any]] = []

    if extra_joints:
        for ej in extra_joints:
            axis_raw = ej.get("axis", [0.0, 0.0, 1.0])
            axis_card = _snap_axis_to_cardinal(axis_raw)
            neg = _OPPOSITE_DIR[axis_card]
            c_mm = _resolve_ej_center_mm(ej, S, origin, axis_nodes_mm, axis_card)
            if c_mm is None:
                continue
            j_tol = float(ej.get("clearance_mm", tol))
            req_r = float(ej.get("peg_radius_mm") if ej.get("peg_radius_mm") is not None else min(2.8, 0.65 * S))
            req_d = float(ej.get("peg_length_mm") if ej.get("peg_length_mm") is not None else min(4.5, 1.8 * S)) + max(0.9, 0.30 * S) + 0.4
            tang_pad = req_r + j_tol + 0.65
            t1, t2, _nn = _basis_from_normal(axis_card)
            ax_i = 0 if neg[0] != 0 else (1 if neg[1] != 0 else 2)
            ax_s = neg[ax_i]
            u_i, v_i = [k for k in range(3) if k != ax_i]
            c_ax = c_mm[ax_i]
            for vx, vy, vz in all_occ:
                x0, x1 = _cell_span(0, vx, S, origin, axis_nodes_mm)
                y0, y1 = _cell_span(1, vy, S, origin, axis_nodes_mm)
                z0, z1 = _cell_span(2, vz, S, origin, axis_nodes_mm)
                spans = ((x0, x1), (y0, y1), (z0, z1))
                # Check axial overlap with [0, req_d] inward along neg from c_mm
                alo, ahi = spans[ax_i]
                if ax_s > 0:
                    in_lo, in_hi = alo - c_ax, ahi - c_ax
                else:
                    in_lo, in_hi = c_ax - ahi, c_ax - alo
                if in_hi < -0.05 or in_lo > req_d:
                    continue
                # Check tangential 2D overlap with [-tang_pad, +tang_pad]^2
                # (project box corners relative to c_mm onto t1, t2)
                us: list[float] = []
                vs: list[float] = []
                for bx in (x0, x1):
                    for by in (y0, y1):
                        for bz in (z0, z1):
                            rel = (bx - c_mm[0], by - c_mm[1], bz - c_mm[2])
                            us.append(_v_dot(rel, t1))
                            vs.append(_v_dot(rel, t2))
                if max(us) >= -tang_pad and min(us) <= tang_pad and max(vs) >= -tang_pad and min(vs) <= tang_pad:
                    protected_joint_voxels.add((vx, vy, vz))

    # Helpers for Mechanism 1a & 1b (reusable by Atomic Mechanism 2 fallback!)
    def _can_blind_carve(p0: tuple[int, int, int], axis: tuple[int, int, int]) -> bool:
        ax_i = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
        u_i, v_i = [k for k in range(3) if k != ax_i]
        u0, u1 = _cell_span(u_i, p0[u_i], S, origin, axis_nodes_mm)
        v0, v1 = _cell_span(v_i, p0[v_i], S, origin, axis_nodes_mm)
        a0, a1 = _cell_span(ax_i, p0[ax_i], S, origin, axis_nodes_mm)
        min_lat = min(u1 - u0, v1 - v0)
        ax_w = a1 - a0
        return min_lat >= (2.0 * tol + 0.50) and ax_w >= 0.75

    def _apply_blind_mortise_between(
        pi: int,
        ri: int,
        axis: tuple[int, int, int],
        contacts: list[tuple[int, int, int]],
    ) -> bool:
        parent = regions[pi]
        child = regions[ri]
        neg = _OPPOSITE_DIR[axis]
        ax_i = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
        u_i, v_i = [k for k in range(3) if k != ax_i]

        # Prefer unprotected voxels; skip already-used blind voxels
        cands: list[tuple[int, int, int]] = []
        for cv in contacts:
            p0 = (cv[0] + neg[0], cv[1] + neg[1], cv[2] + neg[2])
            if p0 in parent["voxels"] and p0 not in used_blind_voxels and p0 not in protected_joint_voxels:
                if _can_blind_carve(p0, axis):
                    cands.append(p0)
        if not cands:
            for cv in contacts:
                p0 = (cv[0] + neg[0], cv[1] + neg[1], cv[2] + neg[2])
                if p0 in parent["voxels"] and p0 not in used_blind_voxels:
                    if _can_blind_carve(p0, axis):
                        cands.append(p0)
        if not cands:
            return False

        selected = cands[: min(4, len(cands))]
        max_depth = 0.0
        for p0 in selected:
            u0, u1 = _cell_span(u_i, p0[u_i], S, origin, axis_nodes_mm)
            v0, v1 = _cell_span(v_i, p0[v_i], S, origin, axis_nodes_mm)
            a0, a1 = _cell_span(ax_i, p0[ax_i], S, origin, axis_nodes_mm)
            uw, vw, aw = u1 - u0, v1 - v0, a1 - a0
            depth = 0.44 * aw
            m_u = max(0.20, min(0.18 * uw, 0.45))
            m_v = max(0.20, min(0.18 * vw, 0.45))
            pocket_u = max(0.15, uw - 2.0 * m_u)
            pocket_v = max(0.15, vw - 2.0 * m_v)
            tol_u = min(tol + 0.10, 0.24 * pocket_u)
            tol_v = min(tol + 0.10, 0.24 * pocket_v)
            t_len = max(0.22, depth - max(0.26, 0.25 * depth))
            parent["blind_mortises"][p0] = {
                "axis": axis,
                "depth_mm": depth,
                "m_u": m_u,
                "m_v": m_v,
            }
            child["blind_tenons"][p0] = {
                "axis": axis,
                "depth_mm": depth,
                "t_len": t_len,
                "ins_u": m_u + tol_u,
                "ins_v": m_v + tol_v,
            }
            used_blind_voxels.add(p0)
            max_depth = max(max_depth, t_len)

        blind_tol = round(min(tol_u, tol_v), 4)
        depth_mm = round(max_depth, 3)
        child["connectors"].append({
            "type": "tenon_mortise",
            "role": "male",
            "axis": [float(neg[0]), float(neg[1]), float(neg[2])],
            "clearance_mm": blind_tol,
            "depth_mm": depth_mm,
            "voxel_count": len(selected),
            "partner_part_index": pi,
            "blind": True,
        })
        parent["connectors"].append({
            "type": "tenon_mortise",
            "role": "female",
            "axis": [float(axis[0]), float(axis[1]), float(axis[2])],
            "clearance_mm": blind_tol,
            "depth_mm": depth_mm,
            "voxel_count": len(selected),
            "partner_part_index": ri,
            "blind": True,
        })
        return True

    def _apply_mechanism1_between(
        pi: int,
        ri: int,
        axis: tuple[int, int, int],
        contacts: list[tuple[int, int, int]],
        unattached: list[int],
        attached: list[int],
    ) -> bool:
        parent = regions[pi]
        child = regions[ri]
        neg = _OPPOSITE_DIR[axis]

        # Track whether carving `remove_set` would starve any still-unattached child
        # (including starving its last blind-mortise backing voxel!).
        def _would_starve(remove_set: set[tuple[int, int, int]]) -> bool:
            if not unattached:
                return False
            new_pv = parent["voxels"] - remove_set
            for rj in unattached:
                rvj = regions[rj]["voxels"]
                before = 0
                after = 0
                for pk in attached:
                    pkv = regions[pk]["voxels"]
                    pkv_after = new_pv if pk == pi else pkv
                    for d in _DIRS_6:
                        nd = _OPPOSITE_DIR[d]
                        for cvj in rvj:
                            p0 = (cvj[0] + nd[0], cvj[1] + nd[1], cvj[2] + nd[2])
                            if p0 in protected_joint_voxels:
                                continue
                            if p0 in pkv and p0 not in used_blind_voxels and _can_blind_carve(p0, d):
                                before += 1
                            if p0 in pkv_after and p0 not in used_blind_voxels and _can_blind_carve(p0, d):
                                after += 1
                if before > 0 and after == 0:
                    return True
            return False

        carved_any = False
        child_stem: dict[tuple[int, int, int], int] = {}
        max_carve_d = 2 if S <= 2.6 else 1
        deferred: list[tuple[tuple[int, int, int], int]] = []

        for cv in contacts:
            p0 = (cv[0] + neg[0], cv[1] + neg[1], cv[2] + neg[2])
            if p0 not in parent["voxels"] or p0 not in interior_voxels or p0 in protected_joint_voxels:
                continue
            safe_d = 0
            for d_try in range(max_carve_d, 0, -1):
                chain = [(p0[0] + neg[0] * s, p0[1] + neg[1] * s, p0[2] + neg[2] * s) for s in range(d_try)]
                backer = (p0[0] + neg[0] * d_try, p0[1] + neg[1] * d_try, p0[2] + neg[2] * d_try)
                if (
                    all(
                        pv in parent["voxels"]
                        and pv in interior_voxels
                        and pv not in protected_joint_voxels
                        for pv in chain
                    )
                    and backer in parent["voxels"]
                ):
                    if _would_starve(set(chain)):
                        if d_try == 1:
                            deferred.append((p0, 1))
                        continue
                    safe_d = d_try
                    break
            if safe_d == 0:
                continue
            to_remove = [(p0[0] + neg[0] * s, p0[1] + neg[1] * s, p0[2] + neg[2] * s) for s in range(safe_d)]
            test_parent = parent["voxels"] - set(to_remove)
            if len(test_parent) >= 1 and _is_6_connected(test_parent):
                parent["voxels"] = test_parent
                for s, tv in enumerate(to_remove):
                    child_stem[tv] = s + 1
                carved_any = True

        # If starvation guard deferred everything and child has 0 carved cells, allow 1 safe cell
        if not carved_any and deferred:
            for p0, d_try in deferred:
                chain = [(p0[0] + neg[0] * s, p0[1] + neg[1] * s, p0[2] + neg[2] * s) for s in range(d_try)]
                backer = (p0[0] + neg[0] * d_try, p0[1] + neg[1] * d_try, p0[2] + neg[2] * d_try)
                if (
                    all(
                        pv in parent["voxels"]
                        and pv in interior_voxels
                        and pv not in protected_joint_voxels
                        for pv in chain
                    )
                    and backer in parent["voxels"]
                ):
                    test_parent = parent["voxels"] - set(chain)
                    if len(test_parent) >= 1 and _is_6_connected(test_parent):
                        parent["voxels"] = test_parent
                        for s, tv in enumerate(chain):
                            child_stem[tv] = s + 1
                        carved_any = True
                        break

        if carved_any:
            child["stem_cells"] = child_stem
            child["tenon_axis"] = axis
            ax_i = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
            w_idxs = {tv[ax_i] for tv in child_stem}
            raw_depth_mm = sum(
                (_cell_span(ax_i, wi, S, origin, axis_nodes_mm)[1] - _cell_span(ax_i, wi, S, origin, axis_nodes_mm)[0])
                for wi in w_idxs
            )
            deep_wi = min(w_idxs) if axis[ax_i] > 0 else max(w_idxs)
            deep_span = _cell_span(ax_i, deep_wi, S, origin, axis_nodes_mm)
            depth_mm = round(max(0.05, raw_depth_mm - min(0.35, 0.22 * (deep_span[1] - deep_span[0]))), 3)
            eff_tenon_tol = round(_effective_tenon_clearance(tol, child_stem, axis), 4)
            child["connectors"].append({
                "type": "tenon_mortise",
                "role": "male",
                "axis": [float(neg[0]), float(neg[1]), float(neg[2])],
                "clearance_mm": eff_tenon_tol,
                "depth_mm": depth_mm,
                "voxel_count": len(child_stem),
                "partner_part_index": pi,
            })
            parent["connectors"].append({
                "type": "tenon_mortise",
                "role": "female",
                "axis": [float(axis[0]), float(axis[1]), float(axis[2])],
                "clearance_mm": eff_tenon_tol,
                "depth_mm": depth_mm,
                "voxel_count": len(child_stem),
                "partner_part_index": ri,
            })
            return True

        # Mechanism 1b: sub-grid half-voxel blind mortise & clearance-inset tenon fallback
        return _apply_blind_mortise_between(pi, ri, axis, contacts)

    # If single color/region, just return 1 part (still apply extra_joints if requested)
    if len(regions) > 1:
        attached_indices: list[int] = [0]
        remaining: list[int] = list(range(1, len(regions)))
        placed_voxels: set[tuple[int, int, int]] = set(regions[0]["orig_voxels"])
        priority = {
            (0, 0, 1): 6,
            (0, -1, 0): 5,
            (0, 1, 0): 4,
            (1, 0, 0): 3,
            (-1, 0, 0): 2,
            (0, 0, -1): 1,
        }

        # Slide-free & carvable-aware BFS attachment from largest core outward
        while remaining:
            best_pair: tuple[int, int, tuple[int, int, int], list[tuple[int, int, int]]] | None = None
            best_score = (-1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
            for ri in remaining:
                rv = regions[ri]["voxels"]
                for pi in attached_indices:
                    pv_orig = regions[pi]["orig_voxels"]
                    cur_pv = regions[pi]["voxels"]
                    for d in _DIRS_6:
                        contacts = _find_best_contact_patch(rv, pv_orig, d)
                        if not contacts:
                            continue
                        nd = _OPPOSITE_DIR[d]
                        slide_free_placed = 1 if _is_linearly_slide_free(rv, placed_voxels, d) else 0
                        slide_free_parent = 1 if _is_linearly_slide_free(rv, pv_orig, d) else 0
                        full_unprot = 0
                        blind_avail = 0
                        for cv in contacts:
                            p0 = (cv[0] + nd[0], cv[1] + nd[1], cv[2] + nd[2])
                            pb = (p0[0] + nd[0], p0[1] + nd[1], p0[2] + nd[2])
                            if p0 in cur_pv and p0 not in protected_joint_voxels:
                                if p0 in interior_voxels and pb in cur_pv:
                                    full_unprot += 1
                                if p0 not in used_blind_voxels and _can_blind_carve(p0, d):
                                    blind_avail += 1
                        exposed = sum(
                            1 for cx, cy, cz in rv
                            if (cx + d[0], cy + d[1], cz + d[2]) not in all_occ
                        )
                        has_open = 1 if exposed > 0 else 0
                        sc = (
                            slide_free_placed,
                            slide_free_parent,
                            1 if (full_unprot > 0 or blind_avail > 0) else 0,
                            has_open,
                            1 if full_unprot > 0 else 0,
                            full_unprot,
                            blind_avail,
                            exposed,
                            len(contacts) * 2 + priority[d],
                            len(cur_pv),
                        )
                        if sc > best_score:
                            best_score = sc
                            best_pair = (ri, pi, d, contacts)

            if best_pair is None:
                ri = remaining.pop(0)
                attached_indices.append(ri)
                placed_voxels |= regions[ri]["orig_voxels"]
                continue

            # Trapped-Ring Auto-Splitter: if NO remaining region can slide cleanly onto
            # placed_voxels along ANY cardinal axis, bisect a closed ring into slide-free halves!
            if best_score[0] == 0:
                ri_split = best_pair[0]
                reg_s = regions[ri_split]
                if len(reg_s["voxels"]) >= 6 and reg_s.get("_split_depth", 0) < 2:
                    rv_s = reg_s["voxels"]
                    best_cut: list[set[tuple[int, int, int]]] | None = None
                    best_cut_score = (-1, -1)
                    for ak in range(3):
                        vals = [v[ak] for v in rv_s]
                        lo_a, hi_a = min(vals), max(vals)
                        if hi_a - lo_a < 1:
                            continue
                        mid_a = (lo_a + hi_a) // 2
                        side_a = {v for v in rv_s if v[ak] <= mid_a}
                        side_b = {v for v in rv_s if v[ak] > mid_a}
                        if not side_a or not side_b:
                            continue
                        subs = _connected_components_6(side_a) + _connected_components_6(side_b)
                        if len(subs) < 2:
                            continue
                        free_cnt = 0
                        for sub in subs:
                            if any(
                                _find_best_contact_patch(sub, placed_voxels, d_c)
                                and _is_linearly_slide_free(sub, placed_voxels, d_c)
                                for d_c in _DIRS_6
                            ):
                                free_cnt += 1
                        if free_cnt >= 1:
                            csc = (free_cnt, -len(subs))
                            if csc > best_cut_score:
                                best_cut_score = csc
                                best_cut = subs
                    if best_cut is not None:
                        next_depth = reg_s.get("_split_depth", 0) + 1
                        col_s = reg_s["color"]
                        # Replace ri_split in-place with first sub-region and append extras
                        def _make_sub_reg(vox_sub: set[tuple[int, int, int]]) -> dict[str, Any]:
                            return {
                                "color": col_s,
                                "voxels": set(vox_sub),
                                "orig_voxels": set(vox_sub),
                                "stem_cells": {},
                                "tenon_axis": None,
                                "blind_mortises": {},
                                "blind_tenons": {},
                                "parent_idx": None,
                                "attach_axis": None,
                                "explode_dir": [0.0, 0.0, 0.0],
                                "connectors": [],
                                "_split_depth": next_depth,
                            }
                        regions[ri_split] = _make_sub_reg(best_cut[0])
                        for extra_sub in best_cut[1:]:
                            new_ri = len(regions)
                            regions.append(_make_sub_reg(extra_sub))
                            remaining.append(new_ri)
                        continue

            ri, pi, axis, contacts = best_pair
            remaining.remove(ri)
            attached_indices.append(ri)
            child = regions[ri]
            parent = regions[pi]
            placed_voxels |= child["orig_voxels"]
            child["parent_idx"] = pi
            child["attach_axis"] = axis
            pe = parent["explode_dir"]
            step_mm = max(14.0, S * 5.0)
            child["explode_dir"] = [
                pe[0] + axis[0] * step_mm,
                pe[1] + axis[1] * step_mm,
                pe[2] + axis[2] * step_mm,
            ]

            neg = _OPPOSITE_DIR[axis]
            is_dovetail_forced = connector_type == "dovetail"

            anchor_vox, rect_w, rect_h, _rect_center_vox = _find_largest_contact_rectangle(contacts, axis)
            ax_idx = 0 if axis[0] != 0 else (1 if axis[1] != 0 else 2)
            ax_sign = axis[ax_idx]
            uv_axes = [i for i in range(3) if i != ax_idx]
            u_idx, v_idx = uv_axes[0], uv_axes[1]

            u_lo_mm = _cell_span(u_idx, anchor_vox[u_idx], S, origin, axis_nodes_mm)[0]
            u_hi_mm = _cell_span(u_idx, anchor_vox[u_idx] + rect_w - 1, S, origin, axis_nodes_mm)[1]
            v_lo_mm = _cell_span(v_idx, anchor_vox[v_idx], S, origin, axis_nodes_mm)[0]
            v_hi_mm = _cell_span(v_idx, anchor_vox[v_idx] + rect_h - 1, S, origin, axis_nodes_mm)[1]
            a_lo_mm, a_hi_mm = _cell_span(ax_idx, anchor_vox[ax_idx], S, origin, axis_nodes_mm)

            rect_w_mm = u_hi_mm - u_lo_mm
            rect_h_mm = v_hi_mm - v_lo_mm
            min_rect_mm = min(rect_w_mm, rect_h_mm)
            c_mm_list = [0.0, 0.0, 0.0]
            c_mm_list[ax_idx] = a_lo_mm if ax_sign > 0 else a_hi_mm
            c_mm_list[u_idx] = 0.5 * (u_lo_mm + u_hi_mm)
            c_mm_list[v_idx] = 0.5 * (v_lo_mm + v_hi_mm)
            c_mm_probe = (c_mm_list[0], c_mm_list[1], c_mm_list[2])

            child_depth_probe = _measure_voxel_backing_depth(child["voxels"], S, origin, c_mm_probe, axis, axis_nodes_mm=axis_nodes_mm)
            parent_depth_probe = _measure_voxel_backing_depth(parent["voxels"], S, origin, c_mm_probe, neg, axis_nodes_mm=axis_nodes_mm)

            min_wall = max(0.8, 0.30 * S)
            # Female socket lives in child and reaches len_pair + max(0.40, eff_tol + 0.15) inward
            r_probe_est = min(3.0, max(1.05, 0.28 * min_rect_mm))
            eff_tol_est = _effective_collar_clearance(r_probe_est, tol)
            sock_extra_est = max(0.40, eff_tol_est + 0.15)
            avail_len = min(6.0, child_depth_probe - min_wall - sock_extra_est)
            if is_dovetail_forced:
                max_r_female = (0.5 * min_rect_mm - 0.32 - eff_tol_est - 0.25) / 1.22
            else:
                max_r_female = 0.5 * min_rect_mm - 0.32 - eff_tol_est - 0.38
            r_pair = min(3.0, max(1.05, 0.28 * min_rect_mm), max_r_female)

            use_collar = False
            if (
                parent_depth_probe >= max(1.2, 0.8 * S)
                and avail_len >= 1.5
                and r_pair >= 0.85
            ):
                if is_dovetail_forced and rect_w * rect_h >= 1 and min_rect_mm >= 3.2:
                    use_collar = True
                elif connector_type == "snap_peg" and rect_w * rect_h >= 4 and min_rect_mm >= 4.5:
                    use_collar = True
                elif (
                    connector_type == "auto"
                    and len(child["orig_voxels"]) >= 12
                    and min_rect_mm >= 6.0
                    and rect_w * rect_h >= 4
                    and child_depth_probe >= 1.8 * S
                    and parent_depth_probe >= 1.8 * S
                ):
                    use_collar = True

            if use_collar:
                ctype_eff = "dovetail" if is_dovetail_forced else "snap_peg"
                # Protect BOTH parent's collar patch voxels AND child's female socket interior
                # so later children never carve a mortise hole behind/through either side!
                for du in range(rect_w):
                    for dv in range(rect_h):
                        pv_c = [0, 0, 0]
                        pv_c[ax_idx] = anchor_vox[ax_idx] + neg[ax_idx]
                        pv_c[u_idx] = anchor_vox[u_idx] + du
                        pv_c[v_idx] = anchor_vox[v_idx] + dv
                        protected_joint_voxels.add((pv_c[0], pv_c[1], pv_c[2]))
                sock_extra_pair = max(0.40, _effective_collar_clearance(r_pair, tol) + 0.15)
                sock_d_keep = avail_len + sock_extra_pair + min_wall + 0.4
                sock_pad = r_pair + _effective_collar_clearance(r_pair, tol) + 0.65
                t1_c, t2_c, _ = _basis_from_normal(axis)
                for vx, vy, vz in child["voxels"]:
                    x0, x1 = _cell_span(0, vx, S, origin, axis_nodes_mm)
                    y0, y1 = _cell_span(1, vy, S, origin, axis_nodes_mm)
                    z0, z1 = _cell_span(2, vz, S, origin, axis_nodes_mm)
                    spans = ((x0, x1), (y0, y1), (z0, z1))
                    alo, ahi = spans[ax_i := ax_idx]
                    in_lo, in_hi = (alo - c_mm_probe[ax_i], ahi - c_mm_probe[ax_i]) if ax_sign > 0 else (c_mm_probe[ax_i] - ahi, c_mm_probe[ax_i] - alo)
                    if in_hi < -0.05 or in_lo > sock_d_keep:
                        continue
                    us_k = [_v_dot((bx - c_mm_probe[0], by - c_mm_probe[1], bz - c_mm_probe[2]), t1_c) for bx in (x0, x1) for by in (y0, y1) for bz in (z0, z1)]
                    vs_k = [_v_dot((bx - c_mm_probe[0], by - c_mm_probe[1], bz - c_mm_probe[2]), t2_c) for bx in (x0, x1) for by in (y0, y1) for bz in (z0, z1)]
                    if max(us_k) >= -sock_pad and min(us_k) <= sock_pad and max(vs_k) >= -sock_pad and min(vs_k) <= sock_pad:
                        protected_joint_voxels.add((vx, vy, vz))

                collar_joint_pairs.append({
                    "pi": pi,
                    "ri": ri,
                    "axis": axis,
                    "neg": neg,
                    "contacts": contacts,
                    "center_mm": c_mm_probe,
                    "patch_max_uv": (rect_w_mm, rect_h_mm),
                    "connector_type": ctype_eff,
                    "r_pair": r_pair,
                    "len_pair": avail_len,
                    "name": f"Joint {pi + 1}->{ri + 1}",
                })
                continue

            if not _apply_mechanism1_between(pi, ri, axis, contacts, remaining, attached_indices):
                # Fallback: if earlier carvings exhausted this contact axis, retry other
                # attached parents/axes (preferring slide-free axes first).
                placed_before = placed_voxels - child["orig_voxels"]
                alt_cands: list[tuple[int, int, int, tuple[int, int, int], list[tuple[int, int, int]]]] = []
                for o_pi in attached_indices:
                    if o_pi == ri:
                        continue
                    for o_d in _DIRS_6:
                        if o_pi == pi and o_d == axis:
                            continue
                        o_contacts = _find_best_contact_patch(child["voxels"], regions[o_pi]["orig_voxels"], o_d)
                        if not o_contacts:
                            continue
                        sf = 1 if _is_linearly_slide_free(child["voxels"], placed_before, o_d) else 0
                        alt_cands.append((sf, len(o_contacts), o_pi, o_d, o_contacts))
                alt_cands.sort(key=lambda item: (-item[0], -item[1], item[2]))
                for _sf, _nc, o_pi, o_d, o_contacts in alt_cands:
                    if _apply_mechanism1_between(o_pi, ri, o_d, o_contacts, remaining, attached_indices):
                        child["parent_idx"] = o_pi
                        child["attach_axis"] = o_d
                        o_pe = regions[o_pi]["explode_dir"]
                        child["explode_dir"] = [
                            o_pe[0] + o_d[0] * step_mm,
                            o_pe[1] + o_d[1] * step_mm,
                            o_pe[2] + o_d[2] * step_mm,
                        ]
                        break

    def _mesh_region(reg: dict[str, Any]) -> tuple[list[list[float]], list[list[int]]]:
        if reg["blind_mortises"] or reg["blind_tenons"]:
            return _mesh_region_blind_subgrid(
                reg["voxels"],
                reg["blind_mortises"],
                reg["blind_tenons"],
                S,
                origin,
                axis_nodes_mm=axis_nodes_mm,
                stem_cells=reg["stem_cells"],
                tenon_axis=reg["tenon_axis"],
                clearance_mm=tol,
            )
        if reg["stem_cells"] and reg["tenon_axis"] is not None:
            return _mesh_subgrid_tenon_child(
                reg["voxels"],
                reg["stem_cells"],
                reg["tenon_axis"],
                S,
                origin,
                tol,
                axis_nodes_mm=axis_nodes_mm,
            )
        return _mesh_uniform_voxels(
            reg["voxels"],
            S,
            origin,
            axis_nodes_mm=axis_nodes_mm,
        )

    # Step 4: Build actual watertight meshes for every region
    region_meshes: list[tuple[list[list[float]], list[list[int]]]] = [_mesh_region(reg) for reg in regions]

    def _min_backing_depth_safe(
        reg_voxels: set[tuple[int, int, int]],
        verts_m: list[list[float]],
        tris_m: list[list[int]],
        center_pt: tuple[float, float, float],
        inward_card: tuple[int, int, int],
        probe_r: float,
    ) -> float:
        """Minimum solid backing depth across center + 4 rim offsets, checked against BOTH voxels and live mesh."""
        t1_p, t2_p, _ = _basis_from_normal(inward_card)
        in_f = (float(inward_card[0]), float(inward_card[1]), float(inward_card[2]))
        offsets = [(0.0, 0.0)]
        if probe_r > 0.25:
            ro = 0.72 * probe_r
            offsets.extend([(ro, 0.0), (-ro, 0.0), (0.0, ro), (0.0, -ro)])
        best_d = float("inf")
        for ou, ov in offsets:
            pt = (
                center_pt[0] + t1_p[0] * ou + t2_p[0] * ov,
                center_pt[1] + t1_p[1] * ou + t2_p[1] * ov,
                center_pt[2] + t1_p[2] * ou + t2_p[2] * ov,
            )
            vd = _measure_voxel_backing_depth(reg_voxels, S, origin, pt, inward_card, axis_nodes_mm=axis_nodes_mm)
            md = _measure_mesh_backing_depth(verts_m, tris_m, pt, in_f)
            if vd > 0.05 and md > 0.05:
                d_here = min(vd, md)
            else:
                d_here = max(vd, md)
            if d_here < best_d:
                best_d = d_here
        return 0.0 if best_d == float("inf") else best_d

    # Step 4b: Atomic paired Mechanism 2 collar joints (re-clamped against FINAL carved meshes
    # AND opposing extra_joints reservations so inter-limb sockets always get full depth!)
    ej_reservations: list[tuple[tuple[float, float, float], tuple[int, int, int], float, float]] = []
    if extra_joints:
        for ej in extra_joints:
            ej_role = str(ej.get("role", "male")).lower()
            if ej_role != "female":
                continue
            ej_ax = _snap_axis_to_cardinal(ej.get("axis", [0.0, 0.0, 1.0]))
            ej_c = _resolve_ej_center_mm(ej, S, origin, axis_nodes_mm, ej_ax)
            if ej_c is None:
                continue
            ej_r = float(ej.get("peg_radius_mm") if ej.get("peg_radius_mm") is not None else min(2.8, 0.65 * S))
            ej_tol = float(ej.get("clearance_mm", tol))
            ej_l = float(ej.get("peg_length_mm") if ej.get("peg_length_mm") is not None else min(4.5, 1.8 * S))
            ej_keep_d = ej_l + 0.35 + max(0.9, 0.30 * S) + 0.35
            ej_reservations.append((ej_c, _OPPOSITE_DIR[ej_ax], ej_r + ej_tol + 0.65, ej_keep_d))

    for pair in collar_joint_pairs:
        pi, ri = pair["pi"], pair["ri"]
        pv, pt = region_meshes[pi]
        cv, ct = region_meshes[ri]

        # Re-measure real backing depths AFTER all Mechanism 1 carvings and prior collar stitches
        min_wall_pair = max(0.8, 0.30 * S)
        eff_tol_pair = _effective_collar_clearance(pair["r_pair"], tol)
        sock_extra_pair = max(0.40, eff_tol_pair + 0.15)
        probe_r_f = pair["r_pair"] + eff_tol_pair + (0.18 if pair["connector_type"] == "snap_peg" else 0.0)
        final_c_depth = _min_backing_depth_safe(regions[ri]["voxels"], cv, ct, pair["center_mm"], pair["axis"], probe_r_f)
        # Honor any opposing female extra_joint reservation inside child so Step 4b never eats its floor
        p_ax = pair["axis"]
        ax_k = 0 if p_ax[0] != 0 else (1 if p_ax[1] != 0 else 2)
        p_sign = p_ax[ax_k]
        t1_pr, t2_pr, _ = _basis_from_normal(p_ax)
        for ej_c, ej_in, ej_pad, ej_keep_d in ej_reservations:
            if ej_in == pair["neg"]:
                rel_c = _v_sub(ej_c, pair["center_mm"])
                du_c = abs(_v_dot(rel_c, t1_pr))
                dv_c = abs(_v_dot(rel_c, t2_pr))
                if du_c <= (probe_r_f + ej_pad) and dv_c <= (probe_r_f + ej_pad):
                    span_dist = (ej_c[ax_k] - pair["center_mm"][ax_k]) * p_sign
                    if 0.0 < span_dist < max(40.0, 14.0 * S):
                        allowed_by_ej = span_dist - ej_keep_d
                        if allowed_by_ej < final_c_depth:
                            final_c_depth = max(0.0, allowed_by_ej)

        final_p_depth = _min_backing_depth_safe(regions[pi]["voxels"], pv, pt, pair["center_mm"], pair["neg"], pair["r_pair"])
        len_pair = min(float(pair["len_pair"]), final_c_depth - min_wall_pair - sock_extra_pair)

        m_res = None
        f_res = None
        if final_p_depth >= max(1.0, 0.4 * S) and len_pair >= 1.5:
            m_res = _stitch_planar_connector(
                pv,
                pt,
                normal=pair["axis"],
                center_mm=pair["center_mm"],
                role="male",
                connector_type=pair["connector_type"],
                clearance_mm=tol,
                r_m=pair["r_pair"],
                length_mm=len_pair,
                patch_max_uv=pair["patch_max_uv"],
                exact_r_m=True,
            )
            if m_res is not None:
                f_res = _stitch_planar_connector(
                    cv,
                    ct,
                    normal=pair["neg"],
                    center_mm=pair["center_mm"],
                    role="female",
                    connector_type=pair["connector_type"],
                    clearance_mm=tol,
                    r_m=pair["r_pair"],
                    length_mm=len_pair,
                    patch_max_uv=pair["patch_max_uv"],
                    exact_r_m=True,
                )
        if m_res is not None and f_res is not None:
            mv, mt, m_meta = m_res
            fv, ft, f_meta = f_res
            m_meta["name"] = pair["name"]
            f_meta["name"] = pair["name"]
            region_meshes[pi] = (mv, mt)
            region_meshes[ri] = (fv, ft)
            regions[pi]["connectors"].append(m_meta)
            regions[ri]["connectors"].append(f_meta)
        else:
            # Atomic rollback & fallback to Mechanism 1a / 1b
            _apply_mechanism1_between(pi, ri, pair["axis"], pair["contacts"], [], list(range(len(regions))))
            region_meshes[pi] = _mesh_region(regions[pi])
            region_meshes[ri] = _mesh_region(regions[ri])

    # Step 4c: Apply caller-specified extra_joints (e.g., Minecraft neck/shoulder/hip joints)
    if extra_joints:
        for ej in extra_joints:
            role = str(ej.get("role", "male")).lower()
            if role not in ("male", "female"):
                continue
            axis_raw = ej.get("axis", [0.0, 0.0, 1.0])
            axis_card = _snap_axis_to_cardinal(axis_raw)
            ax_unit = _v_norm(axis_raw)
            j_ctype = str(ej.get("connector_type", connector_type)).lower()
            if j_ctype == "auto":
                j_ctype = "snap_peg"
            j_tol = float(ej.get("clearance_mm", tol))
            j_name = str(ej.get("name", "Extra Joint"))

            c_mm = _resolve_ej_center_mm(ej, S, origin, axis_nodes_mm, axis_card)
            if c_mm is None:
                continue

            # Find best matching region containing a voxel face at c_mm facing axis_card
            best_ri = -1
            best_dist = float("inf")
            neg = _OPPOSITE_DIR[axis_card]
            for ri, reg in enumerate(regions):
                verts, tris = region_meshes[ri]
                for a, b, c in tris:
                    va, vb, vc = verts[a], verts[b], verts[c]
                    fn = _v_norm(_v_cross(_v_sub(vb, va), _v_sub(vc, va)))
                    if _v_dot(fn, ax_unit) < 0.96:
                        continue
                    pd = _v_dot(va, ax_unit)
                    if abs(pd - _v_dot(c_mm, ax_unit)) > max(0.65 * S, 1.5):
                        continue
                    cent = (
                        (va[0] + vb[0] + vc[0]) / 3.0,
                        (va[1] + vb[1] + vc[1]) / 3.0,
                        (va[2] + vb[2] + vc[2]) / 3.0,
                    )
                    dist = _v_len(_v_sub(cent, c_mm))
                    if dist < best_dist:
                        best_dist = dist
                        best_ri = ri
            if best_ri < 0:
                continue

            reg = regions[best_ri]
            verts, tris = region_meshes[best_ri]
            patch_sz = ej.get("patch_size_mm")
            patch_uv = (float(patch_sz[0]), float(patch_sz[1])) if patch_sz else None

            req_rad = ej.get("peg_radius_mm")
            explicit_rad = req_rad is not None
            if explicit_rad:
                j_rad = float(req_rad)
            elif patch_uv is not None:
                j_rad = min(3.0, max(1.2, 0.28 * min(patch_uv[0], patch_uv[1])))
            else:
                j_rad = min(2.8, max(1.2, 0.65 * S))

            eff_j_tol = _effective_collar_clearance(j_rad, j_tol)
            probe_r_ej = j_rad + (eff_j_tol + 0.18 if role == "female" else 0.0)
            back_d = _min_backing_depth_safe(reg["voxels"], verts, tris, c_mm, neg, probe_r_ej)

            min_wall = max(0.9, 0.30 * S)
            ej_sock_extra = max(0.40, eff_j_tol + 0.15) if role == "female" else 0.0
            max_len = max(1.2, min(max(6.0, 1.2 * S), back_d - min_wall - ej_sock_extra))
            req_len = ej.get("peg_length_mm")
            j_len = min(float(req_len), max_len) if req_len is not None else min(4.5, max_len)
            if j_len < 0.9:
                j_len = max(0.9, back_d - 0.7)

            res = _stitch_planar_connector(
                verts,
                tris,
                normal=ax_unit,
                center_mm=c_mm,
                role=role,
                connector_type=j_ctype,
                clearance_mm=j_tol,
                r_m=j_rad,
                length_mm=j_len,
                patch_max_uv=patch_uv,
                exact_r_m=explicit_rad,
            )
            if res is None and explicit_rad:
                res = _stitch_planar_connector(
                    verts,
                    tris,
                    normal=ax_unit,
                    center_mm=c_mm,
                    role=role,
                    connector_type=j_ctype,
                    clearance_mm=j_tol,
                    r_m=j_rad,
                    length_mm=j_len,
                    patch_max_uv=patch_uv,
                    exact_r_m=False,
                )
            if res is not None:
                verts, tris, meta = res
                meta["name"] = j_name
                region_meshes[best_ri] = (verts, tris)
                reg["connectors"].append(meta)

    # Step 5: Assemble canonical MeshData dicts, palette, and connectors summary
    slug = group_name.lower().replace(" ", "_")
    assembled_parts: list[dict[str, Any]] = []
    connectors_summary: list[dict[str, Any]] = []
    palette_counts: Counter[str] = Counter()

    for ri, reg in enumerate(regions):
        verts, tris = region_meshes[ri]
        role_tag = "Core" if ri == 0 else f"Part {ri}"
        cname = color_name_from_hex(reg["color"]).split(" (")[0]
        part = _make_part_dict(
            part_id=f"{slug}_p{ri:02d}",
            name=f"{group_name} - {cname} {role_tag}",
            group=group_name,
            color=reg["color"],
            vertices=verts,
            triangles=tris,
            triangle_colors=None,
            explode_dir=reg["explode_dir"],
            connectors=reg["connectors"],
        )
        assembled_parts.append(part)
        palette_counts[reg["color"]] += len(reg["orig_voxels"])
        for c in part["connectors"]:
            connectors_summary.append({
                "part_id": part["part_id"],
                "part_name": part["name"],
                "type": c.get("type", "snap_peg"),
                "role": c.get("role", "male"),
                "axis": c.get("axis", [0.0, 0.0, 1.0]),
                "clearance_mm": c.get("clearance_mm", tol),
                "name": c.get("name", c.get("type", "connector")),
            })

    palette = [
        {
            "color": col,
            "color_name": color_name_from_hex(col),
            "voxel_count": cnt,
            "part_count": sum(1 for p in assembled_parts if p["color"] == col),
        }
        for col, cnt in palette_counts.most_common()
    ]

    print_bed_parts = orient_and_pack_parts_for_bed(assembled_parts)

    return {
        "assembled_parts": assembled_parts,
        "print_bed_parts": print_bed_parts,
        "unified_mesh": unified_mesh,
        "palette": palette,
        "connectors_summary": connectors_summary,
    }


# ---------------------------------------------------------------------------
# Studio Primitive Generators (All 8 Types — 100% Watertight 2-Manifold)
# ---------------------------------------------------------------------------

def _euler_xyz_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _gen_box(w: float, d: float, h: float) -> tuple[list[list[float]], list[list[int]]]:
    hx, hy, hz = w * 0.5, d * 0.5, h * 0.5
    verts = [
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ]
    tris = [
        [0, 3, 2], [0, 2, 1],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [1, 2, 6], [1, 6, 5],  # +X
        [3, 0, 4], [3, 4, 7],  # -X
    ]
    return verts, tris


def _gen_rounded_box(w: float, d: float, h: float, radius: float | None = None, segs: int = 3) -> tuple[list[list[float]], list[list[int]]]:
    """Subdivided cube mapped smoothly onto a rounded box (zero poles, 100% manifold)."""
    hx, hy, hz = w * 0.5, d * 0.5, h * 0.5
    r = min(hx, hy, hz) * 0.25 if radius is None else min(radius, min(hx, hy, hz) * 0.45)
    ix, iy, iz = max(0.0, hx - r), max(0.0, hy - r), max(0.0, hz - r)

    # Create axis-subdivided grid coordinates on unit cube [-1, 1]^3
    # Using non-uniform spacing that concentrates quads on the fillets and keeps broad flat faces!
    n = max(2, int(segs))
    t_vals = [-1.0 + 2.0 * i / (2 * n) for i in range(2 * n + 1)]

    def _project(px: float, py: float, pz: float) -> list[float]:
        # Scale onto box surface, then clamp to inner box & offset radially by r
        sx, sy, sz = px * hx, py * hy, pz * hz
        cx = max(-ix, min(ix, sx))
        cy = max(-iy, min(iy, sy))
        cz = max(-iz, min(iz, sz))
        dx, dy, dz = sx - cx, sy - cy, sz - cz
        dl = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dl < 1e-12:
            return [sx, sy, sz]
        return [cx + dx / dl * r, cy + dy / dl * r, cz + dz / dl * r]

    # Build welded cube-face grid
    vmap: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    m = len(t_vals) - 1

    def _vid(gx: int, gy: int, gz: int) -> int:
        key = (gx, gy, gz)
        idx = vmap.get(key)
        if idx is None:
            idx = len(verts)
            vmap[key] = idx
            verts.append(_project(t_vals[gx], t_vals[gy], t_vals[gz]))
        return idx

    # 6 cube faces with outward CCW winding
    for i in range(m):
        for j in range(m):
            # +Z (gz = m)
            a, b, c, e = _vid(i, j, m), _vid(i + 1, j, m), _vid(i + 1, j + 1, m), _vid(i, j + 1, m)
            tris.extend([[a, b, c], [a, c, e]])
            # -Z (gz = 0)
            a, b, c, e = _vid(i, j + 1, 0), _vid(i + 1, j + 1, 0), _vid(i + 1, j, 0), _vid(i, j, 0)
            tris.extend([[a, b, c], [a, c, e]])
            # +Y (gy = m)
            a, b, c, e = _vid(i + 1, m, j), _vid(i, m, j), _vid(i, m, j + 1), _vid(i + 1, m, j + 1)
            tris.extend([[a, b, c], [a, c, e]])
            # -Y (gy = 0)
            a, b, c, e = _vid(i, 0, j), _vid(i + 1, 0, j), _vid(i + 1, 0, j + 1), _vid(i, 0, j + 1)
            tris.extend([[a, b, c], [a, c, e]])
            # +X (gx = m)
            a, b, c, e = _vid(m, i, j), _vid(m, i + 1, j), _vid(m, i + 1, j + 1), _vid(m, i, j + 1)
            tris.extend([[a, b, c], [a, c, e]])
            # -X (gx = 0)
            a, b, c, e = _vid(0, i + 1, j), _vid(0, i, j), _vid(0, i, j + 1), _vid(0, i + 1, j + 1)
            tris.extend([[a, b, c], [a, c, e]])
    return verts, tris


def _gen_prism(w: float, d: float, h: float, sides: int = 32) -> tuple[list[list[float]], list[list[int]]]:
    rx, ry, hz = w * 0.5, d * 0.5, h * 0.5
    n = max(3, int(sides))
    verts: list[list[float]] = []
    # Bottom ring: 0..n-1, Top ring: n..2n-1, Bot center: 2n, Top center: 2n+1
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        verts.append([rx * math.cos(ang), ry * math.sin(ang), -hz])
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        verts.append([rx * math.cos(ang), ry * math.sin(ang), hz])
    bot_c = 2 * n
    top_c = 2 * n + 1
    verts.append([0.0, 0.0, -hz])
    verts.append([0.0, 0.0, hz])

    tris: list[list[int]] = []
    for i in range(n):
        jn = (i + 1) % n
        # Side quad CCW
        tris.append([i, jn, n + jn])
        tris.append([i, n + jn, n + i])
        # Bottom cap (-Z)
        tris.append([bot_c, jn, i])
        # Top cap (+Z)
        tris.append([top_c, n + i, n + jn])
    return verts, tris


def _gen_tube(w: float, d: float, h: float, sides: int = 32, wall_ratio: float = 0.58) -> tuple[list[list[float]], list[list[int]]]:
    rx, ry, hz = w * 0.5, d * 0.5, h * 0.5
    irx, iry = rx * wall_ratio, ry * wall_ratio
    n = max(6, int(sides))
    verts: list[list[float]] = []
    # 4 rings: outer_bot (0), outer_top (n), inner_top (2n), inner_bot (3n)
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        verts.append([rx * math.cos(ang), ry * math.sin(ang), -hz])
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        verts.append([rx * math.cos(ang), ry * math.sin(ang), hz])
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        verts.append([irx * math.cos(ang), iry * math.sin(ang), hz])
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        verts.append([irx * math.cos(ang), iry * math.sin(ang), -hz])

    tris: list[list[int]] = []
    for i in range(n):
        jn = (i + 1) % n
        for r0 in range(4):
            r1 = (r0 + 1) % 4
            a, b = r0 * n + i, r0 * n + jn
            c, e = r1 * n + jn, r1 * n + i
            tris.append([a, b, c])
            tris.append([a, c, e])
    return verts, tris


def _gen_cone(w: float, d: float, h: float, sides: int = 32) -> tuple[list[list[float]], list[list[int]]]:
    rx, ry, hz = w * 0.5, d * 0.5, h * 0.5
    n = max(3, int(sides))
    verts: list[list[float]] = []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        verts.append([rx * math.cos(ang), ry * math.sin(ang), -hz])
    bot_c = n
    apex = n + 1
    verts.append([0.0, 0.0, -hz])
    verts.append([0.0, 0.0, hz])
    tris: list[list[int]] = []
    for i in range(n):
        jn = (i + 1) % n
        tris.append([i, jn, apex])
        tris.append([bot_c, jn, i])
    return verts, tris


def _gen_pyramid(w: float, d: float, h: float) -> tuple[list[list[float]], list[list[int]]]:
    hx, hy, hz = w * 0.5, d * 0.5, h * 0.5
    verts = [
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [0.0, 0.0, hz],
    ]
    tris = [
        [0, 3, 2], [0, 2, 1],  # base -Z
        [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4],
    ]
    return verts, tris


def _gen_sphere(w: float, d: float, h: float, rings: int = 16, segs: int = 28) -> tuple[list[list[float]], list[list[int]]]:
    rx, ry, rz = w * 0.5, d * 0.5, h * 0.5
    south = 0
    verts: list[list[float]] = [[0.0, 0.0, -rz]]
    for ri in range(1, rings):
        phi = -math.pi * 0.5 + math.pi * ri / rings
        cp, sp = math.cos(phi), math.sin(phi)
        for si in range(segs):
            theta = 2.0 * math.pi * si / segs
            verts.append([rx * cp * math.cos(theta), ry * cp * math.sin(theta), rz * sp])
    north = len(verts)
    verts.append([0.0, 0.0, rz])

    tris: list[list[int]] = []
    # South pole cap
    for si in range(segs):
        sn = (si + 1) % segs
        tris.append([south, 1 + sn, 1 + si])
    # Middle bands
    for ri in range(rings - 2):
        r0 = 1 + ri * segs
        r1 = r0 + segs
        for si in range(segs):
            sn = (si + 1) % segs
            tris.append([r0 + si, r0 + sn, r1 + sn])
            tris.append([r0 + si, r1 + sn, r1 + si])
    # North pole cap
    top_r = 1 + (rings - 2) * segs
    for si in range(segs):
        sn = (si + 1) % segs
        tris.append([top_r + si, top_r + sn, north])
    return verts, tris


def _gen_chamfered_boss(w: float, d: float, h: float, sides: int = 32) -> tuple[list[list[float]], list[list[int]]]:
    """M3 stand-off / heat-set boss with 45° flared skirt, vertical through-bore, and top lead-in chamfer."""
    hz = h * 0.5
    base_r = 0.5 * min(w, d)
    shaft_r = 0.78 * base_r
    bore_r = max(0.3, min(2.05, 0.34 * base_r, 0.68 * shaft_r))
    skirt_h = min(0.28 * h, max(0.25, base_r - shaft_r))
    lead_h = min(0.55, 0.14 * h)
    lead_r = min(0.88 * shaft_r, bore_r + min(0.45, 0.35 * (shaft_r - bore_r)))

    profile: list[tuple[float, float]] = [
        (base_r, -hz),
        (shaft_r, -hz + skirt_h),
        (shaft_r, hz),
        (lead_r, hz),
        (bore_r, hz - lead_h),
        (bore_r, -hz),
    ]
    n = max(12, int(sides))
    verts: list[list[float]] = []
    for rad, z in profile:
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            verts.append([rad * math.cos(ang), rad * math.sin(ang), z])

    m = len(profile)
    tris: list[list[int]] = []
    for ri in range(m):
        rj = (ri + 1) % m
        for i in range(n):
            jn = (i + 1) % n
            a, b = ri * n + i, ri * n + jn
            c, e = rj * n + jn, rj * n + i
            tris.append([a, b, c])
            tris.append([a, c, e])
    return verts, tris


def _gen_spur_gear(w: float, d: float, h: float) -> tuple[list[list[float]], list[list[int]]]:
    """Involute-style spur gear with star-convex tooth profile and central circular shaft bore."""
    outer_r = 0.5 * min(w, d)
    root_r = 0.76 * outer_r
    teeth = max(8, min(28, int(round(min(w, d) / 2.2))))
    bore_r = max(0.4, min(0.68 * root_r, max(1.5, 0.18 * min(w, d))))
    hz = h * 0.5

    # 4 perimeter stations per tooth (strictly increasing CCW angles -> star-convex around origin)
    pitch = 2.0 * math.pi / teeth
    phases = (0.0, 0.24, 0.52, 0.76)
    radii = (root_r, outer_r, outer_r, root_r)
    pts_outer: list[tuple[float, float]] = []
    pts_bore: list[tuple[float, float]] = []
    for t in range(teeth):
        base_ang = t * pitch
        for ph, rad in zip(phases, radii):
            ang = base_ang + ph * pitch
            pts_outer.append((rad * math.cos(ang), rad * math.sin(ang)))
            pts_bore.append((bore_r * math.cos(ang), bore_r * math.sin(ang)))

    n = len(pts_outer)
    verts: list[list[float]] = []
    for x, y in pts_outer:
        verts.append([x, y, -hz])
    for x, y in pts_outer:
        verts.append([x, y, hz])
    for x, y in pts_bore:
        verts.append([x, y, hz])
    for x, y in pts_bore:
        verts.append([x, y, -hz])

    tris: list[list[int]] = []
    for i in range(n):
        jn = (i + 1) % n
        for r0 in range(4):
            r1 = (r0 + 1) % 4
            a, b = r0 * n + i, r0 * n + jn
            c, e = r1 * n + jn, r1 * n + i
            tris.append([a, b, c])
            tris.append([a, c, e])
    return verts, tris


def _gen_mounting_plate(w: float, d: float, h: float) -> tuple[list[list[float]], list[list[int]]]:
    """
    4-hole chamfered mounting flange plate built on a clean 3x3 grid:
      - 4 corner cells carry circular M3 clearance through-holes + outer corner bevels
      - 4 side bridge cells + 1 center cell are pure flat solid quads (zero holes!)
        so stacked bosses, hubs, and snap-fit connectors stitch cleanly onto flat faces.
    Welded shared vertices along internal seams, zero internal walls, 100% 2-manifold.
    """
    hx, hy, hz = w * 0.5, d * 0.5, h * 0.5
    if w < 10.0 or d < 10.0:
        return _gen_box(w, d, h)

    hole_r = max(0.8, min(1.8, 0.10 * min(w, d)))
    # Corner cell width/height guaranteed large enough for hole + walls
    cw = max(hole_r * 2.0 + 2.4, min(hx * 0.72, 0.28 * w))
    ch = max(hole_r * 2.0 + 2.4, min(hy * 0.72, 0.28 * d))
    if cw >= hx - 0.5 or ch >= hy - 0.5:
        return _gen_box(w, d, h)

    x_split = hx - cw  # inner vertical grid lines at -x_split, +x_split
    y_split = hy - ch  # inner horizontal grid lines at -y_split, +y_split
    corner_ch = min(2.6, 0.14 * min(w, d), 0.32 * min(cw, ch))

    vmap: dict[tuple[float, float, float], int] = {}
    verts: list[list[float]] = []
    tris: list[list[int]] = []

    def _vid(x: float, y: float, z: float) -> int:
        key = (round(x, 5), round(y, 5), round(z, 5))
        idx = vmap.get(key)
        if idx is None:
            idx = len(verts)
            vmap[key] = idx
            verts.append([float(x), float(y), float(z)])
        return idx

    def _emit_solid_cell(x0: float, x1: float, y0: float, y1: float) -> None:
        ot00, ot10, ot11, ot01 = _vid(x0, y0, hz), _vid(x1, y0, hz), _vid(x1, y1, hz), _vid(x0, y1, hz)
        ob00, ob10, ob11, ob01 = _vid(x0, y0, -hz), _vid(x1, y0, -hz), _vid(x1, y1, -hz), _vid(x0, y1, -hz)
        # Top (+Z) and bottom (-Z)
        tris.extend([[ot00, ot10, ot11], [ot00, ot11, ot01]])
        tris.extend([[ob00, ob11, ob10], [ob00, ob01, ob11]])
        # Exterior side walls only (touching ±hx or ±hy)
        if abs(y0 + hy) < 1e-5:
            tris.extend([[ob00, ob10, ot10], [ob00, ot10, ot00]])
        if abs(y1 - hy) < 1e-5:
            tris.extend([[ob11, ob01, ot01], [ob11, ot01, ot11]])
        if abs(x0 + hx) < 1e-5:
            tris.extend([[ob01, ob00, ot00], [ob01, ot00, ot01]])
        if abs(x1 - hx) < 1e-5:
            tris.extend([[ob10, ob11, ot11], [ob10, ot11, ot10]])

    # Emit 5 solid cells (center + 4 side bridges)
    _emit_solid_cell(-x_split, x_split, -y_split, y_split)  # center
    _emit_solid_cell(-x_split, x_split, y_split, hy)        # north
    _emit_solid_cell(-x_split, x_split, -hy, -y_split)      # south
    _emit_solid_cell(x_split, hx, -y_split, y_split)        # east
    _emit_solid_cell(-hx, -x_split, -y_split, y_split)      # west

    # Emit 4 corner cells with circular M3 clearance hole & chamfered exterior corner
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x0, x1 = (x_split, hx) if sx > 0 else (-hx, -x_split)
            y0, y1 = (y_split, hy) if sy > 0 else (-hy, -y_split)
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            ext_x = hx if sx > 0 else -hx
            ext_y = hy if sy > 0 else -hy

            raw_corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            ext_idx = next(
                idx for idx, (px, py) in enumerate(raw_corners)
                if abs(px - ext_x) < 1e-6 and abs(py - ext_y) < 1e-6
            )
            # Single clean perimeter loop (5 vertices with beveled exterior corner; exact single
            # edge along each interior seam matching the adjacent solid cell's vertices!).
            outer_pts: list[tuple[float, float]] = []
            for e_idx in range(4):
                p0 = raw_corners[e_idx]
                p1 = raw_corners[(e_idx + 1) % 4]
                if e_idx == ext_idx and corner_ch > 0.15:
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    el = math.hypot(dx, dy)
                    outer_pts.append((p0[0] + dx / el * corner_ch, p0[1] + dy / el * corner_ch))
                elif (e_idx + 1) % 4 == ext_idx and corner_ch > 0.15:
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    el = math.hypot(dx, dy)
                    outer_pts.append(p0)
                    outer_pts.append((p1[0] - dx / el * corner_ch, p1[1] - dy / el * corner_ch))
                else:
                    outer_pts.append(p0)

            # Subdivide exterior edges + bevel smoothly while keeping interior seam edges UNSPLIT (1 edge each!)
            sub_outer: list[tuple[float, float]] = []
            k_len = len(outer_pts)
            for i in range(k_len):
                p0 = outer_pts[i]
                p1 = outer_pts[(i + 1) % k_len]
                is_seam = (
                    (abs(p0[0] - sx * x_split) < 1e-5 and abs(p1[0] - sx * x_split) < 1e-5)
                    or (abs(p0[1] - sy * y_split) < 1e-5 and abs(p1[1] - sy * y_split) < 1e-5)
                )
                steps = 1 if is_seam else 4
                for st in range(steps):
                    t = st / steps
                    sub_outer.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t))

            # Build strictly matched angular hole ring (extra mid-nodes along interior seam angles for roundness)
            n = len(sub_outer)
            bore_pts: list[tuple[float, float]] = [
                (cx + hole_r * math.cos(math.atan2(py - cy, px - cx)), cy + hole_r * math.sin(math.atan2(py - cy, px - cx)))
                for px, py in sub_outer
            ]
            # Collect extra curved bore points per interior seam so the M3 hole looks smooth and round!
            for i in range(n):
                jn = (i + 1) % n
                ox0, oy0 = sub_outer[i]
                ox1, oy1 = sub_outer[jn]
                bx0, by0 = bore_pts[i]
                bx1, by1 = bore_pts[jn]
                is_seam = (
                    (abs(ox0 - sx * x_split) < 1e-5 and abs(ox1 - sx * x_split) < 1e-5)
                    or (abs(oy0 - sy * y_split) < 1e-5 and abs(oy1 - sy * y_split) < 1e-5)
                )
                ot0, ot1 = _vid(ox0, oy0, hz), _vid(ox1, oy1, hz)
                ob0, ob1 = _vid(ox0, oy0, -hz), _vid(ox1, oy1, -hz)
                if is_seam:
                    # Fan 4 smooth circular bore arc segments against the single shared outer seam edge (zero T-junctions!)
                    a0 = math.atan2(by0 - cy, bx0 - cx)
                    a1 = math.atan2(by1 - cy, bx1 - cx)
                    da = a1 - a0
                    while da <= -math.pi:
                        da += 2.0 * math.pi
                    while da > math.pi:
                        da -= 2.0 * math.pi
                    arc_steps = 4
                    arc_pts = [
                        (cx + hole_r * math.cos(a0 + da * s / arc_steps), cy + hole_r * math.sin(a0 + da * s / arc_steps))
                        for s in range(arc_steps + 1)
                    ]
                    for s in range(arc_steps):
                        ax0, ay0 = arc_pts[s]
                        ax1, ay1 = arc_pts[s + 1]
                        at0, at1 = _vid(ax0, ay0, hz), _vid(ax1, ay1, hz)
                        ab0, ab1 = _vid(ax0, ay0, -hz), _vid(ax1, ay1, -hz)
                        # Bore wall
                        tris.extend([[at0, at1, ab1], [at0, ab1, ab0]])
                        # Top/bottom triangles fanned from ot0 / ob0
                        tris.append([ot0, at1, at0])
                        tris.append([ob0, ab0, ab1])
                    # Close wedge to ot1 / ob1
                    at_end = _vid(arc_pts[-1][0], arc_pts[-1][1], hz)
                    ab_end = _vid(arc_pts[-1][0], arc_pts[-1][1], -hz)
                    tris.append([ot0, ot1, at_end])
                    tris.append([ob0, ab_end, ob1])
                else:
                    bt0, bt1 = _vid(bx0, by0, hz), _vid(bx1, by1, hz)
                    bb0, bb1 = _vid(bx0, by0, -hz), _vid(bx1, by1, -hz)
                    tris.extend([[ot0, ot1, bt1], [ot0, bt1, bt0]])
                    tris.extend([[ob0, bb1, ob1], [ob0, bb0, bb1]])
                    tris.extend([[bt0, bt1, bb1], [bt0, bb1, bb0]])
                    tris.extend([[ob0, ob1, ot1], [ob0, ot1, ot0]])

    return verts, tris


def _build_primitive_mesh(prim: dict[str, Any]) -> tuple[list[list[float]], list[list[int]]]:
    ptype = str(prim.get("type", "box")).lower()
    size = prim.get("size", [10.0, 10.0, 10.0])
    w, d, h = max(0.5, float(size[0])), max(0.5, float(size[1])), max(0.5, float(size[2]))

    if ptype == "box":
        verts, tris = _gen_box(w, d, h)
    elif ptype == "rounded_box":
        verts, tris = _gen_rounded_box(w, d, h)
    elif ptype == "cylinder":
        verts, tris = _gen_prism(w, d, h, sides=32)
    elif ptype == "hex_prism":
        verts, tris = _gen_prism(w, d, h, sides=6)
    elif ptype == "tube":
        verts, tris = _gen_tube(w, d, h, sides=32)
    elif ptype == "cone":
        verts, tris = _gen_cone(w, d, h, sides=32)
    elif ptype == "pyramid":
        verts, tris = _gen_pyramid(w, d, h)
    elif ptype == "sphere":
        verts, tris = _gen_sphere(w, d, h)
    elif ptype == "chamfered_boss":
        verts, tris = _gen_chamfered_boss(w, d, h)
    elif ptype == "spur_gear":
        verts, tris = _gen_spur_gear(w, d, h)
    elif ptype == "mounting_plate":
        verts, tris = _gen_mounting_plate(w, d, h)
    else:
        verts, tris = _gen_box(w, d, h)

    rot = prim.get("rot", [0.0, 0.0, 0.0])
    pos = prim.get("pos", [0.0, 0.0, 0.0])
    R = _euler_xyz_matrix(float(rot[0]), float(rot[1]), float(rot[2]))
    arr = np.asarray(verts, dtype=np.float64) @ R.T
    arr[:, 0] += float(pos[0])
    arr[:, 1] += float(pos[1])
    arr[:, 2] += float(pos[2])
    out_verts = [[float(x), float(y), float(z)] for x, y, z in arr]
    return out_verts, tris


def _extract_planar_faces(
    vertices: list[list[float]],
    triangles: list[list[int]],
    min_area: float = 4.0,
) -> list[dict[str, Any]]:
    """Group triangles by coplanar normal & plane offset to detect contact faces."""
    groups: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    norms: dict[tuple[int, int, int, int], tuple[float, float, float]] = {}
    for ti, (a, b, c) in enumerate(triangles):
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        cr = _v_cross(_v_sub(vb, va), _v_sub(vc, va))
        area2 = _v_len(cr)
        if area2 < 1e-8:
            continue
        fn = (cr[0] / area2, cr[1] / area2, cr[2] / area2)
        d = _v_dot(va, fn)
        key = (round(fn[0] * 100), round(fn[1] * 100), round(fn[2] * 100), round(d * 5))
        groups[key].append(ti)
        norms[key] = fn

    faces: list[dict[str, Any]] = []
    for key, tlist in groups.items():
        fn = norms[key]
        t1, t2, nn = _basis_from_normal(fn)
        us: list[float] = []
        vs: list[float] = []
        area = 0.0
        d_sum = 0.0
        for ti in tlist:
            a, b, c = triangles[ti]
            va, vb, vc = vertices[a], vertices[b], vertices[c]
            area += 0.5 * _v_len(_v_cross(_v_sub(vb, va), _v_sub(vc, va)))
            for p in (va, vb, vc):
                us.append(_v_dot(p, t1))
                vs.append(_v_dot(p, t2))
                d_sum += _v_dot(p, nn)
        if area < min_area:
            continue
        avg_d = d_sum / (len(tlist) * 3)
        faces.append({
            "normal": nn,
            "t1": t1,
            "t2": t2,
            "d": avg_d,
            "u_min": min(us),
            "u_max": max(us),
            "v_min": min(vs),
            "v_max": max(vs),
            "area": area,
            "tris": tlist,
        })
    return faces


def _voxelize_primitives(
    primitives: list[dict[str, Any]],
    voxel_size_mm: float,
) -> dict[tuple[int, int, int], str]:
    """Rasterize studio primitives into a solid integer voxel grid."""
    S = max(0.8, float(voxel_size_mm))
    grid: dict[tuple[int, int, int], str] = {}
    for prim in primitives:
        col = _normalize_hex(prim.get("color", "#CCCCCC"))
        ptype = str(prim.get("type", "box")).lower()
        size = prim.get("size", [10.0, 10.0, 10.0])
        hx, hy, hz = float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5
        pos = prim.get("pos", [0.0, 0.0, 0.0])
        rot = prim.get("rot", [0.0, 0.0, 0.0])
        R = _euler_xyz_matrix(float(rot[0]), float(rot[1]), float(rot[2]))
        R_inv = R.T

        verts, _tris = _build_primitive_mesh(prim)
        mn, mx, _sz = _compute_bbox(verts)
        ix0, ix1 = int(math.floor(mn[0] / S)), int(math.ceil(mx[0] / S))
        iy0, iy1 = int(math.floor(mn[1] / S)), int(math.ceil(mx[1] / S))
        iz0, iz1 = int(math.floor(mn[2] / S)), int(math.ceil(mx[2] / S))

        for ix in range(ix0, ix1 + 1):
            wx = (ix + 0.5) * S - float(pos[0])
            for iy in range(iy0, iy1 + 1):
                wy = (iy + 0.5) * S - float(pos[1])
                for iz in range(iz0, iz1 + 1):
                    wz = (iz + 0.5) * S - float(pos[2])
                    lp = R_inv @ np.array([wx, wy, wz], dtype=np.float64)
                    lx, ly, lz = float(lp[0]), float(lp[1]), float(lp[2])
                    inside = False
                    if ptype in ("box", "rounded_box"):
                        inside = abs(lx) <= hx and abs(ly) <= hy and abs(lz) <= hz
                    elif ptype == "cylinder":
                        inside = abs(lz) <= hz and (lx / max(hx, 1e-6)) ** 2 + (ly / max(hy, 1e-6)) ** 2 <= 1.0
                    elif ptype == "tube":
                        r2 = (lx / max(hx, 1e-6)) ** 2 + (ly / max(hy, 1e-6)) ** 2
                        inside = abs(lz) <= hz and 0.58 ** 2 <= r2 <= 1.0
                    elif ptype == "sphere":
                        inside = (lx / max(hx, 1e-6)) ** 2 + (ly / max(hy, 1e-6)) ** 2 + (lz / max(hz, 1e-6)) ** 2 <= 1.0
                    elif ptype == "cone":
                        if -hz <= lz <= hz:
                            t = (hz - lz) / max(2.0 * hz, 1e-6)
                            inside = (lx / max(hx, 1e-6)) ** 2 + (ly / max(hy, 1e-6)) ** 2 <= t * t
                    elif ptype == "pyramid":
                        if -hz <= lz <= hz:
                            t = (hz - lz) / max(2.0 * hz, 1e-6)
                            inside = abs(lx) <= hx * t and abs(ly) <= hy * t
                    elif ptype == "hex_prism":
                        inside = abs(lz) <= hz and (lx / max(hx, 1e-6)) ** 2 + (ly / max(hy, 1e-6)) ** 2 <= 0.90
                    elif ptype == "chamfered_boss":
                        base_r = min(hx, hy)
                        bore_r = max(0.3, min(2.05, 0.34 * base_r, 0.68 * 0.78 * base_r))
                        r_xy = math.hypot(lx, ly)
                        inside = abs(lz) <= hz and bore_r <= r_xy <= 0.90 * base_r
                    elif ptype == "spur_gear":
                        outer_r = min(hx, hy)
                        bore_r = max(0.4, min(0.68 * 0.76 * outer_r, max(1.5, 0.18 * 2.0 * outer_r)))
                        r_xy = math.hypot(lx, ly)
                        inside = abs(lz) <= hz and bore_r <= r_xy <= 0.92 * outer_r
                    elif ptype == "mounting_plate":
                        inside = abs(lx) <= hx and abs(ly) <= hy and abs(lz) <= hz
                    else:
                        inside = abs(lx) <= hx and abs(ly) <= hy and abs(lz) <= hz
                    if inside:
                        grid[(ix, iy, iz)] = col
    return grid


# ---------------------------------------------------------------------------
# Public API: Studio Scene Builder
# ---------------------------------------------------------------------------

def build_studio_scene(
    primitives: list[dict[str, Any]],
    voxels: list[dict[str, Any]],
    voxel_size_mm: float = 2.5,
    separate_by_color: bool = True,
    clearance_mm: float = 0.20,
    connector_type: str = "auto",
    bed_size_mm: tuple[float, float] = (220.0, 220.0),
    voxel_fusion: bool = False,
) -> dict[str, Any]:
    """
    Build a complete multi-part 3D-printable studio scene from primitives and/or voxels.

    Returns:
        ``{"assembled_parts", "print_bed_parts", "palette", "connectors_summary", "unified_mesh"}``.
    """
    S = max(0.8, float(voxel_size_mm))
    tol = max(0.05, float(clearance_mm))

    voxel_grid: dict[tuple[int, int, int], str] = {}
    for vx in voxels or []:
        voxel_grid[(int(vx["x"]), int(vx["y"]), int(vx["z"]))] = _normalize_hex(vx.get("color", "#CCCCCC"))

    # Optional voxel fusion mode: rasterize all primitives onto the voxel grid
    if voxel_fusion:
        fused = _voxelize_primitives(primitives or [], S)
        fused.update(voxel_grid)
        if separate_by_color and len(set(fused.values())) > 1:
            return separate_voxels_by_color_glue_free(
                fused,
                voxel_size_mm=S,
                clearance_mm=tol,
                connector_type=connector_type,
                group_name="Studio",
            )
        if not fused:
            return {"assembled_parts": [], "print_bed_parts": [], "palette": [], "connectors_summary": [], "unified_mesh": None}
        res = separate_voxels_by_color_glue_free(
            fused,
            voxel_size_mm=S,
            clearance_mm=tol,
            connector_type=connector_type,
            group_name="Studio",
        )
        res["print_bed_parts"] = orient_and_pack_parts_for_bed(res["assembled_parts"], bed_size_mm=bed_size_mm)
        return res

    assembled_parts: list[dict[str, Any]] = []
    connectors_summary: list[dict[str, Any]] = []
    unified_chunks: list[tuple[list[list[float]], list[list[int]], str | None]] = []

    # 1. Build primitive meshes
    prim_records: list[dict[str, Any]] = []
    for idx, prim in enumerate(primitives or []):
        verts, tris = _build_primitive_mesh(prim)
        col = _normalize_hex(prim.get("color", "#CCCCCC"))
        pid = str(prim.get("id", f"prim_{idx:02d}"))
        pname = str(prim.get("name", f"{prim.get('type', 'Shape').title()} {idx + 1}"))
        prim_records.append({
            "part_id": pid,
            "name": pname,
            "color": col,
            "vertices": verts,
            "triangles": tris,
            "connectors": [],
            "explode_dir": [0.0, 0.0, 0.0],
            "faces": _extract_planar_faces(verts, tris, min_area=4.0),
            "pending_joints": [],
        })
        unified_chunks.append((verts, tris, col))

    # 2. Detect touching coplanar primitives of different colors & schedule collar connectors
    if separate_by_color and len(prim_records) > 1:
        ctype_eff = "dovetail" if connector_type == "dovetail" else "snap_peg"
        used_pairs: set[tuple[int, int]] = set()
        for i in range(len(prim_records)):
            for j in range(i + 1, len(prim_records)):
                if (i, j) in used_pairs:
                    continue
                pa, pb = prim_records[i], prim_records[j]
                if pa["color"] == pb["color"]:
                    continue
                matched = False
                for fa in pa["faces"]:
                    na = fa["normal"]
                    t1, t2 = fa["t1"], fa["t2"]
                    for fb in pb["faces"]:
                        nb = fb["normal"]
                        if _v_dot(na, nb) > -0.995:
                            continue
                        # Check coplanarity: p.na == fa["d"] and p.nb == fb["d"] -> fa["d"] + fb["d"] == 0
                        if abs(fa["d"] + fb["d"]) > 0.25:
                            continue
                        # Project fb's bounds into fa's (t1, t2) frame
                        fb_us: list[float] = []
                        fb_vs: list[float] = []
                        for ti in fb["tris"]:
                            for vi in pb["triangles"][ti]:
                                pt = pb["vertices"][vi]
                                fb_us.append(_v_dot(pt, t1))
                                fb_vs.append(_v_dot(pt, t2))
                        ou0 = max(fa["u_min"], min(fb_us))
                        ou1 = min(fa["u_max"], max(fb_us))
                        ov0 = max(fa["v_min"], min(fb_vs))
                        ov1 = min(fa["v_max"], max(fb_vs))
                        ow = ou1 - ou0
                        oh = ov1 - ov0
                        if ow < 2.8 or oh < 2.8:
                            continue
                        uc = 0.5 * (ou0 + ou1)
                        vc = 0.5 * (ov0 + ov1)
                        plane_d = 0.5 * (fa["d"] - fb["d"])
                        c_mm = (
                            t1[0] * uc + t2[0] * vc + na[0] * plane_d,
                            t1[1] * uc + t2[1] * vc + na[1] * plane_d,
                            t1[2] * uc + t2[2] * vc + na[2] * plane_d,
                        )
                        depth_a = _measure_mesh_backing_depth(pa["vertices"], pa["triangles"], c_mm, (-na[0], -na[1], -na[2]))
                        depth_b = _measure_mesh_backing_depth(pb["vertices"], pb["triangles"], c_mm, na)
                        min_wall = 1.0
                        avail = min(depth_a - min_wall, depth_b - min_wall - 0.35, 5.5)
                        if avail < 1.2:
                            continue
                        r_m = min(3.0, max(1.2, 0.25 * min(ow, oh)))
                        if ctype_eff == "dovetail":
                            r_m = min(r_m, 0.32 * min(ow, oh))
                        # Male on larger volume part, female on smaller
                        vol_a = abs(_compute_signed_volume(pa["vertices"], pa["triangles"]))
                        vol_b = abs(_compute_signed_volume(pb["vertices"], pb["triangles"]))
                        if vol_a >= vol_b:
                            m_rec, f_rec, m_n, f_n = pa, pb, na, nb
                        else:
                            m_rec, f_rec, m_n, f_n = pb, pa, nb, na
                        m_rec["pending_joints"].append({
                            "role": "male",
                            "normal": m_n,
                            "center_mm": c_mm,
                            "connector_type": ctype_eff,
                            "r_m": r_m,
                            "length_mm": avail,
                            "name": f"{m_rec['name']} -> {f_rec['name']}",
                            "plane_d": _v_dot(c_mm, m_n),
                            "t1": t1,
                            "t2": t2,
                        })
                        f_rec["pending_joints"].append({
                            "role": "female",
                            "normal": f_n,
                            "center_mm": c_mm,
                            "connector_type": ctype_eff,
                            "r_m": r_m,
                            "length_mm": avail,
                            "name": f"{m_rec['name']} -> {f_rec['name']}",
                            "plane_d": _v_dot(c_mm, f_n),
                            "t1": t1,
                            "t2": t2,
                        })
                        # Give subtle explode displacement along normal
                        if f_rec["explode_dir"] == [0.0, 0.0, 0.0]:
                            f_rec["explode_dir"] = [m_n[0] * 18.0, m_n[1] * 18.0, m_n[2] * 18.0]
                        used_pairs.add((i, j))
                        matched = True
                        break
                    if matched:
                        break

        # Partition any coplanar face carrying multiple joints using T-junction-free edge splits
        for rec in prim_records:
            pjs = rec["pending_joints"]
            if not pjs:
                continue
            verts = rec["vertices"]
            tris = rec["triangles"]

            # Group joints by coplanar normal & plane_d
            by_plane: dict[tuple[int, int, int, int], list[dict[str, Any]]] = defaultdict(list)
            for pj in pjs:
                nn = pj["normal"]
                key = (round(nn[0] * 100), round(nn[1] * 100), round(nn[2] * 100), round(pj["plane_d"] * 2))
                by_plane[key].append(pj)

            for grp in by_plane.values():
                if len(grp) >= 2:
                    t1, t2, nn = grp[0]["t1"], grp[0]["t2"], grp[0]["normal"]
                    plane_d = grp[0]["plane_d"]

                    def _kd_partition(items: list[dict[str, Any]], ranges: list[tuple[tuple[float, float, float], float, float]]) -> None:
                        if len(items) <= 1:
                            for pj in items:
                                pj["clip_ranges"] = list(ranges)
                            return
                        us = [_v_dot(pj["center_mm"], t1) for pj in items]
                        vs = [_v_dot(pj["center_mm"], t2) for pj in items]
                        split_ax = t1 if (max(us) - min(us)) >= (max(vs) - min(vs)) else t2
                        items.sort(key=lambda pj: _v_dot(pj["center_mm"], split_ax))
                        k = len(items) // 2
                        mid = 0.5 * (
                            _v_dot(items[k - 1]["center_mm"], split_ax)
                            + _v_dot(items[k]["center_mm"], split_ax)
                        )
                        _split_coplanar_patch_by_line(verts, tris, nn, plane_d, split_ax, mid)
                        _kd_partition(items[:k], ranges + [(split_ax, -1e9, mid)])
                        _kd_partition(items[k:], ranges + [(split_ax, mid, 1e9)])

                    _kd_partition(grp, [])

            for pj in pjs:
                res = _stitch_planar_connector(
                    verts,
                    tris,
                    normal=pj["normal"],
                    center_mm=pj["center_mm"],
                    role=pj["role"],
                    connector_type=pj["connector_type"],
                    clearance_mm=tol,
                    r_m=pj["r_m"],
                    length_mm=pj["length_mm"],
                    clip_ranges=pj.get("clip_ranges"),
                )
                if res is not None:
                    verts, tris, meta = res
                    meta["name"] = pj["name"]
                    rec["connectors"].append(meta)
            rec["vertices"] = verts
            rec["triangles"] = tris

    for rec in prim_records:
        part = _make_part_dict(
            part_id=rec["part_id"],
            name=rec["name"],
            group="Primitives",
            color=rec["color"],
            vertices=rec["vertices"],
            triangles=rec["triangles"],
            triangle_colors=None,
            explode_dir=rec["explode_dir"],
            connectors=rec["connectors"],
        )
        assembled_parts.append(part)
        for c in part["connectors"]:
            connectors_summary.append({
                "part_id": part["part_id"],
                "part_name": part["name"],
                "type": c.get("type", "snap_peg"),
                "role": c.get("role", "male"),
                "axis": c.get("axis", [0.0, 0.0, 1.0]),
                "clearance_mm": c.get("clearance_mm", tol),
                "name": c.get("name", c.get("type", "connector")),
            })

    # 3. Process voxels (center horizontally around origin if no primitives override)
    if voxel_grid:
        vox_res = separate_voxels_by_color_glue_free(
            voxel_grid,
            voxel_size_mm=S,
            clearance_mm=tol,
            connector_type=connector_type,
            group_name="Voxels",
            origin_mm=(0.0, 0.0, 0.0),
        )
        if separate_by_color:
            assembled_parts.extend(vox_res["assembled_parts"])
            connectors_summary.extend(vox_res["connectors_summary"])
        elif vox_res["unified_mesh"] is not None:
            assembled_parts.append(vox_res["unified_mesh"])
        if vox_res["unified_mesh"] is not None:
            um = vox_res["unified_mesh"]
            unified_chunks.append((um["vertices"], um["triangles"], um["color"]))

    # Shift assembled scene so min_z >= 0 (if any negative z)
    if assembled_parts:
        global_min_z = min(
            min(v[2] for v in p["vertices"])
            for p in assembled_parts
            if p["vertices"]
        )
        if global_min_z < 0.0:
            shift = -global_min_z
            for p in assembled_parts:
                for v in p["vertices"]:
                    v[2] += shift
                for c in p.get("connectors", []):
                    if "center_mm" in c:
                        c["center_mm"][2] = round(float(c["center_mm"][2] + shift), 3)

    # Unified mesh
    unified_mesh: dict[str, Any] | None = None
    if unified_chunks:
        uv, ut, utc = _merge_meshes(unified_chunks)
        if uv:
            gmz = min(v[2] for v in uv)
            if gmz < 0.0:
                for v in uv:
                    v[2] -= gmz
            unified_mesh = _make_part_dict(
                part_id="studio_unified",
                name="Studio Scene (Unified)",
                group="Studio",
                color=Counter(utc).most_common(1)[0][0],
                vertices=uv,
                triangles=ut,
                triangle_colors=utc,
                explode_dir=[0.0, 0.0, 0.0],
                connectors=[],
            )

    # Palette across assembled parts
    pcounts: Counter[str] = Counter()
    for p in assembled_parts:
        pcounts[p["color"]] += 1
    palette = [
        {
            "color": col,
            "color_name": color_name_from_hex(col),
            "part_count": cnt,
        }
        for col, cnt in pcounts.most_common()
    ]

    print_bed_parts = orient_and_pack_parts_for_bed(assembled_parts, bed_size_mm=bed_size_mm)

    return {
        "assembled_parts": assembled_parts,
        "print_bed_parts": print_bed_parts,
        "palette": palette,
        "connectors_summary": connectors_summary,
        "unified_mesh": unified_mesh,
    }


# ---------------------------------------------------------------------------
# Public API: 4 Rich Multi-Color 3D-Printable Studio Templates
# ---------------------------------------------------------------------------

def get_studio_templates() -> list[dict[str, Any]]:
    """Return 4 ready-to-print multi-color 3D Studio templates."""
    # Template 1: modular_bot ("Snap-Fit Desk Robot") — 4 colors
    bot_prims = [
        {"id": "bot_foot_l", "type": "box", "pos": [-8.0, 0.0, 4.0], "size": [10.0, 14.0, 8.0], "rot": [0, 0, 0], "color": "#3A3F47", "name": "Left Boot"},
        {"id": "bot_foot_r", "type": "box", "pos": [8.0, 0.0, 4.0], "size": [10.0, 14.0, 8.0], "rot": [0, 0, 0], "color": "#3A3F47", "name": "Right Boot"},
        {"id": "bot_leg_l", "type": "box", "pos": [-8.0, 0.0, 14.0], "size": [9.0, 10.0, 12.0], "rot": [0, 0, 0], "color": "#346CD6", "name": "Left Leg"},
        {"id": "bot_leg_r", "type": "box", "pos": [8.0, 0.0, 14.0], "size": [9.0, 10.0, 12.0], "rot": [0, 0, 0], "color": "#346CD6", "name": "Right Leg"},
        {"id": "bot_torso", "type": "box", "pos": [0.0, 0.0, 32.0], "size": [28.0, 16.0, 24.0], "rot": [0, 0, 0], "color": "#A6AEB8", "name": "Torso Chassis"},
        {"id": "bot_core", "type": "box", "pos": [0.0, -9.5, 33.0], "size": [10.0, 3.0, 10.0], "rot": [0, 0, 0], "color": "#00A8AF", "name": "Chest Core"},
        {"id": "bot_arm_l", "type": "box", "pos": [-18.5, 0.0, 33.0], "size": [9.0, 10.0, 18.0], "rot": [0, 0, 0], "color": "#346CD6", "name": "Left Arm"},
        {"id": "bot_arm_r", "type": "box", "pos": [18.5, 0.0, 33.0], "size": [9.0, 10.0, 18.0], "rot": [0, 0, 0], "color": "#346CD6", "name": "Right Arm"},
        {"id": "bot_head", "type": "box", "pos": [0.0, 0.0, 53.0], "size": [22.0, 18.0, 18.0], "rot": [0, 0, 0], "color": "#3A3F47", "name": "Head"},
        {"id": "bot_visor", "type": "box", "pos": [0.0, -10.5, 54.0], "size": [16.0, 3.0, 7.0], "rot": [0, 0, 0], "color": "#00A8AF", "name": "Glowing Visor"},
    ]

    # Template 2: desk_organizer ("2-Color Modular Pen & SD Card Organizer")
    org_prims = [
        {"id": "org_base", "type": "box", "pos": [0.0, 0.0, 4.0], "size": [88.0, 46.0, 8.0], "rot": [0, 0, 0], "color": "#3A3F47", "name": "Organizer Base"},
        {"id": "org_pen_floor", "type": "cylinder", "pos": [-22.0, 0.0, 12.0], "size": [35.0, 35.0, 8.0], "rot": [0, 0, 0], "color": "#00A8AF", "name": "Pen Cup Floor"},
        {"id": "org_pen_cup", "type": "tube", "pos": [-22.0, 0.0, 38.0], "size": [33.6, 33.6, 44.0], "rot": [0, 0, 0], "color": "#00A8AF", "name": "Pen Cup Rim"},
        {"id": "org_card_tray", "type": "box", "pos": [22.0, -8.0, 16.0], "size": [34.0, 22.0, 16.0], "rot": [0, 0, 0], "color": "#00A8AF", "name": "SD Card Dock"},
        {"id": "org_back_wall", "type": "box", "pos": [22.0, 12.0, 24.0], "size": [34.0, 10.0, 32.0], "rot": [0, 0, 0], "color": "#00A8AF", "name": "Note Divider"},
    ]

    # Template 3: emblem_badge ("3-Color Snap-In Keychain / Coaster Tile") — base + voxel emblem
    emblem_voxels: list[dict[str, Any]] = []
    # 12x12 pixel coaster with heart emblem inlay
    heart = [
        "............",
        "..RR....RR..",
        ".RRRR..RRRR.",
        ".RRRRRRRRRR.",
        ".RRRRRRRRRR.",
        "..RRRRRRRR..",
        "...RRRRRR...",
        "....RRRR....",
        ".....RR.....",
        "............",
        "............",
        "............",
    ]
    for ry, row in enumerate(heart):
        for cx, ch in enumerate(row):
            # Bottom 3 layers: charcoal base tile with white inner border
            is_border = cx == 0 or cx == 11 or ry == 0 or ry == 11
            emblem_voxels.append({"x": cx, "y": 11 - ry, "z": 0, "color": "#3A3F47"})
            emblem_voxels.append({"x": cx, "y": 11 - ry, "z": 1, "color": "#3A3F47"})
            if is_border:
                emblem_voxels.append({"x": cx, "y": 11 - ry, "z": 2, "color": "#F0F0EB"})
            elif ch == "R":
                emblem_voxels.append({"x": cx, "y": 11 - ry, "z": 2, "color": "#D63031"})
            else:
                emblem_voxels.append({"x": cx, "y": 11 - ry, "z": 2, "color": "#3A3F47"})

    # Template 4: tolerance_tester ("Printer Snap-Fit Clearance Calibration Block")
    tol_prims = [
        {"id": "tol_base", "type": "box", "pos": [0.0, 0.0, 6.0], "size": [52.0, 26.0, 12.0], "rot": [0, 0, 0], "color": "#3A3F47", "name": "Socket Test Base"},
        {"id": "tol_peg_block_l", "type": "box", "pos": [-13.0, 0.0, 18.0], "size": [18.0, 18.0, 12.0], "rot": [0, 0, 0], "color": "#F58230", "name": "Snap Block A"},
        {"id": "tol_peg_block_r", "type": "box", "pos": [13.0, 0.0, 18.0], "size": [18.0, 18.0, 12.0], "rot": [0, 0, 0], "color": "#F58230", "name": "Snap Block B"},
    ]

    # Template 5: cots_servo_mount ("Maker Gear & M3 Boss Mount") — 3 colors
    cots_prims = [
        {"id": "cots_plate", "type": "mounting_plate", "pos": [0.0, 0.0, 3.0], "size": [64.0, 42.0, 6.0], "rot": [0, 0, 0], "color": "#3A3F47", "name": "4-Hole Base Plate"},
        {"id": "cots_hub_pad", "type": "cylinder", "pos": [0.0, 0.0, 12.0], "size": [10.4, 10.4, 12.0], "rot": [0, 0, 0], "color": "#F59E0B", "name": "Drive Shaft Hub"},
        {"id": "cots_gear", "type": "spur_gear", "pos": [0.0, 0.0, 15.0], "size": [30.0, 30.0, 6.0], "rot": [0, 0, 0], "color": "#F59E0B", "name": "Spur Gear"},
        {"id": "cots_gear_cap", "type": "cylinder", "pos": [0.0, 0.0, 20.0], "size": [14.0, 14.0, 4.0], "rot": [0, 0, 0], "color": "#10B981", "name": "Retaining Cap"},
        {"id": "cots_boss_l", "type": "chamfered_boss", "pos": [-23.0, 0.0, 11.0], "size": [11.0, 11.0, 10.0], "rot": [0, 0, 0], "color": "#10B981", "name": "Left M3 Boss"},
        {"id": "cots_boss_r", "type": "chamfered_boss", "pos": [23.0, 0.0, 11.0], "size": [11.0, 11.0, 10.0], "rot": [0, 0, 0], "color": "#10B981", "name": "Right M3 Boss"},
    ]

    return [
        {
            "id": "modular_bot",
            "name": "Snap-Fit Desk Robot",
            "description": "4-color articulated-style desk robot with automatic glue-free snap-fit joints between boots, legs, torso, arms, head, and glowing visor.",
            "voxel_size_mm": 2.5,
            "primitives": bot_prims,
            "voxels": [],
        },
        {
            "id": "desk_organizer",
            "name": "2-Color Modular Pen & SD Card Organizer",
            "description": "Charcoal weighted base paired with snap-in cyan pen cup, SD card dock, and sticky-note divider for clean single-extruder multi-color printing.",
            "voxel_size_mm": 2.5,
            "primitives": org_prims,
            "voxels": [],
        },
        {
            "id": "emblem_badge",
            "name": "3-Color Snap-In Keychain / Coaster Tile",
            "description": "Multi-color voxel coaster tile featuring a raised white border and crimson heart pixel inlay locked with inward mortise & clearance-inset tenon plugs.",
            "voxel_size_mm": 3.0,
            "primitives": [],
            "voxels": emblem_voxels,
        },
        {
            "id": "tolerance_tester",
            "name": "Printer Snap-Fit Clearance Calibration Block",
            "description": "Compact 2-color test plate with dual snap-fit mating blocks to dial in your printer's ideal clearance (0.15–0.25 mm).",
            "voxel_size_mm": 2.5,
            "primitives": tol_prims,
            "voxels": [],
        },
        {
            "id": "cots_servo_mount",
            "name": "Maker Gear & M3 Boss Mount",
            "description": "3-color mechanical flange mount combining a 4-hole mounting plate, dual M3 heat-set bosses, drive hub, involute-style spur gear, and retaining cap.",
            "voxel_size_mm": 2.5,
            "primitives": cots_prims,
            "voxels": [],
        },
    ]
