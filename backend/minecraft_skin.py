"""Minecraft skin parser, perceptual palette quantizer, voxelizer, and 3MF builder.

Converts standard 64x64, legacy 64x32, and HD power-of-two Minecraft skins into
solid, 3D-printable multi-color voxel characters with optional 2nd-layer relief
and poseable limb snap-fit joints via ``backend.voxel_cad``.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Color helpers & naming table
# ---------------------------------------------------------------------------

_NAMED_COLORS: list[tuple[str, tuple[int, int, int]]] = [
    ("Black", (18, 18, 22)),
    ("Charcoal", (40, 44, 52)),
    ("Dark Slate", (71, 85, 105)),
    ("Slate Gray", (90, 93, 102)),
    ("Gray", (128, 134, 144)),
    ("Steel Silver", (184, 192, 204)),
    ("Light Gray", (203, 213, 225)),
    ("White", (244, 245, 248)),
    ("Crimson", (220, 38, 38)),
    ("Red", (200, 40, 40)),
    ("Dark Red", (127, 29, 29)),
    ("Coral", (244, 114, 94)),
    ("Orange", (249, 115, 22)),
    ("Ginger", (217, 107, 39)),
    ("Gold", (229, 181, 38)),
    ("Yellow", (234, 179, 8)),
    ("Cream", (245, 232, 199)),
    ("Warm Skin", (217, 160, 102)),
    ("Peach Skin", (230, 179, 138)),
    ("Tan", (199, 169, 123)),
    ("Light Brown", (156, 107, 67)),
    ("Brown", (92, 61, 46)),
    ("Dark Brown", (74, 46, 25)),
    ("Lime", (132, 204, 22)),
    ("Neon Green", (34, 197, 94)),
    ("Forest Green", (61, 139, 64)),
    ("Deep Green", (21, 128, 61)),
    ("Teal", (20, 148, 136)),
    ("Cyan", (0, 168, 175)),
    ("Bright Cyan", (6, 182, 212)),
    ("Sky Blue", (56, 189, 248)),
    ("Royal Blue", (29, 78, 216)),
    ("Blue", (37, 99, 235)),
    ("Navy", (30, 58, 138)),
    ("Indigo", (59, 53, 136)),
    ("Purple", (126, 34, 206)),
    ("Lavender", (167, 139, 250)),
    ("Pink", (236, 72, 153)),
    ("Dark Frame", (30, 41, 59)),
]


def _normalize_hex(color: str) -> str:
    """Normalize a hex color string to uppercase ``#RRGGBB``."""
    raw = str(color).strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    elif len(raw) == 8:
        raw = raw[:6]
    if len(raw) != 6:
        raise ValueError(f"Invalid hex color: {color!r}")
    try:
        int(raw, 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color: {color!r}") from exc
    return f"#{raw.upper()}"


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    norm = _normalize_hex(color)
    return int(norm[1:3], 16), int(norm[3:5], 16), int(norm[5:7], 16)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, int(r))):02X}{max(0, min(255, int(g))):02X}{max(0, min(255, int(b))):02X}"


def _rgb_array_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB array ``(..., 3)`` in [0,255] to CIE-LAB (D65)."""
    srgb = np.clip(rgb.astype(np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    # sRGB -> XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = lin @ m.T
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_n = xyz / ref

    delta = 6.0 / 29.0
    delta3 = delta**3
    f = np.where(xyz_n > delta3, np.cbrt(np.maximum(xyz_n, 0.0)), xyz_n / (3.0 * delta**2) + 4.0 / 29.0)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


_NAMED_COLORS_LAB = _rgb_array_to_lab(np.array([rgb for _, rgb in _NAMED_COLORS], dtype=np.float64))


def _rgb_array_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB array ``(..., 3)`` in [0,255] to HSV (H in [0,360), S/V in [0,1])."""
    arr = np.clip(rgb.astype(np.float64) / 255.0, 0.0, 1.0)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.max(arr, axis=-1)
    cmin = np.min(arr, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-12
    r_dom = nz & (cmax == r)
    g_dom = nz & (cmax == g) & ~r_dom
    b_dom = nz & ~r_dom & ~g_dom
    h[r_dom] = 60.0 * (((g[r_dom] - b[r_dom]) / delta[r_dom]) % 6.0)
    h[g_dom] = 60.0 * (((b[g_dom] - r[g_dom]) / delta[g_dom]) + 2.0)
    h[b_dom] = 60.0 * (((r[b_dom] - g[b_dom]) / delta[b_dom]) + 4.0)

    s = np.where(cmax > 1e-12, delta / np.maximum(cmax, 1e-12), 0.0)
    v = cmax
    return np.stack([h, s, v], axis=-1)


def _hue_protected_distance_cross(
    lab_a: np.ndarray,
    hsv_a: np.ndarray,
    lab_b: np.ndarray,
    hsv_b: np.ndarray,
) -> np.ndarray:
    """Compute pairwise hue-protected perceptual distance matrix ``(M, N)``."""
    dL = lab_a[:, None, 0] - lab_b[None, :, 0]
    da = lab_a[:, None, 1] - lab_b[None, :, 1]
    db = lab_a[:, None, 2] - lab_b[None, :, 2]

    h_a, s_a, v_a = hsv_a[:, None, 0], hsv_a[:, None, 1], hsv_a[:, None, 2]
    h_b, s_b, v_b = hsv_b[None, :, 0], hsv_b[None, :, 1], hsv_b[None, :, 2]

    dh_raw = np.abs(h_a - h_b)
    dh = np.minimum(dh_raw, 360.0 - dh_raw)
    ds = np.abs(s_a - s_b)

    same_family = (dh < 12.0) & (ds < 0.28)
    dL_eff = np.where(same_family, dL * 0.55, dL * 0.85)
    dlab2 = dL_eff * dL_eff + da * da + db * db

    s_eff = np.sqrt(np.maximum(0.0, s_a - 0.12) * np.maximum(0.0, s_b - 0.12))
    v_eff = np.minimum(v_a, v_b)
    d_hue = 2.25 * s_eff * v_eff * dh

    chroma_mask = (s_a > 0.20) | (s_b > 0.20)
    d_sat = np.where(chroma_mask, 12.5 * ds * np.maximum(v_a, v_b), 0.0)
    return np.sqrt(dlab2 + d_hue * d_hue + d_sat * d_sat)


def _hue_protected_distance_matrix(lab: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Compute pairwise hue-protected perceptual distance matrix ``D_ij``."""
    return _hue_protected_distance_cross(lab, hsv, lab, hsv)


def _build_active_uv_mask(slim_arms: bool = False) -> np.ndarray:
    """Return a (64, 64) boolean mask of pixels sampled by active base & outer UV faces."""
    mask = np.zeros((64, 64), dtype=bool)
    for spec in _part_specs(slim_arms):
        x0, y0, z0 = spec["x0"], spec["y0"], spec["z0"]
        w, d, h = spec["w"], spec["d"], spec["h"]
        bx, by = spec["base_uv"]
        ox, oy = spec["outer_uv"]
        skip_outer: set[str] = spec["skip_outer_faces"]
        for face in ("top", "bottom", "front", "back", "right", "left"):
            for _, px, py in _face_voxel_and_uv(face, x0, y0, z0, w, d, h, bx, by):
                if 0 <= px < 64 and 0 <= py < 64:
                    mask[py, px] = True
            if face not in skip_outer:
                for _, px, py in _face_voxel_and_uv(face, x0, y0, z0, w, d, h, ox, oy):
                    if 0 <= px < 64 and 0 <= py < 64:
                        mask[py, px] = True
    return mask


def _color_name_from_hex(hex_color: str) -> str:
    norm = _normalize_hex(hex_color)
    rgb = np.array(_hex_to_rgb(norm), dtype=np.float64)
    lab = _rgb_array_to_lab(rgb)
    dists = np.sum((_NAMED_COLORS_LAB - lab) ** 2, axis=-1)
    best_idx = int(np.argmin(dists))
    return f"{_NAMED_COLORS[best_idx][0]} ({norm})"


# ---------------------------------------------------------------------------
# 1. Skin image parsing
# ---------------------------------------------------------------------------

def _mirror_legacy_limb(src: np.ndarray, out: np.ndarray, sx: int, sy: int, dx: int, dy: int) -> None:
    """Copy a 4x4x12 legacy limb UV block from (sx, sy) to (dx, dy), horizontally mirrored.

    Per Minecraft 1.8 skin upgrade rules, Right and Left side faces swap positions
    and every face is horizontally flipped.
    """
    # Top: (sx+4, sy, 4, 4) -> (dx+4, dy, 4, 4)
    out[dy : dy + 4, dx + 4 : dx + 8] = src[sy : sy + 4, sx + 4 : sx + 8][:, ::-1]
    # Bottom: (sx+8, sy, 4, 4) -> (dx+8, dy, 4, 4)
    out[dy : dy + 4, dx + 8 : dx + 12] = src[sy : sy + 4, sx + 8 : sx + 12][:, ::-1]
    # Right (src +0..4) -> Left (dst +8..12)
    out[dy + 4 : dy + 16, dx + 8 : dx + 12] = src[sy + 4 : sy + 16, sx : sx + 4][:, ::-1]
    # Front (src +4..8) -> Front (dst +4..8)
    out[dy + 4 : dy + 16, dx + 4 : dx + 8] = src[sy + 4 : sy + 16, sx + 4 : sx + 8][:, ::-1]
    # Left (src +8..12) -> Right (dst +0..4)
    out[dy + 4 : dy + 16, dx : dx + 4] = src[sy + 4 : sy + 16, sx + 8 : sx + 12][:, ::-1]
    # Back (src +12..16) -> Back (dst +12..16)
    out[dy + 4 : dy + 16, dx + 12 : dx + 16] = src[sy + 4 : sy + 16, sx + 12 : sx + 16][:, ::-1]


def parse_skin_image(png_bytes: bytes) -> dict[str, Any]:
    """Parse raw Minecraft skin PNG bytes into a normalized 64x64 RGBA array.

    Supports:
    - Standard 64x64 skins
    - Legacy 64x32 skins (auto-converted to 64x64 with mirrored left leg/arm)
    - Higher-resolution HD skins (power-of-two / matching 1:1 or 2:1 aspect ratio,
      downsampled via ``Image.NEAREST``)
    """
    if not png_bytes:
        raise ValueError("Empty skin image bytes.")
    try:
        img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    except Exception as exc:
        raise ValueError(f"Failed to decode skin PNG image: {exc}") from exc

    orig_w, orig_h = img.size
    if orig_w < 64 or orig_h < 32:
        raise ValueError(f"Unsupported skin dimensions {orig_w}x{orig_h}; minimum is 64x32 (legacy) or 64x64.")

    is_legacy = False
    if orig_w == orig_h:
        if orig_w != 64:
            img = img.resize((64, 64), Image.NEAREST)
        rgba = np.array(img, dtype=np.uint8)
    elif orig_w == 2 * orig_h:
        is_legacy = True
        if orig_w != 64 or orig_h != 32:
            img = img.resize((64, 32), Image.NEAREST)
        src = np.array(img, dtype=np.uint8)
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        rgba[0:32, 0:64] = src
        # Clear unused legacy margin columns on the bottom-right of top half
        rgba[16:32, 56:64] = 0
        # Mirror Right Leg (0,16) -> Left Leg (16,48)
        _mirror_legacy_limb(src, rgba, 0, 16, 16, 48)
        # Mirror Right Arm (40,16) -> Left Arm (32,48)
        _mirror_legacy_limb(src, rgba, 40, 16, 32, 48)
    else:
        raise ValueError(f"Unsupported skin aspect ratio {orig_w}x{orig_h}; expected 1:1 (64x64) or 2:1 (64x32).")

    # Detect Alex 3px slim arms on modern 64x64 skins.
    # For Steve (4px), right-arm side/back occupies cols 40..55 (rows 20..31).
    # For Alex (3px), cols 54..55 (rows 20..31) are transparent.
    if is_legacy:
        slim_arms = False
    else:
        has_arm_pixels = bool(np.any(rgba[20:32, 40:54, 3] >= 128))
        side_strip_empty = bool(np.all(rgba[20:32, 54:56, 3] < 128))
        slim_arms = bool(has_arm_pixels and side_strip_empty)

    return {
        "rgba": rgba,
        "width": int(orig_w),
        "height": int(orig_h),
        "is_legacy": is_legacy,
        "slim_arms": slim_arms,
    }


# ---------------------------------------------------------------------------
# 2. Perceptual palette quantization & custom color merges
# ---------------------------------------------------------------------------

def _resolve_merge_map(custom_merges: dict[str, str] | None) -> dict[str, str]:
    if not custom_merges:
        return {}
    normalized: dict[str, str] = {}
    for k, v in custom_merges.items():
        try:
            nk = _normalize_hex(k)
            nv = _normalize_hex(v)
        except ValueError:
            continue
        if nk != nv:
            normalized[nk] = nv

    # Flatten chains with cycle protection
    resolved: dict[str, str] = {}
    for src in normalized:
        cur = src
        seen = {cur}
        while cur in normalized:
            nxt = normalized[cur]
            if nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        if cur != src:
            resolved[src] = cur
    return resolved


def _cluster_colors_perceptual(
    unique_rgb: np.ndarray,
    counts: np.ndarray,
    unique_hex: list[str],
    max_colors: int | None,
    color_tolerance: float,
) -> np.ndarray:
    """Two-stage complete-linkage hue-protected clustering returning mapped RGB per unique index."""
    num_unique = len(unique_rgb)
    if num_unique <= 1:
        return unique_rgb.copy()

    lab_all = _rgb_array_to_lab(unique_rgb)
    hsv_all = _rgb_array_to_hsv(unique_rgb)

    # Pre-merge micro-steps (D <= 2.0) deterministically only when many unique colors exist
    if num_unique > 250:
        order = sorted(range(num_unique), key=lambda i: (-int(counts[i]), unique_hex[i]))
        pre_assign = np.empty(num_unique, dtype=np.int32)
        work_rgb_list: list[np.ndarray] = []
        work_lab_list: list[np.ndarray] = []
        work_hsv_list: list[np.ndarray] = []
        work_counts_list: list[int] = []
        work_hex_list: list[str] = []
        for idx in order:
            li = lab_all[idx]
            hi, si, vi = hsv_all[idx]
            merged_to = -1
            if work_lab_list:
                kl = np.asarray(work_lab_list, dtype=np.float64)
                kh = np.asarray(work_hsv_list, dtype=np.float64)
                d = _hue_protected_distance_cross(
                    kl,
                    kh,
                    li[None, :],
                    hsv_all[idx : idx + 1],
                )[:, 0]
                best_k = int(np.argmin(d))
                if float(d[best_k]) <= 2.0:
                    merged_to = best_k
            if merged_to >= 0:
                pre_assign[idx] = merged_to
                work_counts_list[merged_to] += int(counts[idx])
            else:
                new_k = len(work_rgb_list)
                pre_assign[idx] = new_k
                work_rgb_list.append(unique_rgb[idx])
                work_lab_list.append(li)
                work_hsv_list.append(hsv_all[idx])
                work_counts_list.append(int(counts[idx]))
                work_hex_list.append(unique_hex[idx])
        work_rgb = np.asarray(work_rgb_list, dtype=np.uint8)
        work_lab = np.asarray(work_lab_list, dtype=np.float64)
        work_hsv = np.asarray(work_hsv_list, dtype=np.float64)
        work_counts = np.asarray(work_counts_list, dtype=np.int64)
        work_hex = work_hex_list
    else:
        pre_assign = np.arange(num_unique, dtype=np.int32)
        work_rgb = unique_rgb
        work_lab = lab_all
        work_hsv = hsv_all
        work_counts = counts.astype(np.int64)
        work_hex = unique_hex

    m = len(work_rgb)
    if m <= 1:
        return work_rgb[pre_assign]

    dist_mat = _hue_protected_distance_matrix(work_lab, work_hsv)
    link_mat = dist_mat.copy()
    np.fill_diagonal(link_mat, np.inf)

    # Active cluster tracking
    active = np.ones(m, dtype=bool)
    members: list[list[int]] = [[i] for i in range(m)]
    c_counts = work_counts.astype(np.float64).copy()
    c_hex = list(work_hex)
    active_count = m

    def _pick_best_pair(score_mat: np.ndarray) -> tuple[int, int, float]:
        flat_min = float(np.min(score_mat))
        cand_rows, cand_cols = np.where((score_mat <= flat_min + 1e-12) & (np.arange(m)[:, None] < np.arange(m)[None, :]))
        best_a = int(cand_rows[0])
        best_b = int(cand_cols[0])
        best_val = float(score_mat[best_a, best_b])
        best_key = (c_hex[best_a], c_hex[best_b])
        for ra, cb in zip(cand_rows[1:], cand_cols[1:]):
            ia, ib = int(ra), int(cb)
            val = float(score_mat[ia, ib])
            key = (c_hex[ia], c_hex[ib])
            if val < best_val - 1e-12 or (abs(val - best_val) <= 1e-12 and key < best_key):
                best_a, best_b, best_val, best_key = ia, ib, val, key
        return best_a, best_b, best_val

    def _merge(a: int, b: int) -> None:
        nonlocal active_count
        # Exact complete-linkage update
        merged_row = np.maximum(link_mat[a], link_mat[b])
        link_mat[a] = merged_row
        link_mat[:, a] = merged_row
        link_mat[a, a] = np.inf
        link_mat[b, :] = np.inf
        link_mat[:, b] = np.inf
        active[b] = False
        members[a].extend(members[b])
        members[b] = []
        c_counts[a] += c_counts[b]
        c_counts[b] = 0.0
        if c_hex[b] < c_hex[a]:
            c_hex[a] = c_hex[b]
        active_count -= 1

    # Stage 1: Merge subtle shading within color_tolerance (complete linkage)
    if color_tolerance > 0.0:
        while active_count > 1:
            min_d = float(np.min(link_mat))
            if min_d > color_tolerance:
                break
            a, b, _ = _pick_best_pair(link_mat)
            _merge(a, b)

    # Stage 2: Consolidate down to max_colors protecting rare distinct accents
    target_k = int(max_colors) if (max_colors is not None and int(max_colors) > 0) else 0
    if target_k > 0 and active_count > target_k:
        while active_count > target_k:
            w_pow = np.power(np.maximum(c_counts, 1.0), 0.12)
            min_n = np.minimum(w_pow[:, None], w_pow[None, :])
            score_mat = link_mat * min_n
            a, b, _ = _pick_best_pair(score_mat)
            _merge(a, b)

    # Pick pixel-weighted medoid RGB representative for each surviving cluster
    mapped_work = np.empty_like(work_rgb)
    for c_idx in range(m):
        if not active[c_idx]:
            continue
        mem = members[c_idx]
        if len(mem) == 1:
            mapped_work[mem[0]] = work_rgb[mem[0]]
            continue
        mem_arr = np.asarray(mem, dtype=np.int32)
        sub_d = dist_mat[np.ix_(mem_arr, mem_arr)]
        sub_w = work_counts[mem_arr].astype(np.float64)
        costs = sub_d @ sub_w
        best_pos = 0
        best_cost = float(costs[0])
        best_cnt = int(work_counts[mem[0]])
        best_hx = work_hex[mem[0]]
        for pos in range(1, len(mem)):
            cost = float(costs[pos])
            cnt = int(work_counts[mem[pos]])
            hx = work_hex[mem[pos]]
            if cost < best_cost - 1e-12 or (
                abs(cost - best_cost) <= 1e-12 and (cnt > best_cnt or (cnt == best_cnt and hx < best_hx))
            ):
                best_pos, best_cost, best_cnt, best_hx = pos, cost, cnt, hx
        rep_rgb = work_rgb[mem[best_pos]]
        for idx in mem:
            mapped_work[idx] = rep_rgb

    return mapped_work[pre_assign]


def quantize_skin_palette(
    rgba: np.ndarray,
    max_colors: int | None = 12,
    custom_merges: dict[str, str] | None = None,
    color_tolerance: float = 0.0,
    uv_only: bool = False,
    slim_arms: bool = False,
) -> dict[str, Any]:
    """Quantize opaque skin pixels using hue-protected complete-linkage clustering.

    When ``max_colors`` is ``None`` or ``<= 0`` and ``color_tolerance <= 0``,
    preserves exact unique colors without clustering.
    """
    arr = np.array(rgba, dtype=np.uint8, copy=True)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected RGBA array of shape (H, W, 4), got {arr.shape}.")

    opaque_mask = arr[:, :, 3] >= 128
    # Clean transparent pixels
    arr[~opaque_mask] = 0
    arr[opaque_mask, 3] = 255

    if not np.any(opaque_mask):
        return {"rgba": arr, "palette": []}

    tol = max(0.0, float(color_tolerance))
    eff_max = None if (max_colors is None or int(max_colors) <= 0) else int(max_colors)
    do_cluster = (eff_max is not None) or (tol > 0.0)

    if not do_cluster:
        out_all = arr[opaque_mask, :3].copy()
    else:
        use_uv_mask = False
        uv_opaque_mask = opaque_mask
        if uv_only and arr.shape[:2] == (64, 64):
            uv_mask = _build_active_uv_mask(slim_arms=slim_arms)
            cand = opaque_mask & uv_mask
            if np.any(cand):
                uv_opaque_mask = cand
                use_uv_mask = True

        rgb_fit = arr[uv_opaque_mask, :3]
        unique_rgb, inverse_idx, counts = np.unique(rgb_fit, axis=0, return_inverse=True, return_counts=True)
        unique_hex = [_rgb_to_hex(r, g, b) for r, g, b in unique_rgb]

        mapped_rgb = _cluster_colors_perceptual(
            unique_rgb,
            counts,
            unique_hex,
            max_colors=eff_max,
            color_tolerance=tol,
        )
        arr[uv_opaque_mask, :3] = mapped_rgb[inverse_idx]

        # Map any opaque non-UV pixels to the nearest final cluster representative
        if use_uv_mask:
            non_uv_mask = opaque_mask & ~uv_opaque_mask
            if np.any(non_uv_mask):
                reps_rgb = np.unique(mapped_rgb, axis=0)
                reps_lab = _rgb_array_to_lab(reps_rgb)
                reps_hsv = _rgb_array_to_hsv(reps_rgb)
                non_uv_rgb = arr[non_uv_mask, :3]
                non_u_rgb, non_inv = np.unique(non_uv_rgb, axis=0, return_inverse=True)
                non_lab = _rgb_array_to_lab(non_u_rgb)
                non_hsv = _rgb_array_to_hsv(non_u_rgb)
                dists = _hue_protected_distance_cross(non_lab, non_hsv, reps_lab, reps_hsv)
                nearest = np.argmin(dists, axis=1)
                arr[non_uv_mask, :3] = reps_rgb[nearest][non_inv]

        out_all = arr[opaque_mask, :3].copy()

    merge_map = _resolve_merge_map(custom_merges)
    if merge_map:
        for i in range(len(out_all)):
            hx = _rgb_to_hex(out_all[i, 0], out_all[i, 1], out_all[i, 2])
            if hx in merge_map:
                out_all[i] = _hex_to_rgb(merge_map[hx])
        arr[opaque_mask, :3] = out_all

    # Build final palette summary
    final_unique, final_counts = np.unique(arr[opaque_mask, :3], axis=0, return_counts=True)
    palette: list[dict[str, Any]] = []
    for rgb_val, cnt in zip(final_unique, final_counts):
        hx = _rgb_to_hex(rgb_val[0], rgb_val[1], rgb_val[2])
        palette.append(
            {
                "color": hx,
                "color_name": _color_name_from_hex(hx),
                "pixel_count": int(cnt),
            }
        )
    palette.sort(key=lambda item: (-item["pixel_count"], item["color"]))
    return {"rgba": arr, "palette": palette}


# ---------------------------------------------------------------------------
# 3. Exact Minecraft UV voxelizer with solid 2nd-layer relief
# ---------------------------------------------------------------------------

# Face priority when edges/corners of a box are shared by multiple UV faces
_FACE_PRIORITY: dict[str, int] = {
    "front": 6,
    "back": 5,
    "right": 4,
    "left": 3,
    "top": 2,
    "bottom": 1,
}

_FACE_NORMALS: dict[str, tuple[int, int, int]] = {
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
    "front": (0, -1, 0),
    "back": (0, 1, 0),
    "right": (-1, 0, 0),
    "left": (1, 0, 0),
}


def _face_voxel_and_uv(
    face: str,
    x0: int,
    y0: int,
    z0: int,
    w: int,
    d: int,
    h: int,
    ox: int,
    oy: int,
) -> list[tuple[tuple[int, int, int], int, int]]:
    """Return list of ``((vx, vy, vz), px, py)`` for one face of a box."""
    samples: list[tuple[tuple[int, int, int], int, int]] = []
    if face == "top":
        ux, uy = ox + d, oy
        for u in range(w):
            for v in range(d):
                samples.append(((x0 + u, y0 + d - 1 - v, z0 + h - 1), ux + u, uy + v))
    elif face == "bottom":
        ux, uy = ox + d + w, oy
        for u in range(w):
            for v in range(d):
                samples.append(((x0 + u, y0 + d - 1 - v, z0), ux + u, uy + v))
    elif face == "front":
        ux, uy = ox + d, oy + d
        for u in range(w):
            for v in range(h):
                samples.append(((x0 + u, y0, z0 + h - 1 - v), ux + u, uy + v))
    elif face == "back":
        ux, uy = ox + 2 * d + w, oy + d
        for u in range(w):
            for v in range(h):
                samples.append(((x0 + w - 1 - u, y0 + d - 1, z0 + h - 1 - v), ux + u, uy + v))
    elif face == "right":
        # Character's right = -X face
        ux, uy = ox, oy + d
        for u in range(d):
            for v in range(h):
                samples.append(((x0, y0 + d - 1 - u, z0 + h - 1 - v), ux + u, uy + v))
    elif face == "left":
        # Character's left = +X face
        ux, uy = ox + d + w, oy + d
        for u in range(d):
            for v in range(h):
                samples.append(((x0 + w - 1, y0 + u, z0 + h - 1 - v), ux + u, uy + v))
    return samples


def _part_specs(slim_arms: bool) -> list[dict[str, Any]]:
    """Return exact Minecraft Z-up voxel box definitions and UV origins."""
    w_arm = 3 if slim_arms else 4
    return [
        {
            "name": "Right_Leg",
            "x0": -4,
            "y0": -2,
            "z0": 0,
            "w": 4,
            "d": 4,
            "h": 12,
            "base_uv": (0, 16),
            "outer_uv": (0, 32),
            # Skip inner face (touches Left_Leg), top (hip joint), bottom (flat sole on Z=0)
            "skip_outer_faces": {"left", "top", "bottom"},
        },
        {
            "name": "Left_Leg",
            "x0": 0,
            "y0": -2,
            "z0": 0,
            "w": 4,
            "d": 4,
            "h": 12,
            "base_uv": (16, 48),
            "outer_uv": (0, 48),
            "skip_outer_faces": {"right", "top", "bottom"},
        },
        {
            "name": "Torso",
            "x0": -4,
            "y0": -2,
            "z0": 12,
            "w": 8,
            "d": 4,
            "h": 12,
            "base_uv": (16, 16),
            "outer_uv": (16, 32),
            # Skip top (neck), bottom (hips), left/right (shoulders)
            "skip_outer_faces": {"top", "bottom", "left", "right"},
        },
        {
            "name": "Right_Arm",
            "x0": -4 - w_arm,
            "y0": -2,
            "z0": 12,
            "w": w_arm,
            "d": 4,
            "h": 12,
            "base_uv": (40, 16),
            "outer_uv": (40, 32),
            # Skip inner face (touches Torso right shoulder)
            "skip_outer_faces": {"left"},
        },
        {
            "name": "Left_Arm",
            "x0": 4,
            "y0": -2,
            "z0": 12,
            "w": w_arm,
            "d": 4,
            "h": 12,
            "base_uv": (32, 48),
            "outer_uv": (48, 48),
            # Skip inner face (touches Torso left shoulder)
            "skip_outer_faces": {"right"},
        },
        {
            "name": "Head",
            "x0": -4,
            "y0": -4,
            "z0": 24,
            "w": 8,
            "d": 8,
            "h": 8,
            "base_uv": (0, 0),
            "outer_uv": (32, 0),
            # Skip bottom (neck joint)
            "skip_outer_faces": {"bottom"},
        },
    ]


def voxelize_minecraft_character(
    rgba: np.ndarray,
    slim_arms: bool = False,
    include_outer_layer: bool = True,
) -> dict[str, Any]:
    """Convert a 64x64 Minecraft skin RGBA array into solid Z-up voxel grids.

    Coordinate frame:
    - ``Z = 0`` at soles of feet, ``+Z`` up (top of head at ``Z = 32``)
    - ``-Y`` = character front direction, ``+Y`` = back
    - ``+X`` = character's left (viewer's right), ``-X`` = character's right
    """
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.shape != (64, 64, 4):
        raise ValueError(f"Expected 64x64 RGBA array, got {arr.shape}.")

    # Global fallback dominant color in case a part has a completely empty base layer
    opaque_global = arr[:, :, 3] >= 128
    if np.any(opaque_global):
        ug, cg = np.unique(arr[opaque_global, :3], axis=0, return_counts=True)
        g_best = ug[int(np.argmax(cg))]
        global_fallback = _rgb_to_hex(g_best[0], g_best[1], g_best[2])
    else:
        global_fallback = "#B8C0CC"

    specs = _part_specs(slim_arms)
    parts_voxels: dict[str, dict[tuple[int, int, int], str]] = {}
    all_base_coords: set[tuple[int, int, int]] = set()
    outer_candidates: dict[str, dict[tuple[int, int, int], str]] = {}

    for spec in specs:
        name = spec["name"]
        x0, y0, z0 = spec["x0"], spec["y0"], spec["z0"]
        w, d, h = spec["w"], spec["d"], spec["h"]
        bx, by = spec["base_uv"]
        ox, oy = spec["outer_uv"]
        skip_outer: set[str] = spec["skip_outer_faces"]

        # Track surface color and priority per base voxel
        surface_colors: dict[tuple[int, int, int], tuple[int, str]] = {}
        color_counts: dict[str, int] = {}

        for face in ("top", "bottom", "front", "back", "right", "left"):
            prio = _FACE_PRIORITY[face]
            for coord, px, py in _face_voxel_and_uv(face, x0, y0, z0, w, d, h, bx, by):
                if 0 <= px < 64 and 0 <= py < 64 and int(arr[py, px, 3]) >= 128:
                    hx = _rgb_to_hex(arr[py, px, 0], arr[py, px, 1], arr[py, px, 2])
                    color_counts[hx] = color_counts.get(hx, 0) + 1
                    prev = surface_colors.get(coord)
                    if prev is None or prio > prev[0]:
                        surface_colors[coord] = (prio, hx)

        if color_counts:
            dominant = max(color_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            dominant = global_fallback

        # Compute Z-slice local dominant base colors from surface voxels so
        # multi-tone limbs (e.g. shirt/belt or pants/shoes) fill each slice locally.
        slice_counts: dict[int, dict[str, int]] = {z: {} for z in range(z0, z0 + h)}
        for (_, _, cz), (_, hx) in surface_colors.items():
            sc_map = slice_counts.get(cz)
            if sc_map is not None:
                sc_map[hx] = sc_map.get(hx, 0) + 1

        slice_dominant: dict[int, str] = {}
        non_empty_slices = [z for z in range(z0, z0 + h) if slice_counts[z]]
        for z in range(z0, z0 + h):
            sc_map = slice_counts[z]
            if sc_map:
                slice_dominant[z] = max(sc_map.items(), key=lambda kv: (kv[1], kv[0]))[0]
            elif non_empty_slices:
                z_near = min(non_empty_slices, key=lambda zn: (abs(zn - z), zn))
                near_map = slice_counts[z_near]
                slice_dominant[z] = max(near_map.items(), key=lambda kv: (kv[1], kv[0]))[0]
            else:
                slice_dominant[z] = dominant

        # Fill entire solid box (surface + Z-slice local interior core)
        part_grid: dict[tuple[int, int, int], str] = {}
        for x in range(x0, x0 + w):
            for y in range(y0, y0 + d):
                for z in range(z0, z0 + h):
                    coord = (x, y, z)
                    sc = surface_colors.get(coord)
                    part_grid[coord] = sc[1] if sc is not None else slice_dominant[z]
                    all_base_coords.add(coord)

        # Build 2nd-layer solid printable relief
        part_outer: dict[tuple[int, int, int], str] = {}
        if include_outer_layer:
            # Map (face, base_coord) -> hex for bevel filling
            face_outer: dict[str, dict[tuple[int, int, int], str]] = {}
            for face in ("top", "bottom", "front", "back", "right", "left"):
                if face in skip_outer:
                    continue
                nx, ny, nz = _FACE_NORMALS[face]
                fmap: dict[tuple[int, int, int], str] = {}
                for (cx, cy, cz), px, py in _face_voxel_and_uv(face, x0, y0, z0, w, d, h, ox, oy):
                    if 0 <= px < 64 and 0 <= py < 64 and int(arr[py, px, 3]) >= 128:
                        hx = _rgb_to_hex(arr[py, px, 0], arr[py, px, 1], arr[py, px, 2])
                        fmap[(cx, cy, cz)] = hx
                        part_outer[(cx + nx, cy + ny, cz + nz)] = hx
                face_outer[face] = fmap

            # Fill edge bevels where two orthogonal adjacent 2nd-layer pixels meet
            active_faces = sorted(face_outer.keys(), key=lambda f: _FACE_PRIORITY[f], reverse=True)
            edge_bevels: dict[tuple[int, int, int], tuple[int, str]] = {}
            for i in range(len(active_faces)):
                fa = active_faces[i]
                na = _FACE_NORMALS[fa]
                map_a = face_outer[fa]
                for j in range(i + 1, len(active_faces)):
                    fb = active_faces[j]
                    nb = _FACE_NORMALS[fb]
                    # Only orthogonal pairs
                    if na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] != 0:
                        continue
                    map_b = face_outer[fb]
                    prio_a = _FACE_PRIORITY[fa]
                    for base_coord, col_a in map_a.items():
                        if base_coord in map_b:
                            bx_c = base_coord[0] + na[0] + nb[0]
                            by_c = base_coord[1] + na[1] + nb[1]
                            bz_c = base_coord[2] + na[2] + nb[2]
                            bcoord = (bx_c, by_c, bz_c)
                            if bcoord not in part_grid:
                                prev = edge_bevels.get(bcoord)
                                if prev is None or prio_a > prev[0]:
                                    edge_bevels[bcoord] = (prio_a, col_a)

            for bcoord, (_, bcol) in edge_bevels.items():
                part_outer[bcoord] = bcol

            # Fill 3-way outer corners when all 3 orthogonal faces exist at a box corner
            for fa_idx in range(len(active_faces)):
                fa = active_faces[fa_idx]
                na = _FACE_NORMALS[fa]
                map_a = face_outer[fa]
                for fb_idx in range(fa_idx + 1, len(active_faces)):
                    fb = active_faces[fb_idx]
                    nb = _FACE_NORMALS[fb]
                    if na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] != 0:
                        continue
                    map_b = face_outer[fb]
                    for fc_idx in range(fb_idx + 1, len(active_faces)):
                        fc = active_faces[fc_idx]
                        nc = _FACE_NORMALS[fc]
                        if (
                            na[0] * nc[0] + na[1] * nc[1] + na[2] * nc[2] != 0
                            or nb[0] * nc[0] + nb[1] * nc[1] + nb[2] * nc[2] != 0
                        ):
                            continue
                        map_c = face_outer[fc]
                        for base_coord, col_a in map_a.items():
                            if base_coord in map_b and base_coord in map_c:
                                ccoord = (
                                    base_coord[0] + na[0] + nb[0] + nc[0],
                                    base_coord[1] + na[1] + nb[1] + nc[1],
                                    base_coord[2] + na[2] + nb[2] + nc[2],
                                )
                                if ccoord not in part_grid and ccoord not in part_outer:
                                    part_outer[ccoord] = col_a

            # Flush-paint Head's overhanging bottom voxels from the 2nd-layer bottom UV
            # when all other non-bottom exposed faces are covered by part_outer (keeps
            # z = 24 flat with zero torso collision and zero print overhang).
            if name == "Head" and "bottom" in skip_outer:
                non_bottom_dirs = (
                    (0, -1, 0),
                    (0, 1, 0),
                    (-1, 0, 0),
                    (1, 0, 0),
                    (0, 0, 1),
                )
                for (cx, cy, cz), px, py in _face_voxel_and_uv("bottom", x0, y0, z0, w, d, h, ox, oy):
                    if 0 <= px < 64 and 0 <= py < 64 and int(arr[py, px, 3]) >= 128:
                        hx = _rgb_to_hex(arr[py, px, 0], arr[py, px, 1], arr[py, px, 2])
                        all_other_covered = all(
                            ((cx + nx, cy + ny, cz + nz) in part_grid)
                            or ((cx + nx, cy + ny, cz + nz) in part_outer)
                            for nx, ny, nz in non_bottom_dirs
                        )
                        if all_other_covered and (cx, cy, cz) in part_grid:
                            part_grid[(cx, cy, cz)] = hx

        parts_voxels[name] = part_grid
        outer_candidates[name] = part_outer

    # Merge outer layer into each part without clipping into another part's base box
    merged_voxels: dict[tuple[int, int, int], str] = {}
    for spec in specs:
        name = spec["name"]
        part_grid = parts_voxels[name]
        for coord, col in part_grid.items():
            merged_voxels[coord] = col

    if include_outer_layer:
        for spec in specs:
            name = spec["name"]
            part_grid = parts_voxels[name]
            for coord, col in outer_candidates[name].items():
                if coord in all_base_coords:
                    continue
                part_grid[coord] = col
                if coord not in merged_voxels:
                    merged_voxels[coord] = col

    return {
        "parts_voxels": parts_voxels,
        "merged_voxels": merged_voxels,
        "slim_arms": bool(slim_arms),
    }


# ---------------------------------------------------------------------------
# 4. Built-in procedural 64x64 preset skins (pure Python / Pillow)
# ---------------------------------------------------------------------------

def _fill_rect(img: Image.Image, x: int, y: int, w: int, h: int, color: tuple[int, int, int, int]) -> None:
    if w <= 0 or h <= 0:
        return
    draw = ImageDraw.Draw(img)
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=color)


def _fill_box_uv(
    img: Image.Image,
    ox: int,
    oy: int,
    w: int,
    d: int,
    h: int,
    color: tuple[int, int, int, int],
) -> None:
    """Fill all 6 faces of a Minecraft UV box."""
    # Top & Bottom
    _fill_rect(img, ox + d, oy, w, d, color)
    _fill_rect(img, ox + d + w, oy, w, d, color)
    # Right, Front, Left, Back
    _fill_rect(img, ox, oy + d, 2 * (w + d), h, color)


def _rgba(hx: str, alpha: int = 255) -> tuple[int, int, int, int]:
    r, g, b = _hex_to_rgb(hx)
    return (r, g, b, alpha)


def _make_classic_adventurer_png() -> bytes:
    """Steve-style 4px classic adventurer with 2nd-layer hair, bangs, belt & cuffs."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    px = img.load()

    skin = _rgba("#D9A066")
    hair = _rgba("#4A2E19")
    shirt = _rgba("#00A8AF")
    pants = _rgba("#3B3588")
    shoes = _rgba("#5A5D66")
    white = _rgba("#F2F4F8")

    # Head base (0,0) 8x8x8
    _fill_box_uv(img, 0, 0, 8, 8, 8, skin)
    _fill_rect(img, 8, 0, 8, 8, hair)  # Top
    _fill_rect(img, 0, 8, 8, 5, hair)  # Right hair
    _fill_rect(img, 0, 8, 8, 3, hair)
    _fill_rect(img, 16, 8, 8, 5, hair)  # Left hair
    _fill_rect(img, 24, 8, 8, 7, hair)  # Back hair
    _fill_rect(img, 8, 8, 8, 2, hair)  # Front hairline
    px[8, 10] = hair
    px[15, 10] = hair
    # Eyes & mouth on front (8..15, 8..15)
    px[9, 12] = white
    px[10, 12] = hair
    px[13, 12] = hair
    px[14, 12] = white
    # Eyebrows & mouth
    px[9, 11] = hair
    px[10, 11] = hair
    px[13, 11] = hair
    px[14, 11] = hair
    _fill_rect(img, 10, 14, 4, 1, hair)

    # Head 2nd layer (32,0): textured hair bangs & back tuft
    _fill_rect(img, 40, 0, 8, 8, hair)  # Hat top hair
    _fill_rect(img, 40, 8, 8, 2, hair)  # Bangs
    px[41, 10] = hair
    px[46, 10] = hair
    _fill_rect(img, 32, 8, 8, 3, hair)  # Right side hair
    _fill_rect(img, 48, 8, 8, 3, hair)  # Left side hair
    _fill_rect(img, 56, 8, 8, 6, hair)  # Back hair

    # Torso base (16,16) 8x4x12
    _fill_box_uv(img, 16, 16, 8, 4, 12, shirt)
    _fill_rect(img, 22, 20, 4, 2, skin)  # V-neck
    _fill_rect(img, 20, 30, 8, 2, pants)  # Belt/waist transition
    _fill_rect(img, 28, 30, 8, 2, pants)
    _fill_rect(img, 23, 30, 2, 1, shoes)  # Belt buckle
    # Torso 2nd layer (16,32): raised belt & collar trim
    _fill_rect(img, 20, 45, 8, 2, hair)
    _fill_rect(img, 32, 45, 8, 2, hair)
    _fill_rect(img, 23, 45, 2, 2, white)  # Buckle highlight

    # Right Arm (40,16) 4x4x12 & Left Arm (32,48) 4x4x12
    for ax, ay, oax, oay in [(40, 16, 40, 32), (32, 48, 48, 48)]:
        _fill_box_uv(img, ax, ay, 4, 4, 12, skin)
        _fill_rect(img, ax + 4, ay, 4, 4, shirt)  # Top shoulder
        _fill_rect(img, ax, ay + 4, 16, 4, shirt)  # Sleeve upper
        # 2nd-layer sleeve cuff
        _fill_rect(img, oax, oay + 7, 16, 1, white)

    # Right Leg (0,16) 4x4x12 & Left Leg (16,48) 4x4x12
    for lx, ly, olx, oly in [(0, 16, 0, 32), (16, 48, 0, 48)]:
        _fill_box_uv(img, lx, ly, 4, 4, 12, pants)
        _fill_rect(img, lx, ly + 13, 16, 3, shoes)  # Shoes
        _fill_rect(img, lx + 8, ly, 4, 4, shoes)  # Soles
        # 2nd-layer boot cuff
        _fill_rect(img, olx, oly + 12, 16, 1, shoes)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_slim_explorer_png() -> bytes:
    """Alex-style 3px slim explorer with ginger ponytail, green tunic & goggles."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    px = img.load()

    skin = _rgba("#E6B38A")
    hair = _rgba("#D96B27")
    tunic = _rgba("#3D8B40")
    brown = _rgba("#5C3D2E")
    tan = _rgba("#C7A97B")
    gold = _rgba("#EAB308")

    # Head base (0,0) 8x8x8
    _fill_box_uv(img, 0, 0, 8, 8, 8, skin)
    _fill_rect(img, 8, 0, 8, 8, hair)
    _fill_rect(img, 0, 8, 8, 4, hair)
    _fill_rect(img, 16, 8, 8, 4, hair)
    _fill_rect(img, 24, 8, 8, 8, hair)
    _fill_rect(img, 8, 8, 8, 2, hair)
    px[8, 10] = hair
    px[15, 10] = hair
    px[14, 11] = hair
    # Eyes (green explorer eyes) & smile
    px[9, 12] = brown
    px[10, 12] = tunic
    px[13, 12] = tunic
    px[14, 12] = brown
    _fill_rect(img, 11, 14, 2, 1, brown)

    # Head 2nd layer (32,0): brass goggles & side hair
    _fill_rect(img, 32, 9, 24, 1, brown)  # Goggle strap sides & front
    _fill_rect(img, 56, 9, 8, 1, brown)  # Strap back
    _fill_rect(img, 41, 8, 3, 3, gold)  # Left lens frame
    _fill_rect(img, 44, 8, 3, 3, gold)  # Right lens frame
    px[42, 9] = tan
    px[45, 9] = tan
    _fill_rect(img, 40, 0, 8, 8, brown)  # Explorer cap top
    _fill_rect(img, 58, 11, 4, 5, hair)  # Ponytail back

    # Torso base (16,16) 8x4x12
    _fill_box_uv(img, 16, 16, 8, 4, 12, tunic)
    _fill_rect(img, 22, 20, 4, 2, skin)
    _fill_rect(img, 20, 29, 8, 1, brown)
    _fill_rect(img, 23, 29, 2, 1, gold)  # Belt buckle
    # Diagonal satchel strap
    for i in range(6):
        px[20 + i, 20 + i] = brown
        px[32 + (5 - i), 20 + i] = brown
    # Torso 2nd layer (16,32): tunic hem & pouch
    _fill_rect(img, 20, 44, 8, 2, brown)
    _fill_rect(img, 32, 36, 4, 5, brown)  # Back pack

    # Slim 3px Arms: Right (40,16), Left (32,48)
    for ax, ay, oax, oay in [(40, 16, 40, 32), (32, 48, 48, 48)]:
        # Note: leave cols 54..55 (and 46..47 on left arm) transparent for Alex slim detection!
        _fill_rect(img, ax + 4, ay, 3, 4, tunic)  # Top (W=3, D=4)
        _fill_rect(img, ax + 7, ay, 3, 4, skin)  # Bottom (W=3, D=4)
        # Right (4x12), Front (3x12), Left (4x12), Back (3x12) -> total width 14
        _fill_rect(img, ax, ay + 4, 14, 12, skin)
        _fill_rect(img, ax, ay + 4, 14, 5, tunic)  # Upper sleeve
        _fill_rect(img, oax, oay + 8, 14, 1, gold)  # Outer cuff trim

    # Legs (4x4x12)
    for lx, ly, olx, oly in [(0, 16, 0, 32), (16, 48, 0, 48)]:
        _fill_box_uv(img, lx, ly, 4, 4, 12, tan)
        _fill_rect(img, lx, ly + 11, 16, 5, brown)  # Tall boots
        _fill_rect(img, lx + 8, ly, 4, 4, brown)
        _fill_rect(img, olx, oly + 11, 16, 1, gold)  # Boot buckle band

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_royal_knight_png() -> bytes:
    """Steel silver knight with gold trim, royal blue cape/tunic & crimson plume."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    px = img.load()

    steel = _rgba("#B8C0CC")
    iron = _rgba("#4B5563")
    gold = _rgba("#E5B526")
    blue = _rgba("#1D4ED8")
    crimson = _rgba("#DC2626")

    # Head base (0,0) 8x8x8
    _fill_box_uv(img, 0, 0, 8, 8, 8, steel)
    _fill_rect(img, 9, 11, 6, 2, iron)  # Visor slit
    _fill_rect(img, 11, 10, 2, 5, gold)  # Cross noseguard
    _fill_rect(img, 8, 14, 8, 1, iron)
    _fill_rect(img, 10, 13, 4, 1, iron)
    # Gold helmet crest on top
    _fill_rect(img, 11, 0, 2, 8, gold)

    # Head 2nd layer (32,0): visor rim & crimson plume
    _fill_rect(img, 40, 8, 8, 2, gold)  # Brow trim
    _fill_rect(img, 32, 8, 8, 2, iron)
    _fill_rect(img, 48, 8, 8, 2, iron)
    _fill_rect(img, 43, 0, 2, 8, crimson)  # Top plume stripe
    _fill_rect(img, 59, 8, 2, 6, crimson)  # Back plume tail

    # Torso base (16,16) 8x4x12
    _fill_box_uv(img, 16, 16, 8, 4, 12, blue)
    _fill_rect(img, 20, 20, 8, 6, steel)  # Breastplate
    _fill_rect(img, 23, 21, 2, 6, gold)  # Royal crest vertical
    _fill_rect(img, 22, 22, 4, 2, gold)  # Royal crest horizontal
    _fill_rect(img, 20, 28, 8, 2, iron)  # Belt
    _fill_rect(img, 23, 28, 2, 2, gold)
    # Cape on back (32..39, 20..31)
    _fill_rect(img, 32, 20, 8, 12, blue)
    _fill_rect(img, 32, 30, 8, 2, gold)
    # Torso 2nd layer (16,32): raised gold cape collar & front tabard trim
    _fill_rect(img, 32, 36, 8, 10, crimson)
    _fill_rect(img, 20, 44, 8, 1, gold)

    # Arms (4x4x12) with 2nd-layer pauldrons
    for ax, ay, oax, oay in [(40, 16, 40, 32), (32, 48, 48, 48)]:
        _fill_box_uv(img, ax, ay, 4, 4, 12, iron)
        _fill_rect(img, ax, ay + 4, 16, 5, steel)
        _fill_rect(img, ax + 4, ay, 4, 4, steel)
        _fill_rect(img, ax, ay + 13, 16, 3, steel)  # Gauntlets
        # 2nd-layer pauldrons
        _fill_rect(img, oax + 4, oay, 4, 4, gold)
        _fill_rect(img, oax, oay + 4, 16, 3, gold)

    # Legs (4x4x12)
    for lx, ly, olx, oly in [(0, 16, 0, 32), (16, 48, 0, 48)]:
        _fill_box_uv(img, lx, ly, 4, 4, 12, iron)
        _fill_rect(img, lx, ly + 8, 16, 6, steel)  # Greaves
        _fill_rect(img, lx, ly + 14, 16, 2, gold)  # Sabaton trim
        _fill_rect(img, lx + 8, ly, 4, 4, iron)
        # 2nd-layer knee guard
        _fill_rect(img, olx + 4, oly + 9, 4, 2, gold)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_creeper_hoodie_png() -> bytes:
    """Charcoal hoodie with neon green creeper face graphic & raised hood relief."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    px = img.load()

    charcoal = _rgba("#262A33")
    neon = _rgba("#22C55E")
    deep = _rgba("#15803D")
    skin = _rgba("#E0AC7E")
    gray = _rgba("#CBD5E1")

    # Head base (0,0) 8x8x8
    _fill_box_uv(img, 0, 0, 8, 8, 8, skin)
    _fill_rect(img, 8, 0, 8, 8, charcoal)  # Hood top
    _fill_rect(img, 0, 8, 8, 8, charcoal)  # Right hood
    _fill_rect(img, 16, 8, 8, 8, charcoal)  # Left hood
    _fill_rect(img, 24, 8, 8, 8, charcoal)  # Back hood
    _fill_rect(img, 8, 8, 8, 2, charcoal)  # Top brow of hood
    # Eyes
    px[9, 12] = gray
    px[10, 12] = charcoal
    px[13, 12] = charcoal
    px[14, 12] = gray
    px[10, 14] = deep
    px[13, 14] = deep
    _fill_rect(img, 11, 14, 2, 1, charcoal)

    # Head 2nd layer (32,0): raised neon green hood rim & creeper top accent
    _fill_rect(img, 40, 0, 8, 8, deep)
    _fill_rect(img, 40, 8, 8, 1, neon)
    _fill_rect(img, 40, 9, 1, 7, neon)
    _fill_rect(img, 47, 9, 1, 7, neon)
    _fill_rect(img, 32, 8, 8, 2, neon)
    _fill_rect(img, 48, 8, 8, 2, neon)
    _fill_rect(img, 56, 8, 8, 2, neon)

    # Torso base (16,16) 8x4x12
    _fill_box_uv(img, 16, 16, 8, 4, 12, charcoal)
    # Drawstrings
    _fill_rect(img, 22, 20, 1, 4, neon)
    _fill_rect(img, 25, 20, 1, 4, neon)
    # Creeper face on front (20..27, 20..31) & back (32..39, 20..31)
    for fx in (20, 32):
        _fill_rect(img, fx + 1, 21, 2, 2, neon)
        _fill_rect(img, fx + 5, 21, 2, 2, neon)
        _fill_rect(img, fx + 3, 23, 2, 2, neon)
        _fill_rect(img, fx + 2, 24, 4, 3, neon)
        _fill_rect(img, fx + 2, 26, 1, 2, neon)
        _fill_rect(img, fx + 5, 26, 1, 2, neon)
    _fill_rect(img, 20, 30, 8, 2, deep)
    # Torso 2nd layer (16,32): raised front kangaroo pocket
    _fill_rect(img, 21, 44, 6, 3, deep)
    _fill_rect(img, 21, 43, 6, 1, neon)

    # Arms (4x4x12)
    for ax, ay, oax, oay in [(40, 16, 40, 32), (32, 48, 48, 48)]:
        _fill_box_uv(img, ax, ay, 4, 4, 12, charcoal)
        _fill_rect(img, ax, ay + 12, 16, 2, neon)  # Neon cuffs
        _fill_rect(img, ax, ay + 14, 16, 2, skin)  # Hands
        _fill_rect(img, oax, oay + 12, 16, 2, deep)  # Outer cuff band

    # Legs (4x4x12)
    for lx, ly, olx, oly in [(0, 16, 0, 32), (16, 48, 0, 48)]:
        _fill_box_uv(img, lx, ly, 4, 4, 12, charcoal)
        _fill_rect(img, lx, ly + 13, 16, 3, gray)  # Sneakers
        _fill_rect(img, lx + 4, ly + 14, 4, 1, neon)  # Neon stripe
        _fill_rect(img, lx + 8, ly, 4, 4, gray)
        _fill_rect(img, olx, oly + 12, 16, 1, neon)  # Ankle accent

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_cyber_bot_png() -> bytes:
    """Matte slate cyber robot with glowing cyan visor, orange joints & headphones."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    px = img.load()

    slate = _rgba("#475569")
    dark = _rgba("#1E293B")
    cyan = _rgba("#06B6D4")
    orange = _rgba("#F97316")
    silver = _rgba("#CBD5E1")

    # Head base (0,0) 8x8x8
    _fill_box_uv(img, 0, 0, 8, 8, 8, slate)
    _fill_rect(img, 9, 10, 6, 4, dark)  # Visor screen
    _fill_rect(img, 10, 11, 4, 2, cyan)  # Glowing visor eyes
    px[12, 11] = dark
    px[12, 12] = dark
    _fill_rect(img, 26, 10, 4, 4, dark)  # Back vent
    _fill_rect(img, 27, 11, 2, 1, cyan)
    _fill_rect(img, 11, 3, 2, 2, orange)  # Top sensor

    # Head 2nd layer (32,0): headphones band & ear cups
    _fill_rect(img, 40, 3, 8, 2, dark)  # Headband across top
    _fill_rect(img, 34, 10, 4, 4, dark)  # Right ear cup
    _fill_rect(img, 35, 11, 2, 2, cyan)
    _fill_rect(img, 50, 10, 4, 4, dark)  # Left ear cup
    _fill_rect(img, 51, 11, 2, 2, cyan)
    _fill_rect(img, 32, 11, 2, 2, orange)  # Ear cup bracket
    _fill_rect(img, 54, 11, 2, 2, orange)

    # Torso base (16,16) 8x4x12
    _fill_box_uv(img, 16, 16, 8, 4, 12, slate)
    _fill_rect(img, 21, 21, 6, 6, dark)  # Chest bay
    _fill_rect(img, 22, 22, 4, 4, silver)  # Core bezel
    _fill_rect(img, 23, 23, 2, 2, cyan)  # Glowing power core
    _fill_rect(img, 20, 29, 8, 2, dark)  # Waist joint
    _fill_rect(img, 23, 29, 2, 2, orange)
    _fill_rect(img, 34, 22, 4, 6, dark)  # Back battery
    _fill_rect(img, 35, 23, 2, 4, cyan)
    # Torso 2nd layer (16,32): raised core frame
    _fill_rect(img, 22, 38, 4, 1, silver)
    _fill_rect(img, 22, 41, 4, 1, silver)

    # Arms (4x4x12)
    for ax, ay, oax, oay in [(40, 16, 40, 32), (32, 48, 48, 48)]:
        _fill_box_uv(img, ax, ay, 4, 4, 12, slate)
        _fill_rect(img, ax, ay + 4, 16, 2, orange)  # Shoulder accent
        _fill_rect(img, ax, ay + 9, 16, 2, dark)  # Elbow joint
        _fill_rect(img, ax, ay + 14, 16, 2, silver)  # Claws
        # 2nd-layer wrist guards
        _fill_rect(img, oax, oay + 12, 16, 2, cyan)

    # Legs (4x4x12)
    for lx, ly, olx, oly in [(0, 16, 0, 32), (16, 48, 0, 48)]:
        _fill_box_uv(img, lx, ly, 4, 4, 12, slate)
        _fill_rect(img, lx, ly + 8, 16, 2, orange)  # Knee joint
        _fill_rect(img, lx, ly + 13, 16, 3, dark)  # Feet
        _fill_rect(img, lx + 8, ly, 4, 4, dark)
        _fill_rect(img, olx, oly + 10, 16, 2, silver)  # Shin plates

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


_PRESET_DEFINITIONS: list[dict[str, Any]] = [
    {
        "id": "classic_adventurer",
        "name": "Classic Adventurer",
        "description": "Iconic 4px classic explorer with warm skin, cyan tunic, indigo pants & 2nd-layer hair/belt relief.",
        "slim_arms": False,
        "suggested_colors": 6,
        "builder": _make_classic_adventurer_png,
    },
    {
        "id": "slim_explorer",
        "name": "Slim Explorer",
        "description": "Alex-style 3px slim arms with ginger ponytail, green tunic, brass goggles & tall boots.",
        "slim_arms": True,
        "suggested_colors": 6,
        "builder": _make_slim_explorer_png,
    },
    {
        "id": "royal_knight",
        "name": "Royal Knight",
        "description": "Steel silver armor, gold trim, royal blue cape & crimson crest plume with 2nd-layer pauldrons.",
        "slim_arms": False,
        "suggested_colors": 5,
        "builder": _make_royal_knight_png,
    },
    {
        "id": "pixel_creeper_hoodie",
        "name": "Pixel Creeper Hoodie",
        "description": "Charcoal streetwear hoodie featuring neon green creeper pixel art and raised hood rim.",
        "slim_arms": False,
        "suggested_colors": 5,
        "builder": _make_creeper_hoodie_png,
    },
    {
        "id": "cyber_bot",
        "name": "Cyber Bot",
        "description": "Matte slate mech chassis with glowing cyan visor, orange joints & 2nd-layer headphones.",
        "slim_arms": False,
        "suggested_colors": 5,
        "builder": _make_cyber_bot_png,
    },
]

_PRESET_CACHE: list[dict[str, Any]] | None = None


def get_preset_skins() -> list[dict[str, Any]]:
    """Return 5 built-in 64x64 Minecraft skin presets with base64 PNG payloads."""
    global _PRESET_CACHE
    if _PRESET_CACHE is None:
        presets: list[dict[str, Any]] = []
        for meta in _PRESET_DEFINITIONS:
            raw = meta["builder"]()
            b64 = base64.b64encode(raw).decode("ascii")
            presets.append(
                {
                    "id": meta["id"],
                    "name": meta["name"],
                    "description": meta["description"],
                    "slim_arms": meta["slim_arms"],
                    "suggested_colors": meta["suggested_colors"],
                    "data_url": f"data:image/png;base64,{b64}",
                    "png_base64": b64,
                }
            )
        _PRESET_CACHE = presets
    return [dict(p) for p in _PRESET_CACHE]


# ---------------------------------------------------------------------------
# 5. Full Minecraft -> Multi-Color Snap-Fit 3MF Project Builder
# ---------------------------------------------------------------------------

def _build_limb_explode_offset(part_name: str, base_mm: float = 14.0) -> list[float]:
    offsets = {
        "Head": [0.0, 0.0, base_mm * 1.4],
        "Torso": [0.0, 0.0, 0.0],
        "Right_Arm": [-base_mm * 1.35, 0.0, 0.0],
        "Left_Arm": [base_mm * 1.35, 0.0, 0.0],
        "Right_Leg": [-base_mm * 0.35, 0.0, -base_mm * 1.15],
        "Left_Leg": [base_mm * 0.35, 0.0, -base_mm * 1.15],
    }
    return list(offsets.get(part_name, [0.0, 0.0, 0.0]))


def _homogenize_interlimb_joint_pads(
    limb: str,
    grid: dict[tuple[int, int, int], str],
    spec: dict[str, Any],
) -> dict[tuple[int, int, int], str]:
    """Unify hidden interior 2x2xD inter-limb joint anchor columns to local base colors.

    Never touches any exterior visible face (front, back, sides, outer arm, top of
    head, or sole of foot) — only the seam-facing / interior boss voxels behind each
    inter-limb snap-fit joint.
    """
    out = dict(grid)
    x0, y0, z0 = int(spec["x0"]), int(spec["y0"]), int(spec["z0"])
    w, d, h = int(spec["w"]), int(spec["d"]), int(spec["h"])
    base_xs = range(x0, x0 + w)
    base_ys = range(y0, y0 + d)
    base_zs = range(z0, z0 + h)

    def _local_dominant(xs: Any, ys: Any, zs: Any) -> str | None:
        counts: dict[str, int] = {}
        for x in xs:
            for y in ys:
                for z in zs:
                    col = grid.get((x, y, z))
                    if col is not None:
                        counts[col] = counts.get(col, 0) + 1
        if not counts:
            for x in base_xs:
                for y in base_ys:
                    for z in base_zs:
                        col = grid.get((x, y, z))
                        if col is not None:
                            counts[col] = counts.get(col, 0) + 1
        if not counts:
            return None
        return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    def _paint_pad(pad_xs: Any, pad_ys: Any, pad_zs: Any, dom_xs: Any, dom_ys: Any, dom_zs: Any) -> None:
        dom = _local_dominant(dom_xs, dom_ys, dom_zs)
        if dom is None:
            return
        for x in pad_xs:
            for y in pad_ys:
                for z in pad_zs:
                    if (x, y, z) in out:
                        out[(x, y, z)] = dom

    if limb == "Head":
        _paint_pad((-1, 0), (-1, 0), (24, 25, 26), base_xs, base_ys, range(24, 28))
    elif limb == "Torso":
        _paint_pad((-1, 0), (-1, 0), (21, 22, 23), base_xs, base_ys, range(20, 24))
        _paint_pad((-4, -3), (-1, 0), (21, 22), range(-4, 0), base_ys, range(20, 24))
        _paint_pad((2, 3), (-1, 0), (21, 22), range(0, 4), base_ys, range(20, 24))
        _paint_pad((-3, -2), (-1, 0), (12, 13, 14), range(-4, 0), base_ys, range(12, 16))
        _paint_pad((1, 2), (-1, 0), (12, 13, 14), range(0, 4), base_ys, range(12, 16))
    elif limb == "Right_Arm":
        _paint_pad(range(max(x0 + 1, -7), -4), (-1, 0), (21, 22), base_xs, base_ys, range(20, 24))
    elif limb == "Left_Arm":
        _paint_pad(range(4, min(x0 + w - 1, 7)), (-1, 0), (21, 22), base_xs, base_ys, range(20, 24))
    elif limb == "Right_Leg":
        _paint_pad((-3, -2), (-1, 0), (9, 10, 11), base_xs, base_ys, range(8, 12))
    elif limb == "Left_Leg":
        _paint_pad((1, 2), (-1, 0), (9, 10, 11), base_xs, base_ys, range(8, 12))

    return out


def _build_articulated_extra_joints(
    part_name: str,
    voxel_size_mm: float,
    connector_type: str,
    slim_arms: bool = False,
) -> list[dict[str, Any]]:
    """Build neck, shoulder, and hip joint specs matching voxel_cad.extra_joints."""
    s = float(voxel_size_mm)
    ctype = "snap_peg" if connector_type == "auto" else connector_type
    patch = [4.0 * s, 4.0 * s]
    eff_tol_est = 0.30
    if ctype == "dovetail":
        max_r_pad = max(0.55, (s - 0.32 - eff_tol_est - 0.25) / 1.22)
    else:
        max_r_pad = max(0.55, s - 0.32 - eff_tol_est - 0.28)
    r_joint = round(min(4.8, max_r_pad, max(0.65, (0.48 if ctype == "dovetail" else 0.56) * s)), 3)
    min_w = max(0.9, 0.30 * s)
    len_std = round(max(1.2, min(10.0, 1.6 * s, 3.0 * s - min_w - 0.50)), 3)
    len_sh = round(max(1.2, min(8.0, 1.24 * s, 2.0 * s - min_w - 0.50)), 3) if slim_arms else len_std

    def _joint(name: str, role: str, axis: list[float], center_mm: list[float]) -> dict[str, Any]:
        return {
            "name": name,
            "role": role,
            "axis": axis,
            "center_mm": center_mm,
            "patch_size_mm": list(patch),
            "connector_type": ctype,
            "peg_radius_mm": r_joint,
            "peg_length_mm": len_sh if "Shoulder" in name else len_std,
        }

    if part_name == "Torso":
        return [
            _joint("Neck Joint", "male", [0.0, 0.0, 1.0], [0.0, 0.0, 24.0 * s]),
            _joint("Right Shoulder Joint", "male", [-1.0, 0.0, 0.0], [-4.0 * s, 0.0, 22.0 * s]),
            _joint("Left Shoulder Joint", "male", [1.0, 0.0, 0.0], [4.0 * s, 0.0, 22.0 * s]),
            _joint("Right Hip Joint", "male", [0.0, 0.0, -1.0], [-2.0 * s, 0.0, 12.0 * s]),
            _joint("Left Hip Joint", "male", [0.0, 0.0, -1.0], [2.0 * s, 0.0, 12.0 * s]),
        ]
    if part_name == "Head":
        return [_joint("Neck Socket", "female", [0.0, 0.0, -1.0], [0.0, 0.0, 24.0 * s])]
    if part_name == "Right_Arm":
        return [_joint("Right Shoulder Socket", "female", [1.0, 0.0, 0.0], [-4.0 * s, 0.0, 22.0 * s])]
    if part_name == "Left_Arm":
        return [_joint("Left Shoulder Socket", "female", [-1.0, 0.0, 0.0], [4.0 * s, 0.0, 22.0 * s])]
    if part_name == "Right_Leg":
        return [_joint("Right Hip Socket", "female", [0.0, 0.0, 1.0], [-2.0 * s, 0.0, 12.0 * s])]
    if part_name == "Left_Leg":
        return [_joint("Left Hip Socket", "female", [0.0, 0.0, 1.0], [2.0 * s, 0.0, 12.0 * s])]
    return []


def _encode_rgba_png_base64(rgba: np.ndarray) -> str:
    img = Image.fromarray(np.asarray(rgba, dtype=np.uint8), mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _axis_cell_span(
    idx: int,
    base_lo: int,
    base_hi: int,
    voxel_size_mm: float,
    relief_mm: float,
) -> tuple[float, float]:
    """Return physical ``(lo_mm, hi_mm)`` span for one limb axis index."""
    s = float(voxel_size_mm)
    if idx < base_lo:
        hi = base_lo * s
        return (hi - relief_mm, hi)
    if idx >= base_hi:
        lo = base_hi * s
        return (lo, lo + relief_mm)
    return (idx * s, (idx + 1) * s)


def _build_limb_axis_nodes(
    spec: dict[str, Any],
    voxel_size_mm: float,
    outer_layer_scale: float,
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
    """Construct per-limb ``axis_nodes_mm`` giving outer relief thickness ``outer_layer_scale * S``."""
    x0, y0, z0 = int(spec["x0"]), int(spec["y0"]), int(spec["z0"])
    w, d, h = int(spec["w"]), int(spec["d"]), int(spec["h"])
    t_r = float(outer_layer_scale) * float(voxel_size_mm)
    x_map = {i: _axis_cell_span(i, x0, x0 + w, voxel_size_mm, t_r) for i in range(x0 - 1, x0 + w + 1)}
    y_map = {i: _axis_cell_span(i, y0, y0 + d, voxel_size_mm, t_r) for i in range(y0 - 1, y0 + d + 1)}
    z_map = {i: _axis_cell_span(i, z0, z0 + h, voxel_size_mm, t_r) for i in range(z0 - 1, z0 + h + 1)}
    return (x_map, y_map, z_map)


def _build_merged_split_grid(
    parts_voxels: dict[str, dict[tuple[int, int, int], str]],
    slim_arms: bool,
    voxel_size_mm: float,
    outer_layer_scale: float,
) -> tuple[
    dict[tuple[int, int, int], str],
    tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]], dict[int, tuple[float, float]]],
]:
    """Build a contiguous split rectilinear grid for merged whole-figure mode.

    Base voxels keep full ``1.0 * S`` extents while outer 2nd-layer relief voxels
    are flattened to ``outer_layer_scale * S`` flush against their owning limb.
    """
    specs = _part_specs(slim_arms)
    s = float(voxel_size_mm)
    t_r = float(outer_layer_scale) * s

    base_boxes: list[tuple[tuple[float, float, float, float, float, float], str]] = []
    outer_boxes: list[tuple[tuple[float, float, float, float, float, float], str]] = []
    occupied_base_int: set[tuple[int, int, int]] = set()

    for spec in specs:
        name = spec["name"]
        x0, y0, z0 = int(spec["x0"]), int(spec["y0"]), int(spec["z0"])
        x1, y1, z1 = x0 + int(spec["w"]), y0 + int(spec["d"]), z0 + int(spec["h"])
        for coord, col in parts_voxels.get(name, {}).items():
            vx, vy, vz = coord
            if x0 <= vx < x1 and y0 <= vy < y1 and z0 <= vz < z1:
                occupied_base_int.add(coord)
                base_boxes.append(((vx * s, (vx + 1) * s, vy * s, (vy + 1) * s, vz * s, (vz + 1) * s), col))
            else:
                bx0, bx1 = _axis_cell_span(vx, x0, x1, s, t_r)
                by0, by1 = _axis_cell_span(vy, y0, y1, s, t_r)
                bz0, bz1 = _axis_cell_span(vz, z0, z1, s, t_r)
                outer_boxes.append(((bx0, bx1, by0, by1, bz0, bz1), col))

    # Avoid clipping outer boxes into any limb's base box
    all_boxes = list(base_boxes)
    seen_outer_coords: set[tuple[float, float, float, float, float, float]] = set()
    for box, col in outer_boxes:
        key = tuple(round(v, 5) for v in box)
        if key in seen_outer_coords:
            continue
        seen_outer_coords.add(key)
        all_boxes.append((box, col))

    def _collect_nodes(lo_idx: int, hi_idx: int) -> list[float]:
        raw = sorted({round(val, 5) for b, _ in all_boxes for val in (b[lo_idx], b[hi_idx])})
        dedup: list[float] = []
        for v in raw:
            if not dedup or v - dedup[-1] > 1e-5:
                dedup.append(v)
        return dedup

    xs = _collect_nodes(0, 1)
    ys = _collect_nodes(2, 3)
    zs = _collect_nodes(4, 5)

    x_idx_map = {val: i for i, val in enumerate(xs)}
    y_idx_map = {val: i for i, val in enumerate(ys)}
    z_idx_map = {val: i for i, val in enumerate(zs)}

    def _find_idx(arr: list[float], idx_map: dict[float, int], val: float) -> int:
        rv = round(val, 5)
        if rv in idx_map:
            return idx_map[rv]
        best_i = 0
        best_d = abs(arr[0] - val)
        for i in range(1, len(arr)):
            d = abs(arr[i] - val)
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    split_grid: dict[tuple[int, int, int], str] = {}
    # Insert outer boxes first only into unoccupied sub-cells, then base boxes always win
    for box, col in outer_boxes:
        ix0, ix1 = _find_idx(xs, x_idx_map, box[0]), _find_idx(xs, x_idx_map, box[1])
        iy0, iy1 = _find_idx(ys, y_idx_map, box[2]), _find_idx(ys, y_idx_map, box[3])
        iz0, iz1 = _find_idx(zs, z_idx_map, box[4]), _find_idx(zs, z_idx_map, box[5])
        for ix in range(ix0, ix1):
            for iy in range(iy0, iy1):
                for iz in range(iz0, iz1):
                    split_grid.setdefault((ix, iy, iz), col)

    for box, col in base_boxes:
        ix0, ix1 = _find_idx(xs, x_idx_map, box[0]), _find_idx(xs, x_idx_map, box[1])
        iy0, iy1 = _find_idx(ys, y_idx_map, box[2]), _find_idx(ys, y_idx_map, box[3])
        iz0, iz1 = _find_idx(zs, z_idx_map, box[4]), _find_idx(zs, z_idx_map, box[5])
        for ix in range(ix0, ix1):
            for iy in range(iy0, iy1):
                for iz in range(iz0, iz1):
                    split_grid[(ix, iy, iz)] = col

    axis_nodes_mm = (
        {i: (xs[i], xs[i + 1]) for i in range(len(xs) - 1)},
        {i: (ys[i], ys[i + 1]) for i in range(len(ys) - 1)},
        {i: (zs[i], zs[i + 1]) for i in range(len(zs) - 1)},
    )
    return split_grid, axis_nodes_mm


def build_minecraft_3mf_project(
    skin_bytes: bytes | None = None,
    preset_id: str | None = "classic_adventurer",
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a complete 3D-printable Minecraft figure project dict."""
    from backend import voxel_cad

    opts = options or {}
    voxel_size_mm = max(1.0, min(12.0, float(opts.get("voxel_size_mm", 2.5))))
    max_colors_raw = opts.get("max_colors", 12)
    max_colors = None if (max_colors_raw is None or int(max_colors_raw) <= 0) else int(max_colors_raw)
    if "color_tolerance" in opts and opts["color_tolerance"] is not None:
        color_tolerance = max(0.0, min(60.0, float(opts["color_tolerance"])))
    elif max_colors is None:
        color_tolerance = 0.0
    else:
        color_tolerance = 32.0
    custom_merges = opts.get("custom_merges") or {}
    include_outer_layer = bool(opts.get("include_outer_layer", True))
    outer_layer_scale = max(0.15, min(1.0, float(opts.get("outer_layer_scale", 0.40))))
    separate_by_color = bool(opts.get("separate_by_color", True))
    articulated_limbs = bool(opts.get("articulated_limbs", True))
    clearance_mm = float(opts.get("clearance_mm", 0.20))
    connector_type = str(opts.get("connector_type", "auto"))
    if connector_type not in ("auto", "snap_peg", "dovetail"):
        connector_type = "auto"
    min_island_voxels = max(1, int(opts.get("min_island_voxels", 1)))
    bed_raw = opts.get("bed_size_mm", [220.0, 220.0])
    bed_size_mm = (float(bed_raw[0]), float(bed_raw[1]))
    slim_override = opts.get("slim_arms", None)

    title = "Minecraft Character"
    if skin_bytes is None:
        presets = get_preset_skins()
        chosen = next((p for p in presets if p["id"] == preset_id), None)
        if chosen is None:
            chosen = presets[0]
        skin_bytes = base64.b64decode(chosen["png_base64"])
        title = chosen["name"]

    opt_title = opts.get("title")
    opt_username = opts.get("username")
    if isinstance(opt_title, str) and opt_title.strip():
        title = opt_title.strip()
    elif isinstance(opt_username, str) and opt_username.strip():
        title = f"{opt_username.strip()} Minecraft Skin"

    parsed = parse_skin_image(skin_bytes)
    slim_arms = parsed["slim_arms"] if slim_override is None else bool(slim_override)

    quantized = quantize_skin_palette(
        parsed["rgba"],
        max_colors=max_colors,
        custom_merges=custom_merges,
        color_tolerance=color_tolerance,
        uv_only=True,
        slim_arms=slim_arms,
    )
    q_rgba = quantized["rgba"]
    palette = quantized["palette"]

    vox = voxelize_minecraft_character(
        q_rgba,
        slim_arms=slim_arms,
        include_outer_layer=include_outer_layer,
    )

    skin_info = {
        "width": parsed["width"],
        "height": parsed["height"],
        "is_legacy": parsed["is_legacy"],
        "slim_arms": slim_arms,
        "voxel_size_mm": voxel_size_mm,
        "include_outer_layer": include_outer_layer,
        "outer_layer_scale": round(outer_layer_scale, 3),
        "separate_by_color": separate_by_color,
        "articulated_limbs": articulated_limbs,
        "clearance_mm": clearance_mm,
        "connector_type": connector_type,
        "color_tolerance": color_tolerance,
        "max_colors": max_colors,
        "height_mm": round(32.0 * voxel_size_mm, 2),
    }

    assembled_parts: list[dict[str, Any]] = []
    connectors_summary: list[dict[str, Any]] = []

    use_flat_relief = include_outer_layer and outer_layer_scale < 0.999
    limb_specs_by_name = {sp["name"]: sp for sp in _part_specs(slim_arms)}

    if articulated_limbs and separate_by_color:
        limb_order = ("Head", "Torso", "Right_Arm", "Left_Arm", "Right_Leg", "Left_Leg")
        for limb in limb_order:
            grid = _homogenize_interlimb_joint_pads(
                limb,
                vox["parts_voxels"][limb],
                limb_specs_by_name[limb],
            )
            extra_joints = _build_articulated_extra_joints(
                limb,
                voxel_size_mm,
                connector_type,
                slim_arms=slim_arms,
            )
            axis_nodes = (
                _build_limb_axis_nodes(limb_specs_by_name[limb], voxel_size_mm, outer_layer_scale)
                if use_flat_relief
                else None
            )
            res = voxel_cad.separate_voxels_by_color_glue_free(
                grid,
                voxel_size_mm=voxel_size_mm,
                clearance_mm=clearance_mm,
                connector_type=connector_type,
                group_name=limb,
                min_island_voxels=min_island_voxels,
                extra_joints=extra_joints,
                axis_nodes_mm=axis_nodes,
            )
            limb_shift = _build_limb_explode_offset(limb, base_mm=max(10.0, voxel_size_mm * 5.5))
            for idx, part in enumerate(res["assembled_parts"]):
                p = dict(part)
                p["part_id"] = f"{limb}_{part.get('part_id', f'part_{idx}')}"
                p["name"] = f"{limb.replace('_', ' ')} — {part.get('name', f'Part {idx + 1}')}"
                p["group"] = limb.replace("_", " ")
                inner_exp = part.get("explode_dir") or [0.0, 0.0, 0.0]
                p["explode_dir"] = [
                    round(float(limb_shift[0]) + float(inner_exp[0]), 3),
                    round(float(limb_shift[1]) + float(inner_exp[1]), 3),
                    round(float(limb_shift[2]) + float(inner_exp[2]), 3),
                ]
                assembled_parts.append(p)
            for csum in res.get("connectors_summary", []):
                cs = dict(csum)
                cs["group"] = limb.replace("_", " ")
                connectors_summary.append(cs)

        # Record inter-limb snap-fit joints only when BOTH male and female halves actually exist
        joint_pairs = (
            ("Neck Joint", "Neck Socket"),
            ("Right Shoulder Joint", "Right Shoulder Socket"),
            ("Left Shoulder Joint", "Left Shoulder Socket"),
            ("Right Hip Joint", "Right Hip Socket"),
            ("Left Hip Joint", "Left Hip Socket"),
        )
        present_male_names = {
            str(conn.get("name", ""))
            for p in assembled_parts
            for conn in (p.get("connectors") or [])
            if conn.get("role") == "male"
        }
        present_female_names = {
            str(conn.get("name", ""))
            for p in assembled_parts
            for conn in (p.get("connectors") or [])
            if conn.get("role") == "female"
        }
        existing_labels = {
            str(c.get("label") or c.get("name") or "")
            for c in connectors_summary
        }
        ctype_eff = "snap_peg" if connector_type == "auto" else connector_type
        for jname, sname in joint_pairs:
            if jname not in existing_labels and jname in present_male_names and sname in present_female_names:
                connectors_summary.append(
                    {
                        "type": ctype_eff,
                        "role": "pair",
                        "label": jname,
                        "clearance_mm": clearance_mm,
                        "count": 1,
                        "group": "Inter-Limb",
                    }
                )

        print_bed_parts = voxel_cad.orient_and_pack_parts_for_bed(
            assembled_parts,
            bed_size_mm=bed_size_mm,
            spacing_mm=6.0,
        )
    elif separate_by_color:
        if use_flat_relief:
            merged_grid, merged_axis_nodes = _build_merged_split_grid(
                vox["parts_voxels"],
                slim_arms=slim_arms,
                voxel_size_mm=voxel_size_mm,
                outer_layer_scale=outer_layer_scale,
            )
        else:
            merged_grid, merged_axis_nodes = vox["merged_voxels"], None
        res = voxel_cad.separate_voxels_by_color_glue_free(
            merged_grid,
            voxel_size_mm=voxel_size_mm,
            clearance_mm=clearance_mm,
            connector_type=connector_type,
            group_name="Figure",
            min_island_voxels=min_island_voxels,
            axis_nodes_mm=merged_axis_nodes,
        )
        assembled_parts = list(res["assembled_parts"])
        print_bed_parts = voxel_cad.orient_and_pack_parts_for_bed(
            assembled_parts,
            bed_size_mm=bed_size_mm,
            spacing_mm=6.0,
        )
        connectors_summary = list(res.get("connectors_summary", []))
    elif articulated_limbs:
        # 6 unified multi-color limbs (no intra-limb color separation, still poseable)
        limb_order = ("Head", "Torso", "Right_Arm", "Left_Arm", "Right_Leg", "Left_Leg")
        for limb in limb_order:
            grid = vox["parts_voxels"][limb]
            extra_joints = _build_articulated_extra_joints(
                limb,
                voxel_size_mm,
                connector_type,
                slim_arms=slim_arms,
            )
            dominant_col = next(iter(grid.values()), "#B8C0CC")
            axis_nodes = (
                _build_limb_axis_nodes(limb_specs_by_name[limb], voxel_size_mm, outer_layer_scale)
                if use_flat_relief
                else None
            )
            res = voxel_cad.separate_voxels_by_color_glue_free(
                grid,
                voxel_size_mm=voxel_size_mm,
                clearance_mm=clearance_mm,
                connector_type=connector_type,
                group_name=limb,
                min_island_voxels=min_island_voxels,
                extra_joints=extra_joints,
                axis_nodes_mm=axis_nodes,
            )
            unified = dict(res["unified_mesh"])
            unified["part_id"] = f"{limb}_unified"
            unified["name"] = limb.replace("_", " ")
            unified["group"] = limb.replace("_", " ")
            if not unified.get("color"):
                unified["color"] = dominant_col
                unified["color_name"] = _color_name_from_hex(dominant_col)
            unified["explode_dir"] = _build_limb_explode_offset(limb, base_mm=max(10.0, voxel_size_mm * 5.5))
            assembled_parts.append(unified)

        print_bed_parts = voxel_cad.orient_and_pack_parts_for_bed(
            assembled_parts,
            bed_size_mm=bed_size_mm,
            spacing_mm=6.0,
        )
    else:
        if use_flat_relief:
            merged_grid, merged_axis_nodes = _build_merged_split_grid(
                vox["parts_voxels"],
                slim_arms=slim_arms,
                voxel_size_mm=voxel_size_mm,
                outer_layer_scale=outer_layer_scale,
            )
        else:
            merged_grid, merged_axis_nodes = vox["merged_voxels"], None
        res = voxel_cad.separate_voxels_by_color_glue_free(
            merged_grid,
            voxel_size_mm=voxel_size_mm,
            clearance_mm=clearance_mm,
            connector_type=connector_type,
            group_name="Figure",
            min_island_voxels=min_island_voxels,
            axis_nodes_mm=merged_axis_nodes,
        )
        unified = dict(res["unified_mesh"])
        unified["part_id"] = "minecraft_figure_unified"
        unified["name"] = title
        unified["group"] = "Figure"
        unified["explode_dir"] = [0.0, 0.0, 0.0]
        assembled_parts = [unified]
        print_bed_parts = voxel_cad.orient_and_pack_parts_for_bed(
            assembled_parts,
            bed_size_mm=bed_size_mm,
            spacing_mm=6.0,
        )

    # Normalize part colors to uppercase #RRGGBB
    for plist in (assembled_parts, print_bed_parts):
        for p in plist:
            if p.get("color"):
                p["color"] = _normalize_hex(p["color"])
            if not p.get("color_name") and p.get("color"):
                p["color_name"] = _color_name_from_hex(p["color"])

    return {
        "title": title,
        "skin_info": skin_info,
        "assembled_parts": assembled_parts,
        "print_bed_parts": print_bed_parts,
        "palette": palette,
        "connectors_summary": connectors_summary,
        "skin_png_base64": _encode_rgba_png_base64(q_rgba),
    }


# ---------------------------------------------------------------------------
# 6. Online Minecraft skin lookup by username or UUID
# ---------------------------------------------------------------------------

_MC_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{1,16}$")
_MC_UUID_HEX_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_MC_UUID_HYPHEN_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_USER_AGENT = "PrintForge-3D-Studio/1.0"


class MinecraftSkinFetchError(RuntimeError):
    """Error raised when looking up or downloading a Minecraft player skin."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def _http_get_bytes(url: str, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", None)
        if status is None and hasattr(resp, "getcode"):
            try:
                status = resp.getcode()
            except Exception:
                status = 200
        if not isinstance(status, int):
            status = 200
        data = resp.read()
        return status, data if isinstance(data, (bytes, bytearray)) else bytes(data)


def _is_retryable_http_error(exc: urllib.error.HTTPError) -> bool:
    code = getattr(exc, "code", 0)
    return code == 429 or code >= 500


def _validate_texture_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(str(raw_url).strip())
    if parsed.scheme not in ("http", "https"):
        raise MinecraftSkinFetchError("Refused invalid skin texture URL scheme.", status_code=502)
    host = (parsed.hostname or "").lower()
    if not host.endswith(".minecraft.net"):
        raise MinecraftSkinFetchError("Refused untrusted skin texture host.", status_code=502)
    if parsed.scheme == "http":
        parsed = parsed._replace(scheme="https")
    return urllib.parse.urlunparse(parsed)


def fetch_minecraft_skin_by_username(username: str, timeout: float = 8.0) -> dict[str, Any]:
    """Fetch and normalize a player's Minecraft skin by username or UUID.

    Uses the official Mojang API first, with automatic fallback to
    ``mc-heads.net`` and ``minotar.net`` when Mojang APIs are rate-limited or
    temporarily unreachable. Explicit 404/204 player-not-found responses fail
    immediately with ``MinecraftSkinFetchError(..., status_code=404)``.
    """
    clean_name = str(username or "").strip()
    is_uuid = bool(_MC_UUID_HEX_RE.match(clean_name) or _MC_UUID_HYPHEN_RE.match(clean_name))
    is_username = bool(_MC_USERNAME_RE.match(clean_name))
    if not (is_username or is_uuid):
        raise MinecraftSkinFetchError(
            "Invalid Minecraft username. Use 1-16 letters, numbers, or underscores.",
            status_code=400,
        )

    uuid_hex: str | None = clean_name.replace("-", "").lower() if is_uuid else None
    canonical_name: str = clean_name
    profile_slim: bool | None = None
    raw_png_bytes: bytes | None = None
    source_name = "mojang"
    needs_fallback = False

    # Step 1: Resolve username -> UUID via Mojang API
    if not is_uuid:
        quoted = urllib.parse.quote(clean_name, safe="")
        profile_url = f"https://api.mojang.com/users/profiles/minecraft/{quoted}"
        try:
            status, body = _http_get_bytes(profile_url, timeout=timeout)
            if status in (204, 404) or not body.strip():
                raise MinecraftSkinFetchError(
                    f"Minecraft player '{clean_name}' not found.",
                    status_code=404,
                )
            pdata = json.loads(body.decode("utf-8"))
            pid = str(pdata.get("id") or "").replace("-", "").lower()
            if not pid:
                raise MinecraftSkinFetchError(
                    f"Minecraft player '{clean_name}' not found.",
                    status_code=404,
                )
            uuid_hex = pid
            canonical_name = str(pdata.get("name") or clean_name)
        except MinecraftSkinFetchError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in (204, 404):
                raise MinecraftSkinFetchError(
                    f"Minecraft player '{clean_name}' not found.",
                    status_code=404,
                ) from exc
            if _is_retryable_http_error(exc):
                needs_fallback = True
            else:
                raise MinecraftSkinFetchError(
                    f"Mojang profile lookup failed (HTTP {exc.code}).",
                    status_code=502,
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            needs_fallback = True

    # Step 2: Fetch session profile & texture PNG from Mojang
    if not needs_fallback and uuid_hex:
        session_url = f"https://sessionserver.mojang.com/session/minecraft/profile/{uuid_hex}"
        try:
            status, body = _http_get_bytes(session_url, timeout=timeout)
            if status in (204, 404) or not body.strip():
                raise MinecraftSkinFetchError(
                    f"Minecraft player '{clean_name}' not found.",
                    status_code=404,
                )
            sdata = json.loads(body.decode("utf-8"))
            if sdata.get("name"):
                canonical_name = str(sdata["name"])

            skin_obj: dict[str, Any] | None = None
            for prop in sdata.get("properties") or []:
                if prop.get("name") == "textures" and prop.get("value"):
                    decoded = base64.b64decode(prop["value"]).decode("utf-8")
                    tex_json = json.loads(decoded)
                    maybe_skin = (tex_json.get("textures") or {}).get("SKIN")
                    if isinstance(maybe_skin, dict):
                        skin_obj = maybe_skin
                    break

            if skin_obj and skin_obj.get("url"):
                meta = skin_obj.get("metadata")
                if isinstance(meta, dict):
                    profile_slim = meta.get("model") == "slim"
                tex_url = _validate_texture_url(str(skin_obj["url"]))
                _, tex_bytes = _http_get_bytes(tex_url, timeout=timeout)
                raw_png_bytes = tex_bytes
                source_name = "mojang"
            else:
                # Account exists but has no custom SKIN property set
                try:
                    _, fb_bytes = _http_get_bytes(f"https://mc-heads.net/skin/{uuid_hex}", timeout=timeout)
                    raw_png_bytes = fb_bytes
                    source_name = "mc-heads.net"
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
                    presets = get_preset_skins()
                    fallback_id = "slim_explorer" if profile_slim else "classic_adventurer"
                    preset = next((p for p in presets if p["id"] == fallback_id), presets[0])
                    raw_png_bytes = base64.b64decode(preset["png_base64"])
                    source_name = "default_preset"
        except MinecraftSkinFetchError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in (204, 404):
                raise MinecraftSkinFetchError(
                    f"Minecraft player '{clean_name}' not found.",
                    status_code=404,
                ) from exc
            if _is_retryable_http_error(exc):
                needs_fallback = True
            else:
                raise MinecraftSkinFetchError(
                    f"Mojang session lookup failed (HTTP {exc.code}).",
                    status_code=502,
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            needs_fallback = True

    # Step 3: Fallback hosts when Mojang APIs are unavailable / rate-limited
    if needs_fallback or raw_png_bytes is None:
        target = urllib.parse.quote(uuid_hex if uuid_hex else clean_name, safe="")
        fallbacks = [
            ("mc-heads.net", f"https://mc-heads.net/skin/{target}"),
            ("minotar.net", f"https://minotar.net/skin/{target}"),
        ]
        for fb_source, fb_url in fallbacks:
            try:
                status, fb_bytes = _http_get_bytes(fb_url, timeout=timeout)
                if status == 200 and fb_bytes:
                    raw_png_bytes = fb_bytes
                    source_name = fb_source
                    break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
                continue

    if raw_png_bytes is None:
        raise MinecraftSkinFetchError(
            "Could not reach Minecraft skin servers. Check your internet connection or upload a skin PNG.",
            status_code=502,
        )

    try:
        parsed = parse_skin_image(raw_png_bytes)
    except ValueError as exc:
        raise MinecraftSkinFetchError(f"Received invalid skin PNG image: {exc}", status_code=502) from exc

    canonical_b64 = _encode_rgba_png_base64(parsed["rgba"])
    slim_arms = bool(profile_slim) if profile_slim is not None else bool(parsed["slim_arms"])

    return {
        "username": canonical_name,
        "uuid": uuid_hex,
        "slim_arms": slim_arms,
        "is_legacy": bool(parsed["is_legacy"]),
        "width": int(parsed["width"]),
        "height": int(parsed["height"]),
        "png_base64": canonical_b64,
        "data_url": f"data:image/png;base64,{canonical_b64}",
        "source": source_name,
    }
