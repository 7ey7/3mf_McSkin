#!/usr/bin/env python3
"""PrintForge 3D Studio - Local HTTP server and REST API.

Serves the offline dark CAD web UI and exposes REST endpoints for
Minecraft skin generation, parametric CAD/voxel studio generation,
manifold printability analysis, and binary .3mf / .zip exports.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import mimetypes
import re
import sys
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Ensure project root is importable regardless of working directory.
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

STATIC_DIR = (ROOT_DIR / "static").resolve()

from backend.export_3mf import (  # noqa: E402
    FDM_MATERIAL_PROFILES,
    analyze_fdm_dfm,
    export_3mf_bytes,
    export_color_pack_zip,
    export_stl_bytes,
    validate_mesh_manifold,
)
from backend.minecraft_skin import (  # noqa: E402
    MinecraftSkinFetchError,
    build_minecraft_3mf_project,
    fetch_minecraft_skin_by_username,
    get_preset_skins,
)
from backend.voxel_cad import (  # noqa: E402
    build_studio_scene,
    get_studio_templates,
)

EXPLICIT_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
}

MAX_REQUEST_BYTES = 25 * 1024 * 1024  # 25 MB safety cap


def _decode_base64_png(raw: str | None) -> bytes | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("skin_base64 must be a string")
    text = raw.strip()
    if not text:
        return None
    if "," in text and text.lower().startswith("data:"):
        text = text.split(",", 1)[1].strip()
    try:
        data = base64.b64decode(text, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 PNG data: {exc}") from exc
    if not data:
        raise ValueError("Decoded PNG payload is empty")
    return data


def _safe_filename(title: str | None, default: str = "printforge_model") -> str:
    if not title:
        return default
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(title).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-").lower()
    return cleaned[:64] if cleaned else default


def _parse_bed_size(raw: Any) -> tuple[float, float]:
    if raw is None:
        return (220.0, 220.0)
    if isinstance(raw, (int, float)):
        val = max(50.0, min(600.0, float(raw)))
        return (val, val)
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        w = max(50.0, min(600.0, float(raw[0])))
        d = max(50.0, min(600.0, float(raw[1])))
        return (w, d)
    if isinstance(raw, dict) and "w" in raw and "d" in raw:
        w = max(50.0, min(600.0, float(raw["w"])))
        d = max(50.0, min(600.0, float(raw["d"])))
        return (w, d)
    return (220.0, 220.0)


def _compute_combined_bbox(parts: list[dict[str, Any]]) -> list[float]:
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    found = False
    for part in parts:
        verts = part.get("vertices") or []
        for v in verts:
            if len(v) < 3:
                continue
            found = True
            x, y, z = float(v[0]), float(v[1]), float(v[2])
            if x < min_x:
                min_x = x
            if y < min_y:
                min_y = y
            if z < min_z:
                min_z = z
            if x > max_x:
                max_x = x
            if y > max_y:
                max_y = y
            if z > max_z:
                max_z = z
    if not found:
        return [0.0, 0.0, 0.0]
    return [
        round(max(0.0, max_x - min_x), 2),
        round(max(0.0, max_y - min_y), 2),
        round(max(0.0, max_z - min_z), 2),
    ]


def _validate_part_list(
    parts: list[dict[str, Any]],
    nozzle_mm: float = 0.4,
    density_g_cm3: float = 1.24,
    outer_walls: int = 2,
    infill_ratio: float = 0.15,
) -> dict[str, Any]:
    all_watertight = len(parts) > 0
    all_orientable = len(parts) > 0
    total_boundary = 0
    total_non_manifold = 0
    total_degenerate = 0
    total_volume_mm3 = 0.0
    total_solid_g = 0.0
    total_est_g = 0.0
    issues: list[str] = []

    for part in parts:
        verts = part.get("vertices") or []
        tris = part.get("triangles") or []
        stats = validate_mesh_manifold(
            verts,
            tris,
            nozzle_mm=nozzle_mm,
            outer_walls=outer_walls,
            infill_ratio=infill_ratio,
            density_g_cm3=density_g_cm3,
        )
        b_edges = int(stats.get("boundary_edges", 0))
        nm_edges = int(stats.get("non_manifold_edges", 0))
        deg_tris = int(stats.get("degenerate_triangles", 0))
        vol = max(0.0, float(stats.get("signed_volume_mm3", 0.0)))
        wt = bool(stats.get("is_watertight", False))
        ori = bool(stats.get("is_orientable_manifold", False))

        total_boundary += b_edges
        total_non_manifold += nm_edges
        total_degenerate += deg_tris
        total_volume_mm3 += vol
        total_solid_g += float(stats.get("solid_weight_g", 0.0))
        total_est_g += float(stats.get("estimated_weight_g", 0.0))

        if not wt:
            all_watertight = False
            name = str(part.get("name") or part.get("part_id") or "part")
            issues.append(f"{name} (boundary={b_edges}, non_manifold={nm_edges}, vol={vol:.2f})")
        if not ori:
            all_orientable = False

    return {
        "is_watertight": all_watertight,
        "is_orientable_manifold": all_orientable,
        "boundary_edges": total_boundary,
        "non_manifold_edges": total_non_manifold,
        "degenerate_triangles": total_degenerate,
        "total_volume_mm3": round(total_volume_mm3, 2),
        "solid_weight_g": round(total_solid_g, 2),
        "estimated_weight_g": round(total_est_g, 2),
        "issues": issues,
    }


def _compute_printability(
    assembled_parts: list[dict[str, Any]],
    print_bed_parts: list[dict[str, Any]],
    connectors_summary: list[dict[str, Any]] | None = None,
    nozzle_mm: float = 0.4,
    material: str = "PLA",
) -> dict[str, Any]:
    dfm = analyze_fdm_dfm(
        print_bed_parts,
        nozzle_mm=float(nozzle_mm),
        material=str(material or "PLA"),
    )

    outer_walls = 2
    infill_ratio = 0.15
    asm = _validate_part_list(
        assembled_parts,
        nozzle_mm=float(dfm["nozzle_mm"]),
        density_g_cm3=float(dfm["density_g_cm3"]),
        outer_walls=outer_walls,
        infill_ratio=infill_ratio,
    )
    bed = _validate_part_list(
        print_bed_parts,
        nozzle_mm=float(dfm["nozzle_mm"]),
        density_g_cm3=float(dfm["density_g_cm3"]),
        outer_walls=outer_walls,
        infill_ratio=infill_ratio,
    )

    connector_counts: dict[str, int] = {}
    connector_roles: dict[str, int] = {"male": 0, "female": 0}
    total_connector_endpoints = 0

    for part in assembled_parts:
        for conn in part.get("connectors") or []:
            if not isinstance(conn, dict):
                continue
            ctype = str(conn.get("type") or "connector").strip().lower()
            connector_counts[ctype] = connector_counts.get(ctype, 0) + 1
            role = str(conn.get("role") or "").strip().lower()
            if role in connector_roles:
                connector_roles[role] += 1
            total_connector_endpoints += 1

    # Also tally connectors_summary pairs if present and per-part list was empty
    summary_pairs_by_type: dict[str, int] = {}
    if isinstance(connectors_summary, list):
        for item in connectors_summary:
            if not isinstance(item, dict):
                continue
            ctype = str(item.get("type") or "connector").strip().lower()
            summary_pairs_by_type[ctype] = summary_pairs_by_type.get(ctype, 0) + 1

    colors = {
        str(p.get("color", "#888888")).upper()
        for p in assembled_parts
        if p.get("color")
    }

    vol_cm3 = asm["total_volume_mm3"] / 1000.0
    solid_g = round(asm["solid_weight_g"], 2)
    est_g = round(asm["estimated_weight_g"], 2)

    return {
        "is_watertight": bool(asm["is_watertight"] and bed["is_watertight"]),
        "assembled_watertight": bool(asm["is_watertight"]),
        "bed_watertight": bool(bed["is_watertight"]),
        "is_orientable_manifold": bool(
            asm["is_orientable_manifold"] and bed["is_orientable_manifold"]
        ),
        "boundary_edges": asm["boundary_edges"] + bed["boundary_edges"],
        "non_manifold_edges": asm["non_manifold_edges"] + bed["non_manifold_edges"],
        "assembled_boundary_edges": asm["boundary_edges"],
        "bed_boundary_edges": bed["boundary_edges"],
        "assembled_non_manifold_edges": asm["non_manifold_edges"],
        "bed_non_manifold_edges": bed["non_manifold_edges"],
        "degenerate_triangles": asm["degenerate_triangles"] + bed["degenerate_triangles"],
        "total_volume_mm3": round(asm["total_volume_mm3"], 2),
        "total_volume_cm3": round(vol_cm3, 2),
        "solid_weight_g": solid_g,
        "estimated_weight_g": est_g,
        "outer_walls": outer_walls,
        "infill_pct": int(round(infill_ratio * 100)),
        "material": dfm["material"],
        "nozzle_mm": dfm["nozzle_mm"],
        "dfm": dfm,
        "bbox_mm": _compute_combined_bbox(assembled_parts),
        "bed_bbox_mm": _compute_combined_bbox(print_bed_parts),
        "part_count": len(assembled_parts),
        "bed_part_count": len(print_bed_parts),
        "color_count": len(colors),
        "connector_counts": connector_counts,
        "connector_pairs_by_type": summary_pairs_by_type,
        "connector_roles": connector_roles,
        "total_connectors": total_connector_endpoints,
        "total_connector_pairs": len(connectors_summary) if isinstance(connectors_summary, list) else 0,
        "issues": (asm["issues"] + [f"[bed] {s}" for s in bed["issues"]])[:20],
    }


def _generate_minecraft(payload: dict[str, Any]) -> dict[str, Any]:
    preset_id = payload.get("preset_id")
    skin_b64 = payload.get("skin_base64")
    skin_bytes = _decode_base64_png(skin_b64) if skin_b64 else None
    if skin_bytes is not None:
        preset_id = None
    elif not preset_id:
        preset_id = "classic_adventurer"

    raw_options = payload.get("options")
    options: dict[str, Any] = dict(raw_options) if isinstance(raw_options, dict) else {}

    # Allow top-level bed_size_mm fallback
    if "bed_size_mm" not in options and "bed_size_mm" in payload:
        options["bed_size_mm"] = payload["bed_size_mm"]
    bed_w, bed_d = _parse_bed_size(options.get("bed_size_mm"))
    options["bed_size_mm"] = [bed_w, bed_d]

    explicit_title = str(payload["title"]).strip() if payload.get("title") else ""
    if explicit_title:
        options["title"] = explicit_title

    result = build_minecraft_3mf_project(
        skin_bytes=skin_bytes,
        preset_id=preset_id,
        options=options,
    )
    if explicit_title:
        result["title"] = explicit_title
    assembled_parts = result.get("assembled_parts") or []
    print_bed_parts = result.get("print_bed_parts") or []
    connectors_summary = result.get("connectors_summary") or []
    nozzle_mm = float(options.get("nozzle_mm", payload.get("nozzle_mm", 0.4)))
    material = str(options.get("material", payload.get("material", "PLA")) or "PLA")
    result["printability"] = _compute_printability(
        assembled_parts,
        print_bed_parts,
        connectors_summary,
        nozzle_mm=nozzle_mm,
        material=material,
    )
    result["bed_size_mm"] = [bed_w, bed_d]
    return result


def _generate_studio(payload: dict[str, Any]) -> dict[str, Any]:
    primitives = payload.get("primitives")
    voxels = payload.get("voxels")
    if primitives is None:
        primitives = []
    if voxels is None:
        voxels = []
    if not isinstance(primitives, list):
        raise ValueError("primitives must be a list")
    if not isinstance(voxels, list):
        raise ValueError("voxels must be a list")

    voxel_size_mm = float(payload.get("voxel_size_mm", 2.5))
    voxel_size_mm = max(0.5, min(20.0, voxel_size_mm))
    separate_by_color = bool(payload.get("separate_by_color", True))
    clearance_mm = float(payload.get("clearance_mm", 0.20))
    clearance_mm = max(0.05, min(1.0, clearance_mm))
    connector_type = str(payload.get("connector_type", "auto") or "auto")
    voxel_fusion = bool(payload.get("voxel_fusion", False))
    bed_size = _parse_bed_size(payload.get("bed_size_mm"))

    result = build_studio_scene(
        primitives=primitives,
        voxels=voxels,
        voxel_size_mm=voxel_size_mm,
        separate_by_color=separate_by_color,
        clearance_mm=clearance_mm,
        connector_type=connector_type,
        bed_size_mm=bed_size,
        voxel_fusion=voxel_fusion,
    )
    assembled_parts = result.get("assembled_parts") or []
    print_bed_parts = result.get("print_bed_parts") or []
    connectors_summary = result.get("connectors_summary") or []
    nozzle_mm = float(payload.get("nozzle_mm", 0.4))
    material = str(payload.get("material", "PLA") or "PLA")
    result["printability"] = _compute_printability(
        assembled_parts,
        print_bed_parts,
        connectors_summary,
        nozzle_mm=nozzle_mm,
        material=material,
    )
    result["bed_size_mm"] = [bed_size[0], bed_size[1]]
    if payload.get("title"):
        result["title"] = str(payload["title"])
    else:
        result.setdefault("title", "PrintForge Studio Model")
    return result


class PrintForgeHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static files and JSON/binary API endpoints."""

    server_version = "PrintForge3DStudio/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[PrintForge] {self.address_string()} - {format % args}\n")

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_bytes(
            status,
            body,
            "application/json; charset=utf-8",
            {"Cache-Control": "no-store"},
        )

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if not length_header:
            return {}
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Request body exceeds allowed size")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def _serve_static(self, rel_path: str) -> None:
        # Strip query params or leading slashes
        rel_path = urllib.parse.unquote(rel_path).lstrip("/")
        if not rel_path or "\\" in rel_path or "\x00" in rel_path:
            self._send_json(404, {"error": "Static file not found"})
            return
        try:
            target = (STATIC_DIR / rel_path).resolve()
            if not target.is_relative_to(STATIC_DIR):
                self._send_json(403, {"error": "Forbidden path"})
                return
        except (OSError, ValueError):
            self._send_json(404, {"error": "Static file not found"})
            return
        if not target.is_file():
            self._send_json(404, {"error": "Static file not found"})
            return
        ext = target.suffix.lower()
        content_type = EXPLICIT_MIME_TYPES.get(ext)
        if not content_type:
            guessed, _ = mimetypes.guess_type(str(target))
            content_type = guessed or "application/octet-stream"
        data = target.read_bytes()
        self._send_bytes(
            200,
            data,
            content_type,
            {"Cache-Control": "no-cache"},
        )

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self._send_json(404, {"error": "index.html not found"})
                return
            html = index_file.read_text(encoding="utf-8")
            if "<base " not in html.lower():
                html = html.replace("<head>", '<head>\n  <base href="/static/" />', 1)
            self._send_bytes(
                200,
                html.encode("utf-8"),
                "text/html; charset=utf-8",
                {"Cache-Control": "no-cache"},
            )
            return

        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return

        if path == "/api/health":
            self._send_json(200, {"status": "ok"})
            return

        if path == "/api/presets":
            try:
                presets = {
                    "minecraft_skins": get_preset_skins(),
                    "studio_templates": get_studio_templates(),
                }
                self._send_json(200, presets)
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": f"Failed to load presets: {exc}"})
            return

        self._send_json(404, {"error": f"Endpoint not found: {path}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        if path == "/api/minecraft/generate":
            try:
                result = _generate_minecraft(payload)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": f"Minecraft generation failed: {exc}"})
            return

        if path == "/api/minecraft/fetch-skin":
            try:
                self._handle_fetch_minecraft_skin(payload)
            except MinecraftSkinFetchError as exc:
                self._send_json(exc.status_code, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": f"Failed to fetch Minecraft skin: {exc}"})
            return

        if path == "/api/studio/generate":
            try:
                result = _generate_studio(payload)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": f"Studio generation failed: {exc}"})
            return

        if path == "/api/export/3mf":
            try:
                self._handle_export_3mf(payload)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": f"Export failed: {exc}"})
            return

        self._send_json(404, {"error": f"Endpoint not found: {path}"})

    def _handle_fetch_minecraft_skin(self, payload: dict[str, Any]) -> None:
        raw_username = str(payload.get("username") or "")
        skin = fetch_minecraft_skin_by_username(raw_username)

        if not bool(payload.get("generate", True)):
            self._send_json(200, {"skin": skin})
            return

        raw_options = payload.get("options")
        gen_options: dict[str, Any] = dict(raw_options) if isinstance(raw_options, dict) else {}
        if gen_options.get("slim_arms") is None:
            gen_options["slim_arms"] = skin["slim_arms"]

        project = _generate_minecraft(
            {
                "skin_base64": skin["png_base64"],
                "title": skin["username"],
                "options": gen_options,
                "bed_size_mm": payload.get("bed_size_mm"),
            }
        )
        self._send_json(200, {"skin": skin, "project": project})

    def _handle_export_3mf(self, payload: dict[str, Any]) -> None:
        export_mode = str(payload.get("export_mode") or "assembled").strip().lower()
        if export_mode not in ("assembled", "separated", "color_pack_zip", "stl"):
            raise ValueError(
                f"Invalid export_mode '{export_mode}'. Expected assembled, separated, color_pack_zip, or stl."
            )

        source = str(payload.get("source") or "minecraft").strip().lower()
        if source not in ("minecraft", "studio"):
            raise ValueError(
                f"Invalid source '{source}'. Expected minecraft or studio."
            )

        # Allow parameters nested under "params" as well as top-level.
        params = payload
        if isinstance(payload.get("params"), dict):
            merged = dict(payload["params"])
            for k, v in payload.items():
                if k != "params" and k not in merged:
                    merged[k] = v
            params = merged

        if source == "minecraft":
            project = _generate_minecraft(params)
        else:
            project = _generate_studio(params)

        title = str(params.get("title") or project.get("title") or "PrintForge Model").strip()
        slug = _safe_filename(title)
        bed_size = _parse_bed_size(
            params.get("bed_size_mm") or project.get("bed_size_mm")
        )

        assembled_parts = project.get("assembled_parts") or []
        print_bed_parts = project.get("print_bed_parts") or []

        if export_mode == "assembled":
            if not assembled_parts:
                raise ValueError("No assembled parts available to export")
            blob = export_3mf_bytes(
                assembled_parts,
                mode="assembled",
                title=title,
                bed_size_mm=bed_size,
            )
            filename = f"{slug}_assembled.3mf"
            content_type = "model/3mf"
        elif export_mode == "separated":
            if not print_bed_parts:
                raise ValueError("No print-bed parts available to export")
            blob = export_3mf_bytes(
                print_bed_parts,
                mode="separated",
                title=title,
                bed_size_mm=bed_size,
            )
            filename = f"{slug}_snapfit_parts.3mf"
            content_type = "model/3mf"
        elif export_mode == "stl":
            stl_layout = str(params.get("stl_layout", "separated") or "separated").strip().lower()
            target_parts = print_bed_parts if stl_layout == "separated" else assembled_parts
            if not target_parts:
                raise ValueError("No parts available to export as STL")
            blob = export_stl_bytes(target_parts, title=title)
            filename = f"{slug}_cad_parts.stl"
            content_type = "model/stl"
        else:
            if not print_bed_parts:
                raise ValueError("No print-bed parts available to export")
            blob = export_color_pack_zip(
                print_bed_parts,
                title=title,
                bed_size_mm=bed_size,
            )
            filename = f"{slug}_color_pack.zip"
            content_type = "application/zip"

        self._send_bytes(
            200,
            blob,
            content_type,
            {
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), PrintForgeHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="PrintForge 3D Studio local server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    httpd = create_server(args.host, args.port)
    print(f"PrintForge 3D Studio running at http://{args.host}:{args.port}/", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down PrintForge 3D Studio...", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
