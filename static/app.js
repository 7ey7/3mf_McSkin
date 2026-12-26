// PrintForge 3D Studio - Main Frontend Controller (ES Module, Zero External Dependencies)

import { Viewer3D } from "./viewer3d.js";

const VOXEL_DEFAULT_PALETTE = [
  "#06B6D4", "#10B981", "#3B82F6", "#6366F1", "#EC4899", "#EF4444",
  "#F59E0B", "#EAB308", "#E2E8F0", "#94A3B8", "#334155", "#1E293B",
];

const CONNECTOR_LABELS = {
  snap_peg: "Snap-Fit Pegs",
  dovetail: "Sliding Dovetails",
  tenon_mortise: "Tenon / Mortise Plugs",
  tenon: "Tenon / Mortise Plugs",
  mortise: "Tenon / Mortise Plugs",
  neck_joint: "Neck Snap-Joint",
  shoulder_joint: "Shoulder Snap-Joints",
  hip_joint: "Hip Snap-Joints",
  limb_joint: "Limb Snap-Joints",
  planar_peg: "Planar Snap-Pegs",
};

const FDM_RECOMMENDED_CLEARANCE = {
  PLA: 0.20,
  PETG: 0.23,
  ABS: 0.22,
  ASA: 0.22,
  TPU: 0.14,
};

const SHAPE_DEFAULTS = {
  box:            { name: "Box",         size: [20, 20, 20], color: "#06B6D4" },
  rounded_box:    { name: "Rounded Box", size: [24, 24, 16], color: "#3B82F6" },
  cylinder:       { name: "Cylinder",    size: [18, 18, 24], color: "#10B981" },
  tube:           { name: "Tube",        size: [22, 22, 20], color: "#6366F1" },
  cone:           { name: "Cone",        size: [20, 20, 24], color: "#F59E0B" },
  sphere:         { name: "Sphere",      size: [20, 20, 20], color: "#EC4899" },
  hex_prism:      { name: "Hex Prism",   size: [20, 20, 18], color: "#8B5CF6" },
  pyramid:        { name: "Pyramid",     size: [22, 22, 22], color: "#EF4444" },
  chamfered_boss: { name: "M3 Boss",     size: [10, 10, 12], color: "#10B981" },
  spur_gear:      { name: "Spur Gear",   size: [28, 28, 6],  color: "#F59E0B" },
  mounting_plate: { name: "Mount Plate", size: [44, 32, 4],  color: "#3B82F6" },
};

const UV_REGIONS = [
  { x: 0,  y: 0,  w: 32, h: 16, label: "Head", color: "rgba(6,182,212,0.55)" },
  { x: 32, y: 0,  w: 32, h: 16, label: "Hat",  color: "rgba(6,182,212,0.35)" },
  { x: 0,  y: 16, w: 16, h: 16, label: "RLeg", color: "rgba(16,185,129,0.55)" },
  { x: 16, y: 16, w: 24, h: 16, label: "Body", color: "rgba(59,130,246,0.55)" },
  { x: 40, y: 16, w: 16, h: 16, label: "RArm", color: "rgba(245,158,11,0.55)" },
  { x: 16, y: 48, w: 16, h: 16, label: "LLeg", color: "rgba(16,185,129,0.55)" },
  { x: 32, y: 48, w: 16, h: 16, label: "LArm", color: "rgba(245,158,11,0.55)" },
];

// ---------------- Application State ----------------

const state = {
  mode: "minecraft",          // "minecraft" | "studio"
  studioSubtab: "primitives", // "primitives" | "voxels"
  viewMode: "assembled",      // "assembled" | "exploded" | "print_bed"
  bedSizeMm: [220, 220],
  explodePct: 0,
  wireframe: false,
  explodeAnimId: null,
  explodeAnimDir: 1,

  // Presets from backend
  minecraftPresets: [],
  studioTemplates: [],

  // Active generated project cache per mode
  projects: {
    minecraft: null,
    studio: null,
  },

  // Right inspector state
  hiddenColors: new Set(),
  collapsedColors: new Set(),
  soloPartId: null,
  dfmMaterial: "PLA",
  dfmNozzleMm: 0.4,

  // Minecraft options
  mc: {
    presetId: "classic_adventurer",
    customSkinBase64: null,       // uploaded or edited PNG base64
    originalSkinDataUrl: null,    // for Reset Skin
    loadedUsername: null,         // canonical player name from Mojang fetch
    loadedSlimArms: null,         // metadata slim flag from fetched skin
    skinTool: "paint",
    skinBrushColor: "#06B6D4",
    showUvOverlay: true,
    skinDirty: false,
    maxColors: 12,
    colorTolerance: 32,
    outerLayerScale: 0.40,
    customMerges: {},             // { "#FROM": "#TO" }
    mergeSourceColor: null,
    includeOuterLayer: true,
    separateByColor: true,
    articulatedLimbs: true,
    armStyle: "auto",             // "auto" | "classic" | "slim"
    voxelSizeMm: 2.5,
    connectorType: "auto",
    clearanceMm: 0.20,
  },

  // CAD & Voxel Studio state
  studio: {
    templateId: "modular_bot",
    primitives: [],
    voxels: new Map(),            // key "x,y,z" -> "#RRGGBB"
    voxelSizeMm: 2.5,
    selectedPrimId: null,
    primSeq: 1,
    voxelTool: "add",             // "add" | "paint" | "erase" | "box"
    voxelColor: "#06B6D4",
    voxelSymmetry: false,
    boxStart: null,               // [ix, iy, iz]
    separateByColor: true,
    voxelFusion: false,
    connectorType: "auto",
    clearanceMm: 0.20,
  },

  // Request sequencing to ignore stale responses
  reqCounter: 0,
  debounceTimer: null,
};

// Offscreen 64x64 backing canvas for skin pixel editing
const skinDataCanvas = document.createElement("canvas");
skinDataCanvas.width = 64;
skinDataCanvas.height = 64;
const skinDataCtx = skinDataCanvas.getContext("2d", { willReadFrequently: true });

let viewer = null;

// ---------------- DOM Helpers ----------------

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function normalizeHex(hex) {
  if (!hex || typeof hex !== "string") return "#888888";
  let h = hex.trim().replace(/^#/, "").toUpperCase();
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  if (h.length >= 6) h = h.slice(0, 6);
  return /^[0-9A-F]{6}$/.test(h) ? `#${h}` : "#888888";
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(message, type = "info", durationMs = 3200) {
  const container = $("#toast-container");
  if (!container) return;
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.transition = "opacity 0.25s, transform 0.25s";
    el.style.opacity = "0";
    el.style.transform = "translateY(6px)";
    setTimeout(() => el.remove(), 260);
  }, durationMs);
}

function setLoading(isLoading, text = "Generating watertight geometry...") {
  const overlay = $("#loading-overlay");
  const label = $("#loading-text");
  if (!overlay) return;
  if (label && text) label.textContent = text;
  overlay.classList.toggle("hidden", !isLoading);
}

function getActiveProject() {
  return state.projects[state.mode];
}

function formatConnectorLabel(rawType) {
  const key = String(rawType || "connector").toLowerCase();
  if (CONNECTOR_LABELS[key]) return CONNECTOR_LABELS[key];
  return key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function voxelKey(x, y, z) {
  return `${x},${y},${z}`;
}

function parseVoxelKey(key) {
  const [x, y, z] = key.split(",").map(Number);
  return [x, y, z];
}

function serializeVoxels() {
  const out = [];
  for (const [key, color] of state.studio.voxels.entries()) {
    const [x, y, z] = parseVoxelKey(key);
    out.push({ x, y, z, color });
  }
  return out;
}

// ---------------- Viewer Integration ----------------

function syncViewerParts(fit = false, immediate = false) {
  if (!viewer) return;
  const project = getActiveProject();
  if (!project) {
    viewer.setParts([], { viewMode: state.viewMode, bedSizeMm: state.bedSizeMm });
    updateViewportPill(0);
    return;
  }
  const parts = state.viewMode === "print_bed"
    ? (project.print_bed_parts || [])
    : (project.assembled_parts || []);

  viewer.setHiddenColors(state.hiddenColors);
  viewer.setSoloPart(state.soloPartId);
  viewer.setSelectedPart(
    state.mode === "studio" && state.studioSubtab === "primitives"
      ? state.studio.selectedPrimId
      : state.soloPartId
  );
  viewer.setParts(parts, {
    viewMode: state.viewMode,
    bedSizeMm: state.bedSizeMm,
    fit,
    immediate,
  });

  if (state.viewMode === "exploded") {
    const ex = Math.max(0, Math.min(1, state.explodePct / 100));
    viewer.setExplodeFactor(ex, immediate);
  } else if (state.viewMode === "print_bed") {
    viewer.setExplodeFactor(0, true);
  } else {
    viewer.setExplodeFactor(state.explodePct / 100, immediate);
  }

  updateViewportPill(parts.length);
}

function updateViewportPill(partCount) {
  const pill = $("#viewport-status-pill");
  if (!pill) return;
  const modeLabel = state.viewMode === "print_bed"
    ? "Print Bed"
    : state.viewMode === "exploded"
      ? `Exploded ${state.explodePct}%`
      : "Assembled";
  pill.textContent = `${modeLabel} • ${state.bedSizeMm[0]}×${state.bedSizeMm[1]} mm • ${partCount} part${partCount === 1 ? "" : "s"}`;
}

function handleViewportPick(hit) {
  if (!hit) return;

  // Voxel sculpting mode
  if (state.mode === "studio" && state.studioSubtab === "voxels" && state.viewMode !== "print_bed") {
    handleVoxelClick(hit);
    return;
  }

  // Primitive selection in CAD studio
  if (state.mode === "studio" && state.studioSubtab === "primitives" && hit.hitType === "mesh" && hit.part_id) {
    // Match part_id against primitive id (part_id may include suffix like "_part_0" when separated)
    const matched = state.studio.primitives.find(
      (p) => p.id === hit.part_id || hit.part_id.startsWith(`${p.id}_`) || hit.part_id.includes(p.id)
    );
    if (matched) {
      state.studio.selectedPrimId = matched.id;
      viewer.setSelectedPart(hit.part_id);
      renderPrimitiveList();
      renderPrimitiveInspector();
      return;
    }
  }

  // Default: highlight clicked part
  if (hit.hitType === "mesh" && hit.part_id) {
    if (state.soloPartId === hit.part_id) {
      state.soloPartId = null;
    } else {
      state.soloPartId = hit.part_id;
    }
    viewer.setSoloPart(state.soloPartId);
    renderPartsTree();
  }
}

function computeVoxelFromHit(hit, forAdd) {
  const vs = state.studio.voxelSizeMm;
  const p = hit.point;
  const n = hit.normal || [0, 0, 1];
  const eps = vs * 0.08;
  let tx, ty, tz;

  if (hit.hitType === "bed") {
    if (!forAdd) return null;
    tx = p[0];
    ty = p[1];
    tz = eps;
  } else {
    const sign = forAdd ? 1 : -1;
    tx = p[0] + n[0] * eps * sign;
    ty = p[1] + n[1] * eps * sign;
    tz = p[2] + n[2] * eps * sign;
  }

  const ix = Math.floor(tx / vs);
  const iy = Math.floor(ty / vs);
  const iz = Math.max(0, Math.floor(tz / vs));
  return [ix, iy, iz];
}

function handleViewportHover(hit) {
  if (!viewer) return;
  if (state.mode !== "studio" || state.studioSubtab !== "voxels" || state.viewMode === "print_bed" || !hit) {
    viewer.setHoverBox(null);
    return;
  }
  const tool = state.studio.voxelTool;
  const forAdd = tool === "add" || tool === "box";
  const v = computeVoxelFromHit(hit, forAdd);
  if (!v) {
    viewer.setHoverBox(null);
    return;
  }
  const vs = state.studio.voxelSizeMm;
  const [ix, iy, iz] = v;
  const pad = 0.08;
  viewer.setHoverBox({
    min: [ix * vs - pad, iy * vs - pad, iz * vs - pad],
    max: [(ix + 1) * vs + pad, (iy + 1) * vs + pad, (iz + 1) * vs + pad],
    color: tool === "erase" ? "#EF4444" : state.studio.voxelColor,
  });
}

function applyVoxelEdit(ix, iy, iz, action) {
  const targets = [[ix, iy, iz]];
  if (state.studio.voxelSymmetry) {
    const mx = -ix - 1;
    if (mx !== ix) targets.push([mx, iy, iz]);
  }
  const col = normalizeHex(state.studio.voxelColor);
  for (const [x, y, z] of targets) {
    if (z < 0) continue;
    const k = voxelKey(x, y, z);
    if (action === "erase") {
      state.studio.voxels.delete(k);
    } else if (action === "paint") {
      if (state.studio.voxels.has(k)) state.studio.voxels.set(k, col);
    } else {
      state.studio.voxels.set(k, col);
    }
  }
}

function handleVoxelClick(hit) {
  const tool = state.studio.voxelTool;
  if (tool === "add") {
    const v = computeVoxelFromHit(hit, true);
    if (!v) return;
    applyVoxelEdit(v[0], v[1], v[2], "add");
  } else if (tool === "erase") {
    if (hit.hitType !== "mesh") return;
    const v = computeVoxelFromHit(hit, false);
    if (!v) return;
    applyVoxelEdit(v[0], v[1], v[2], "erase");
  } else if (tool === "paint") {
    if (hit.hitType !== "mesh") return;
    const v = computeVoxelFromHit(hit, false);
    if (!v) return;
    applyVoxelEdit(v[0], v[1], v[2], "paint");
  } else if (tool === "box") {
    const v = computeVoxelFromHit(hit, true);
    if (!v) return;
    if (!state.studio.boxStart) {
      state.studio.boxStart = v;
      updateVoxelToolHint();
      showToast(`Box start at (${v[0]}, ${v[1]}, ${v[2]}). Click opposite corner.`, "info", 2200);
      return;
    }
    const [x0, y0, z0] = state.studio.boxStart;
    const [x1, y1, z1] = v;
    const minX = Math.min(x0, x1), maxX = Math.max(x0, x1);
    const minY = Math.min(y0, y1), maxY = Math.max(y0, y1);
    const minZ = Math.max(0, Math.min(z0, z1)), maxZ = Math.max(z0, z1);
    // Safety cap to prevent accidental huge fill
    const count = (maxX - minX + 1) * (maxY - minY + 1) * (maxZ - minZ + 1);
    if (count > 2000) {
      showToast(`Box too large (${count} voxels, max 2000).`, "warn");
      state.studio.boxStart = null;
      updateVoxelToolHint();
      return;
    }
    for (let x = minX; x <= maxX; x++) {
      for (let y = minY; y <= maxY; y++) {
        for (let z = minZ; z <= maxZ; z++) {
          applyVoxelEdit(x, y, z, "add");
        }
      }
    }
    state.studio.boxStart = null;
    updateVoxelToolHint();
  }

  updateVoxelCountBadge();
  generateStudioScene(false);
}

// ---------------- API Calls ----------------

// ---------------- Backend Transport (Local Server vs Pyodide Browser Mode) ----------------

function apiUrl(path) {
  return new URL("../" + String(path).replace(/^\/+/, ""), import.meta.url).href;
}

let backendMode = "server"; // "server" | "browser"
let pyodideWorker = null;
let workerReqSeq = 0;
const workerPending = new Map();

function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Failed to read skin image blob"));
    reader.readAsDataURL(blob);
  });
}

async function detectBackendMode() {
  const params = new URLSearchParams(window.location.search);
  if (params.get("mode") === "browser") return "browser";
  if (
    window.location.hostname.endsWith(".github.io") ||
    window.location.protocol === "file:"
  ) {
    return "browser";
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2000);
  try {
    const resp = await fetch(apiUrl("api/health"), {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!resp.ok) return "browser";
    const ct = resp.headers.get("Content-Type") || "";
    if (!ct.includes("application/json")) return "browser";
    const data = await resp.json();
    return data && data.status === "ok" ? "server" : "browser";
  } catch (_err) {
    return "browser";
  } finally {
    clearTimeout(timer);
  }
}

function callWorker(type, payload = {}) {
  if (!pyodideWorker) {
    return Promise.reject(new Error("Pyodide worker is not initialized"));
  }
  const id = ++workerReqSeq;
  return new Promise((resolve, reject) => {
    workerPending.set(id, { resolve, reject });
    pyodideWorker.postMessage({ id, type, payload });
  });
}

async function initPyodideWorker() {
  if (pyodideWorker) return;
  const workerUrl = new URL("./pyodide_worker.js", import.meta.url);
  pyodideWorker = new Worker(workerUrl);
  pyodideWorker.onmessage = (event) => {
    const msg = event.data || {};
    if (msg.type === "progress") {
      setLoading(true, msg.message || "Loading Python runtime…");
      return;
    }
    const entry = workerPending.get(msg.id);
    if (!entry) return;
    workerPending.delete(msg.id);
    if (msg.ok) entry.resolve(msg.result);
    else entry.reject(new Error(msg.error || "Worker error"));
  };
  pyodideWorker.onerror = (err) => {
    const message = err && err.message ? err.message : "Pyodide worker failed to load";
    for (const entry of workerPending.values()) {
      entry.reject(new Error(message));
    }
    workerPending.clear();
  };
  await callWorker("init");
}

async function fetchSkinPngInBrowser(rawUsername) {
  const clean = String(rawUsername || "").trim();
  const isName = /^[A-Za-z0-9_]{1,16}$/.test(clean);
  const compactUuid = clean.replace(/-/g, "");
  const isUuid = /^[0-9a-fA-F]{32}$/.test(compactUuid);
  if (!isName && !isUuid) {
    throw new Error("Invalid Minecraft username. Use 1-16 letters, numbers, or underscores.");
  }
  const lookup = isUuid ? compactUuid.toLowerCase() : encodeURIComponent(clean);
  const urls = [
    `https://mc-heads.net/skin/${lookup}`,
    `https://minotar.net/skin/${lookup}`,
  ];
  let lastErr = null;
  for (const url of urls) {
    try {
      const resp = await fetch(url);
      if (resp.ok) {
        const blob = await resp.blob();
        if (blob && blob.size > 0) {
          const dataUrl = await blobToDataUrl(blob);
          return { username: clean, dataUrl };
        }
      } else if (resp.status === 404) {
        lastErr = new Error(`Minecraft player '${clean}' not found.`);
      } else {
        lastErr = new Error(`Skin service returned HTTP ${resp.status}`);
      }
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Could not reach Minecraft skin servers.");
}

async function fetchPresets() {
  const data = backendMode === "browser"
    ? await callWorker("presets")
    : await (async () => {
        const resp = await fetch(apiUrl("api/presets"));
        if (!resp.ok) {
          throw new Error(`Failed to load presets (HTTP ${resp.status})`);
        }
        return resp.json();
      })();
  state.minecraftPresets = Array.isArray(data.minecraft_skins) ? data.minecraft_skins : [];
  state.studioTemplates = Array.isArray(data.studio_templates) ? data.studio_templates : [];
}

function buildMinecraftPayload(forceAutoSlim = false) {
  const mc = state.mc;
  let slimArms = null;
  if (mc.armStyle === "slim") {
    slimArms = true;
  } else if (mc.armStyle === "classic") {
    slimArms = false;
  } else if (!forceAutoSlim && mc.loadedSlimArms !== null) {
    slimArms = mc.loadedSlimArms;
  }
  const options = {
    voxel_size_mm: mc.voxelSizeMm,
    max_colors: mc.maxColors === 0 ? 0 : mc.maxColors,
    color_tolerance: mc.colorTolerance,
    custom_merges: { ...mc.customMerges },
    include_outer_layer: mc.includeOuterLayer,
    outer_layer_scale: mc.outerLayerScale,
    separate_by_color: mc.separateByColor,
    articulated_limbs: mc.articulatedLimbs,
    clearance_mm: mc.clearanceMm,
    connector_type: mc.connectorType,
    bed_size_mm: [...state.bedSizeMm],
    slim_arms: slimArms,
    material: state.dfmMaterial,
    nozzle_mm: state.dfmNozzleMm,
  };
  const payload = { options };
  if (mc.loadedUsername) {
    payload.title = mc.loadedUsername;
  }
  if (mc.customSkinBase64) {
    payload.skin_base64 = mc.customSkinBase64;
  } else {
    payload.preset_id = mc.presetId || "classic_adventurer";
  }
  return payload;
}

function buildStudioPayload() {
  const st = state.studio;
  const tmpl = state.studioTemplates.find((t) => t.id === st.templateId);
  return {
    title: tmpl ? tmpl.name : "PrintForge Studio Model",
    primitives: st.primitives.map((p) => ({ ...p, pos: [...p.pos], size: [...p.size], rot: [...p.rot] })),
    voxels: serializeVoxels(),
    voxel_size_mm: st.voxelSizeMm,
    separate_by_color: st.separateByColor,
    clearance_mm: st.clearanceMm,
    connector_type: st.connectorType,
    bed_size_mm: [...state.bedSizeMm],
    voxel_fusion: st.voxelFusion,
    material: state.dfmMaterial,
    nozzle_mm: state.dfmNozzleMm,
  };
}

async function generateMinecraft(fit = false) {
  const reqId = ++state.reqCounter;
  setLoading(true, "Generating watertight Minecraft figure...");
  try {
    const payload = buildMinecraftPayload();
    const data = backendMode === "browser"
      ? await callWorker("minecraft_generate", payload)
      : await (async () => {
          const resp = await fetch(apiUrl("api/minecraft/generate"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const json = await resp.json();
          if (!resp.ok) throw new Error(json.error || `HTTP ${resp.status}`);
          return json;
        })();
    if (reqId !== state.reqCounter) return;

    state.projects.minecraft = data;
    state.soloPartId = null;

    if (data.skin_png_base64 && !state.mc.skinDirty) {
      const dataUrl = `data:image/png;base64,${data.skin_png_base64}`;
      if (!state.mc.originalSkinDataUrl) state.mc.originalSkinDataUrl = dataUrl;
      loadDataUrlIntoSkinEditor(dataUrl);
    }

    if (state.mode === "minecraft") {
      syncViewerParts(fit, fit);
      renderInspector();
      renderPaletteMerger();
    }
  } catch (err) {
    if (reqId === state.reqCounter) {
      showToast(`Minecraft generation failed: ${err.message}`, "error", 4500);
    }
  } finally {
    if (reqId === state.reqCounter) setLoading(false);
  }
}

async function generateStudioScene(fit = false) {
  const reqId = ++state.reqCounter;
  setLoading(true, "Building manifold CAD & voxel scene...");
  try {
    const payload = buildStudioPayload();
    const data = backendMode === "browser"
      ? await callWorker("studio_generate", payload)
      : await (async () => {
          const resp = await fetch(apiUrl("api/studio/generate"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const json = await resp.json();
          if (!resp.ok) throw new Error(json.error || `HTTP ${resp.status}`);
          return json;
        })();
    if (reqId !== state.reqCounter) return;

    state.projects.studio = data;
    state.soloPartId = null;

    if (state.mode === "studio") {
      syncViewerParts(fit, fit);
      renderInspector();
    }
  } catch (err) {
    if (reqId === state.reqCounter) {
      showToast(`Studio generation failed: ${err.message}`, "error", 4500);
    }
  } finally {
    if (reqId === state.reqCounter) setLoading(false);
  }
}

function scheduleRegenerate(delayMs = 200, fit = false) {
  if (state.debounceTimer) clearTimeout(state.debounceTimer);
  state.debounceTimer = setTimeout(() => {
    if (state.mode === "minecraft") generateMinecraft(fit);
    else generateStudioScene(fit);
  }, delayMs);
}

async function exportFile(exportMode) {
  const btn = document.querySelector(`[data-export="${exportMode}"]`);
  const quickBtn = $("#quick-export-btn");
  if (btn) btn.disabled = true;
  if (quickBtn) quickBtn.disabled = true;

  const modeLabel = exportMode === "assembled"
    ? "Multi-Color .3mf"
    : exportMode === "separated"
      ? "Glue-Free Parts .3mf"
      : exportMode === "stl"
        ? "Binary .STL"
        : "Per-Color .zip Pack";
  setLoading(true, `Exporting ${modeLabel}...`);

  try {
    let body;
    if (state.mode === "minecraft") {
      const mcPayload = buildMinecraftPayload();
      const proj = state.projects.minecraft;
      body = {
        export_mode: exportMode,
        source: "minecraft",
        title: (proj && proj.title) || state.mc.presetId || "Minecraft Figure",
        ...mcPayload,
      };
    } else {
      body = {
        export_mode: exportMode,
        source: "studio",
        ...buildStudioPayload(),
      };
    }

    let blob;
    let filename;
    if (backendMode === "browser") {
      const result = await callWorker("export_3mf", body);
      blob = new Blob([result.buffer], { type: result.content_type || "application/octet-stream" });
      filename = result.filename
        || (exportMode === "color_pack_zip"
          ? "printforge_color_pack.zip"
          : exportMode === "stl"
            ? "printforge_cad_parts.stl"
            : exportMode === "separated"
              ? "printforge_snapfit_parts.3mf"
              : "printforge_assembled.3mf");
    } else {
      const resp = await fetch(apiUrl("api/export/3mf"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try {
          const errData = await resp.json();
          if (errData.error) msg = errData.error;
        } catch (_ignore) { /* keep HTTP msg */ }
        throw new Error(msg);
      }

      blob = await resp.blob();
      const cd = resp.headers.get("Content-Disposition") || "";
      const match = cd.match(/filename="([^"]+)"/i);
      filename = match
        ? match[1]
        : exportMode === "color_pack_zip"
          ? "printforge_color_pack.zip"
          : exportMode === "separated"
            ? "printforge_snapfit_parts.3mf"
            : "printforge_assembled.3mf";
    }

    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);

    const kb = Math.max(1, Math.round(blob.size / 1024));
    showToast(`Downloaded ${filename} (${kb} KB)`, "success", 3600);
  } catch (err) {
    showToast(`Export failed: ${err.message}`, "error", 4800);
  } finally {
    setLoading(false);
    if (btn) btn.disabled = false;
    if (quickBtn) quickBtn.disabled = false;
  }
}

// ---------------- Minecraft Skin Editor & Palette Merger ----------------

function clearLoadedPlayerBadge() {
  state.mc.loadedUsername = null;
  state.mc.loadedSlimArms = null;
  const badge = $("#mc-player-badge");
  if (badge) badge.classList.add("hidden");
}

function renderPlayerBadge(username, slimArms, dataUrl) {
  const badge = $("#mc-player-badge");
  const nameEl = $("#mc-player-name");
  const modelEl = $("#mc-player-model");
  const faceCanvas = $("#mc-player-face");
  if (!badge || !nameEl || !modelEl || !faceCanvas) return;

  nameEl.textContent = username;
  modelEl.textContent = slimArms ? "Slim 3px" : "Classic 4px";
  badge.classList.remove("hidden");

  const img = new Image();
  img.onload = () => {
    const ctx = faceCanvas.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, 8, 8);
    // Base head front face (8,8,8,8) + hat overlay (40,8,8,8)
    ctx.drawImage(img, 8, 8, 8, 8, 0, 0, 8, 8);
    ctx.drawImage(img, 40, 8, 8, 8, 0, 0, 8, 8);
  };
  img.src = dataUrl;
}

async function fetchMinecraftUsername() {
  const input = $("#mc-username-input");
  const btn = $("#mc-fetch-skin-btn");
  const username = (input?.value || "").trim();
  if (!username) {
    showToast("Enter a Minecraft username or UUID.", "warn", 2600);
    if (input) input.focus();
    return;
  }

  const reqId = ++state.reqCounter;
  const origLabel = btn ? btn.textContent : "Get Skin";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Fetching...";
  }
  setLoading(true, `Fetching skin for ${username}...`);

  try {
    const options = buildMinecraftPayload(true).options;
    let skin;
    let project;

    if (backendMode === "browser") {
      const fetched = await fetchSkinPngInBrowser(username);
      setLoading(true, `Building 3D figure for ${fetched.username}...`);
      project = await callWorker("minecraft_generate", {
        skin_base64: fetched.dataUrl,
        title: fetched.username,
        options,
      });
      const finalDataUrl = project.skin_png_base64
        ? `data:image/png;base64,${project.skin_png_base64}`
        : fetched.dataUrl;
      skin = {
        username: project.title || fetched.username,
        slim_arms: Boolean(project.skin_info && project.skin_info.slim_arms),
        data_url: finalDataUrl,
      };
    } else {
      const resp = await fetch(apiUrl("api/minecraft/fetch-skin"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username,
          generate: true,
          options,
          bed_size_mm: [...state.bedSizeMm],
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      skin = data.skin;
      project = data.project;
    }
    if (reqId !== state.reqCounter) return;

    state.mc.loadedUsername = skin.username;
    state.mc.loadedSlimArms = Boolean(skin.slim_arms);
    state.mc.customSkinBase64 = skin.data_url;
    state.mc.originalSkinDataUrl = skin.data_url;
    state.mc.customMerges = {};
    state.mc.mergeSourceColor = null;
    state.mc.skinDirty = false;
    state.projects.minecraft = project;
    state.soloPartId = null;

    if (input) input.value = skin.username;
    renderPlayerBadge(skin.username, state.mc.loadedSlimArms, skin.data_url);
    loadDataUrlIntoSkinEditor(skin.data_url);
    renderPresetCards();

    if (state.mode === "minecraft") {
      syncViewerParts(true, true);
      renderInspector();
      renderPaletteMerger();
    }
    showToast(`Loaded skin for ${skin.username} (${skin.slim_arms ? "Slim 3px" : "Classic 4px"})`, "success", 3200);
  } catch (err) {
    if (reqId === state.reqCounter) {
      showToast(err.message || "Failed to fetch Minecraft skin.", "error", 4800);
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = origLabel;
    }
    if (reqId === state.reqCounter) setLoading(false);
  }
}

function renderPresetCards() {
  const grid = $("#preset-grid");
  if (!grid) return;
  grid.innerHTML = "";
  for (const p of state.minecraftPresets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `preset-card${!state.mc.customSkinBase64 && state.mc.presetId === p.id ? " active" : ""}`;
    btn.innerHTML = `
      <img class="preset-thumb" src="${escapeHtml(p.data_url)}" alt="${escapeHtml(p.name)}" />
      <div class="preset-meta">
        <span class="preset-name">${escapeHtml(p.name)}</span>
        <span class="preset-badge">${p.slim_arms ? "Slim 3px" : "Classic 4px"}</span>
      </div>
    `;
    btn.addEventListener("click", () => {
      clearLoadedPlayerBadge();
      state.mc.presetId = p.id;
      state.mc.customSkinBase64 = null;
      state.mc.originalSkinDataUrl = p.data_url;
      state.mc.customMerges = {};
      state.mc.mergeSourceColor = null;
      state.mc.skinDirty = false;
      loadDataUrlIntoSkinEditor(p.data_url);
      renderPresetCards();
      generateMinecraft(true);
    });
    grid.appendChild(btn);
  }
}

function loadDataUrlIntoSkinEditor(dataUrl) {
  const img = new Image();
  img.onload = () => {
    skinDataCtx.clearRect(0, 0, 64, 64);
    skinDataCtx.imageSmoothingEnabled = false;
    skinDataCtx.drawImage(img, 0, 0, 64, 64);
    redrawSkinEditorCanvas();
  };
  img.src = dataUrl;
}

function redrawSkinEditorCanvas() {
  const canvas = $("#skin-editor-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, 64, 64);
  ctx.drawImage(skinDataCanvas, 0, 0);

  if (state.mc.showUvOverlay) {
    ctx.save();
    ctx.lineWidth = 0.35;
    for (const r of UV_REGIONS) {
      ctx.strokeStyle = r.color;
      ctx.strokeRect(r.x + 0.18, r.y + 0.18, r.w - 0.36, r.h - 0.36);
    }
    ctx.restore();
  }
}

function getSkinPixelCoords(evt) {
  const canvas = $("#skin-editor-canvas");
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor(((evt.clientX - rect.left) / rect.width) * 64);
  const y = Math.floor(((evt.clientY - rect.top) / rect.height) * 64);
  if (x < 0 || x > 63 || y < 0 || y > 63) return null;
  return [x, y];
}

function applySkinToolAt(x, y) {
  const tool = state.mc.skinTool;
  if (tool === "eyedropper") {
    const px = skinDataCtx.getImageData(x, y, 1, 1).data;
    if (px[3] > 0) {
      const hex = `#${[px[0], px[1], px[2]].map((c) => c.toString(16).padStart(2, "0")).join("").toUpperCase()}`;
      state.mc.skinBrushColor = hex;
      $("#skin-brush-color").value = hex.toLowerCase();
      $("#skin-brush-hex").textContent = hex;
      state.mc.skinTool = "paint";
      syncSegmented("#skin-tool-group", "data-skintool", "paint");
    }
    return;
  }
  if (tool === "erase") {
    skinDataCtx.clearRect(x, y, 1, 1);
  } else {
    skinDataCtx.fillStyle = state.mc.skinBrushColor;
    skinDataCtx.fillRect(x, y, 1, 1);
  }
  state.mc.skinDirty = true;
  redrawSkinEditorCanvas();
}

function updateOuterScaleReadout() {
  const scale = state.mc.outerLayerScale;
  const el = $("#mc-outer-scale-readout");
  if (el) {
    el.textContent = `${Math.round(scale * 100)}% (${(scale * state.mc.voxelSizeMm).toFixed(2)} mm)`;
  }
  const row = $("#mc-outer-scale-row");
  const slider = $("#mc-outer-scale");
  if (row) row.classList.toggle("hidden", !state.mc.includeOuterLayer);
  if (slider) slider.disabled = !state.mc.includeOuterLayer;
}

function updateColorToleranceReadout() {
  const v = state.mc.colorTolerance;
  const el = $("#mc-color-tolerance-readout");
  if (!el) return;
  if (v <= 0) el.textContent = "0 (Exact)";
  else if (v <= 18) el.textContent = `${v} (Fine)`;
  else if (v <= 38) el.textContent = `${v} (Smart)`;
  else el.textContent = `${v} (Strong)`;
}

function updateMaxColorsReadout() {
  const val = state.mc.maxColors;
  const el = $("#mc-max-colors-readout");
  if (!el) return;
  if (val === 0) {
    el.textContent = state.mc.colorTolerance > 0 ? "Auto" : "Exact";
  } else {
    el.textContent = `${val} max`;
  }
}

function renderPaletteMerger() {
  const list = $("#palette-merger-list");
  const hint = $("#palette-merge-hint");
  const chipsWrap = $("#active-merges-wrap");
  if (!list) return;

  const project = state.projects.minecraft;
  const palette = (project && project.palette) || [];
  list.innerHTML = "";

  if (palette.length === 0) {
    list.innerHTML = '<div class="muted-note">Generate a skin to inspect filament colors.</div>';
  } else {
    if (hint) {
      hint.textContent = state.mc.mergeSourceColor
        ? `Select destination swatch to merge ${state.mc.mergeSourceColor} into (or click again to cancel).`
        : "Click a swatch to merge it into another filament color.";
    }

    for (const item of palette) {
      const hex = normalizeHex(item.color);
      const isSource = state.mc.mergeSourceColor === hex;
      const row = document.createElement("div");
      row.className = `merger-row${isSource ? " merge-source" : ""}`;
      const pxInfo = item.pixel_count != null ? `${item.pixel_count} px` : "";
      row.innerHTML = `
        <span class="merger-swatch" style="background:${hex}"></span>
        <div class="merger-info">
          <span class="merger-name">${escapeHtml(item.color_name || hex)}</span>
          <span class="merger-sub">${hex}${pxInfo ? ` • ${pxInfo}` : ""}</span>
        </div>
        <span class="merger-action">${isSource ? "Source" : state.mc.mergeSourceColor ? "Merge Here" : "Merge"}</span>
      `;
      row.addEventListener("click", () => {
        if (!state.mc.mergeSourceColor) {
          state.mc.mergeSourceColor = hex;
          renderPaletteMerger();
          return;
        }
        if (state.mc.mergeSourceColor === hex) {
          state.mc.mergeSourceColor = null;
          renderPaletteMerger();
          return;
        }
        state.mc.customMerges[state.mc.mergeSourceColor] = hex;
        const fromHex = state.mc.mergeSourceColor;
        state.mc.mergeSourceColor = null;
        showToast(`Merged ${fromHex} → ${hex}`, "info", 2200);
        generateMinecraft(false);
      });
      list.appendChild(row);
    }
  }

  // Render active merge chips
  if (chipsWrap) {
    const entries = Object.entries(state.mc.customMerges);
    chipsWrap.innerHTML = "";
    chipsWrap.classList.toggle("hidden", entries.length === 0);
    for (const [fromHex, toHex] of entries) {
      const chip = document.createElement("span");
      chip.className = "merge-chip";
      chip.innerHTML = `
        <span class="chip-dot" style="background:${normalizeHex(fromHex)}"></span>
        <span>${normalizeHex(fromHex)}→${normalizeHex(toHex)}</span>
        <span class="chip-dot" style="background:${normalizeHex(toHex)}"></span>
        <button type="button" title="Remove merge">&times;</button>
      `;
      chip.querySelector("button").addEventListener("click", () => {
        delete state.mc.customMerges[fromHex];
        generateMinecraft(false);
      });
      chipsWrap.appendChild(chip);
    }
  }
}

function handleSkinFileUpload(file) {
  if (!file) return;
  if (!file.type.includes("png") && !file.name.toLowerCase().endsWith(".png")) {
    showToast("Please upload a .png Minecraft skin file.", "warn");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    clearLoadedPlayerBadge();
    const dataUrl = String(reader.result || "");
    state.mc.customSkinBase64 = dataUrl;
    state.mc.originalSkinDataUrl = dataUrl;
    state.mc.customMerges = {};
    state.mc.mergeSourceColor = null;
    state.mc.skinDirty = false;
    loadDataUrlIntoSkinEditor(dataUrl);
    renderPresetCards();
    showToast(`Loaded skin: ${file.name}`, "success", 2400);
    generateMinecraft(true);
  };
  reader.readAsDataURL(file);
}

// ---------------- CAD & Voxel Studio ----------------

function populateTemplateSelect() {
  const select = $("#studio-template-select");
  if (!select) return;
  select.innerHTML = "";
  for (const t of state.studioTemplates) {
    const opt = document.createElement("option");
    opt.value = t.id;
    opt.textContent = t.name;
    select.appendChild(opt);
  }
  if (state.studioTemplates.length > 0) {
    const found = state.studioTemplates.find((t) => t.id === state.studio.templateId);
    state.studio.templateId = found ? found.id : state.studioTemplates[0].id;
    select.value = state.studio.templateId;
    const desc = $("#template-desc");
    if (desc) {
      const active = state.studioTemplates.find((t) => t.id === state.studio.templateId);
      desc.textContent = active ? active.description : "";
    }
  }
}

function loadStudioTemplate(templateId, shouldGenerate = true) {
  const tmpl = state.studioTemplates.find((t) => t.id === templateId) || state.studioTemplates[0];
  if (!tmpl) return;
  state.studio.templateId = tmpl.id;
  state.studio.primitives = (tmpl.primitives || []).map((p, idx) => ({
    id: p.id || `prim_${idx + 1}`,
    type: p.type || "box",
    name: p.name || `${p.type || "Part"} ${idx + 1}`,
    color: normalizeHex(p.color || "#06B6D4"),
    pos: Array.isArray(p.pos) ? [...p.pos] : [0, 0, 10],
    size: Array.isArray(p.size) ? [...p.size] : [20, 20, 20],
    rot: Array.isArray(p.rot) ? [...p.rot] : [0, 0, 0],
  }));
  state.studio.voxels = new Map();
  for (const v of tmpl.voxels || []) {
    state.studio.voxels.set(voxelKey(v.x, v.y, v.z), normalizeHex(v.color || "#06B6D4"));
  }
  state.studio.voxelSizeMm = Number(tmpl.voxel_size_mm) || 2.5;
  $("#studio-voxel-size").value = String(state.studio.voxelSizeMm);
  $("#studio-voxel-size-readout").textContent = `${state.studio.voxelSizeMm.toFixed(1)} mm`;
  state.studio.selectedPrimId = state.studio.primitives[0]?.id || null;
  state.studio.boxStart = null;
  state.studio.primSeq = state.studio.primitives.length + 1;

  const desc = $("#template-desc");
  if (desc) desc.textContent = tmpl.description || "";
  renderPrimitiveList();
  renderPrimitiveInspector();
  updateVoxelCountBadge();

  if (shouldGenerate) generateStudioScene(true);
}

function addPrimitive(type) {
  const def = SHAPE_DEFAULTS[type] || SHAPE_DEFAULTS.box;
  const idx = state.studio.primSeq++;
  const prim = {
    id: `${type}_${idx}_${Date.now().toString(36).slice(-3)}`,
    type,
    name: `${def.name} ${idx}`,
    color: def.color,
    pos: [0, 0, def.size[2] * 0.5],
    size: [...def.size],
    rot: [0, 0, 0],
  };
  state.studio.primitives.push(prim);
  state.studio.selectedPrimId = prim.id;
  renderPrimitiveList();
  renderPrimitiveInspector();
  generateStudioScene(false);
}

function renderPrimitiveList() {
  const list = $("#primitive-list");
  const badge = $("#prim-count-badge");
  if (!list) return;
  if (badge) badge.textContent = String(state.studio.primitives.length);
  list.innerHTML = "";

  if (state.studio.primitives.length === 0) {
    list.innerHTML = '<div class="muted-note">No primitives yet. Add a shape above or load a template.</div>';
    return;
  }

  for (const p of state.studio.primitives) {
    const row = document.createElement("div");
    row.className = `item-row${p.id === state.studio.selectedPrimId ? " selected" : ""}`;
    row.innerHTML = `
      <span class="item-dot" style="background:${normalizeHex(p.color)}"></span>
      <span class="item-name">${escapeHtml(p.name)}</span>
      <span class="item-type">${escapeHtml(p.type)}</span>
    `;
    row.addEventListener("click", () => {
      state.studio.selectedPrimId = p.id;
      if (viewer) viewer.setSelectedPart(p.id);
      renderPrimitiveList();
      renderPrimitiveInspector();
    });
    list.appendChild(row);
  }
}

function renderPrimitiveInspector() {
  const empty = $("#prim-inspector-empty");
  const fields = $("#prim-inspector-fields");
  const typeBadge = $("#prim-sel-type");
  const prim = state.studio.primitives.find((p) => p.id === state.studio.selectedPrimId);

  if (!prim) {
    empty.classList.remove("hidden");
    fields.classList.add("hidden");
    typeBadge.textContent = "None";
    return;
  }
  empty.classList.add("hidden");
  fields.classList.remove("hidden");
  typeBadge.textContent = prim.type;

  $("#prim-name").value = prim.name;
  $("#prim-color").value = normalizeHex(prim.color).toLowerCase();
  $("#prim-color-hex").textContent = normalizeHex(prim.color);
  $("#prim-pos-x").value = prim.pos[0];
  $("#prim-pos-y").value = prim.pos[1];
  $("#prim-pos-z").value = prim.pos[2];
  $("#prim-size-x").value = prim.size[0];
  $("#prim-size-y").value = prim.size[1];
  $("#prim-size-z").value = prim.size[2];
  $("#prim-rot-x").value = prim.rot[0];
  $("#prim-rot-y").value = prim.rot[1];
  $("#prim-rot-z").value = prim.rot[2];
}

function renderVoxelPalette() {
  const wrap = $("#voxel-palette");
  if (!wrap) return;
  wrap.innerHTML = "";
  for (const hex of VOXEL_DEFAULT_PALETTE) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `swatch-btn${normalizeHex(state.studio.voxelColor) === hex ? " active" : ""}`;
    btn.style.background = hex;
    btn.title = hex;
    btn.addEventListener("click", () => {
      state.studio.voxelColor = hex;
      $("#voxel-custom-color").value = hex.toLowerCase();
      $("#voxel-color-hex").textContent = hex;
      renderVoxelPalette();
    });
    wrap.appendChild(btn);
  }
}

function updateVoxelCountBadge() {
  const badge = $("#voxel-count-badge");
  if (badge) {
    const n = state.studio.voxels.size;
    badge.textContent = `${n} voxel${n === 1 ? "" : "s"}`;
  }
}

function updateVoxelToolHint() {
  const hint = $("#voxel-tool-hint");
  if (!hint) return;
  switch (state.studio.voxelTool) {
    case "add":
      hint.textContent = "Click any voxel face or the build plate in 3D to add a voxel.";
      break;
    case "paint":
      hint.textContent = "Click an existing voxel face to recolor it.";
      break;
    case "erase":
      hint.textContent = "Click an existing voxel to remove it.";
      break;
    case "box":
      hint.textContent = state.studio.boxStart
        ? `Start (${state.studio.boxStart.join(", ")}) set. Click opposite corner to fill.`
        : "Click start corner in 3D, then opposite corner to fill a solid box.";
      break;
  }
}

// ---------------- Right Inspector Rendering ----------------

function renderInspector() {
  const project = getActiveProject();
  const badge = $("#manifold-badge");
  const badgeText = $("#manifold-badge-text");
  const bboxEl = $("#metric-bbox");
  const partsEl = $("#metric-parts");
  const volEl = $("#metric-volume");
  const wtEstEl = $("#metric-weight-est");
  const wtSolidEl = $("#metric-weight-solid");
  const wtEstLbl = $("#metric-weight-est-label");
  const wtSolidLbl = $("#metric-weight-solid-label");
  const dfmPill = $("#dfm-status-pill");
  const dfmSupportEl = $("#dfm-support-free");
  const dfmWallEl = $("#dfm-min-wall");
  const dfmWarnEl = $("#dfm-warnings");
  const connTotalEl = $("#metric-connector-total");
  const connListEl = $("#connector-breakdown");

  if (!project || !project.printability) {
    badge.className = "manifold-badge manifold-pending";
    badgeText.textContent = "No model loaded";
    bboxEl.textContent = "—";
    partsEl.textContent = "—";
    volEl.textContent = "—";
    wtEstEl.textContent = "—";
    wtSolidEl.textContent = "—";
    if (wtEstLbl) wtEstLbl.textContent = `Est. ${state.dfmMaterial} (2W / 15%)`;
    if (wtSolidLbl) wtSolidLbl.textContent = `Solid ${state.dfmMaterial}`;
    if (dfmPill) { dfmPill.className = "dfm-pill dfm-pending"; dfmPill.textContent = "—"; }
    if (dfmSupportEl) dfmSupportEl.textContent = "—";
    if (dfmWallEl) dfmWallEl.textContent = "—";
    if (dfmWarnEl) { dfmWarnEl.innerHTML = ""; dfmWarnEl.classList.add("hidden"); }
    connTotalEl.textContent = "0";
    connListEl.innerHTML = '<div class="muted-note">No connectors generated yet.</div>';
    renderPartsTree();
    return;
  }

  const pr = project.printability;
  if (pr.is_watertight) {
    badge.className = "manifold-badge manifold-ok";
    badgeText.textContent = "100% Watertight 2-Manifold";
  } else {
    badge.className = "manifold-badge manifold-warn";
    badgeText.textContent = `Check Mesh (${pr.boundary_edges} boundary, ${pr.non_manifold_edges} non-manifold)`;
  }

  const mat = pr.material || state.dfmMaterial || "PLA";
  const [bw, bd, bh] = pr.bbox_mm || [0, 0, 0];
  bboxEl.textContent = `${bw.toFixed(1)} × ${bd.toFixed(1)} × ${bh.toFixed(1)} mm`;
  partsEl.textContent = `${pr.part_count} (${pr.color_count} colors)`;
  volEl.textContent = `${(pr.total_volume_cm3 || 0).toFixed(1)} cm³`;
  const walls = pr.outer_walls ?? 2;
  const infill = pr.infill_pct ?? 15;
  if (wtEstLbl) {
    wtEstLbl.textContent = `Est. ${mat} (${walls}W / ${infill}%)`;
    wtEstLbl.title = `${walls} outer walls + ${infill}% infill (${(pr.nozzle_mm || state.dfmNozzleMm).toFixed(2)} mm nozzle)`;
  }
  if (wtSolidLbl) wtSolidLbl.textContent = `Solid ${mat}`;
  wtEstEl.textContent = `${(pr.estimated_weight_g || 0).toFixed(1)} g`;
  wtSolidEl.textContent = `${(pr.solid_weight_g || 0).toFixed(1)} g`;

  // Additive DFM Check
  const dfm = pr.dfm;
  if (dfm && dfmPill && dfmSupportEl && dfmWallEl && dfmWarnEl) {
    const status = String(dfm.dfm_status || "pass").toLowerCase();
    dfmPill.className = `dfm-pill dfm-${status === "warning" ? "warning" : status === "advisory" ? "advisory" : "pass"}`;
    dfmPill.textContent = status === "warning" ? "Warning" : status === "advisory" ? "Advisory" : "DFM Pass";
    dfmSupportEl.textContent = `${dfm.support_free_parts}/${dfm.total_parts} (${dfm.support_free_pct}%)`;
    dfmWallEl.textContent = `≥ ${Number(dfm.min_wall_target_mm).toFixed(2)} mm (3× nozzle)`;
    const warnings = Array.isArray(dfm.warnings) ? dfm.warnings : [];
    dfmWarnEl.innerHTML = "";
    if (warnings.length > 0) {
      for (const msg of warnings.slice(0, 8)) {
        const li = document.createElement("li");
        li.textContent = msg;
        dfmWarnEl.appendChild(li);
      }
      dfmWarnEl.classList.remove("hidden");
    } else {
      dfmWarnEl.classList.add("hidden");
    }
  }

  // Connectors breakdown
  const counts = (pr.connector_pairs_by_type && Object.keys(pr.connector_pairs_by_type).length > 0)
    ? pr.connector_pairs_by_type
    : (pr.connector_counts || {});
  const entries = Object.entries(counts);
  const totalPairs = pr.total_connector_pairs || pr.total_connectors || 0;
  connTotalEl.textContent = String(totalPairs);

  if (entries.length === 0) {
    connListEl.innerHTML = '<div class="muted-note">Single solid / no separate snap-fit joints needed.</div>';
  } else {
    connListEl.innerHTML = "";
    for (const [type, count] of entries) {
      const pill = document.createElement("span");
      pill.className = "conn-pill";
      pill.innerHTML = `<strong>${count}</strong> ${escapeHtml(formatConnectorLabel(type))}`;
      connListEl.appendChild(pill);
    }
  }

  renderPartsTree();
}

function renderPartsTree() {
  const tree = $("#parts-tree");
  const clearSoloBtn = $("#clear-solo-btn");
  if (!tree) return;
  clearSoloBtn.classList.toggle("hidden", !state.soloPartId && state.hiddenColors.size === 0);

  const project = getActiveProject();
  if (!project) {
    tree.innerHTML = '<div class="muted-note">No parts yet.</div>';
    return;
  }
  const parts = state.viewMode === "print_bed"
    ? (project.print_bed_parts || [])
    : (project.assembled_parts || []);

  // Group by color
  const groups = new Map();
  for (const part of parts) {
    const col = normalizeHex(part.color);
    if (!groups.has(col)) {
      groups.set(col, {
        color: col,
        colorName: part.color_name || col,
        parts: [],
      });
    }
    groups.get(col).parts.push(part);
  }

  tree.innerHTML = "";
  for (const grp of groups.values()) {
    const isHidden = state.hiddenColors.has(grp.color);
    const isCollapsed = state.collapsedColors.has(grp.color);

    const card = document.createElement("div");
    card.className = "color-group";

    const header = document.createElement("div");
    header.className = "color-group-header";
    header.innerHTML = `
      <span class="group-swatch" style="background:${grp.color}"></span>
      <span class="group-title">${escapeHtml(grp.colorName)}</span>
      <span class="group-count">${grp.parts.length}</span>
      <button type="button" class="eye-btn${isHidden ? " hidden-color" : ""}" title="${isHidden ? "Show color" : "Hide color"}">
        <svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8">
          ${isHidden
            ? '<path d="M3 3l14 14M8.5 8.6a2.5 2.5 0 0 0 3 3M2.5 10s3-5 7.5-5c1.3 0 2.5.4 3.5 1M17.5 10s-1.2 2-3.2 3.4" stroke-linecap="round"/>'
            : '<path d="M2.5 10s3-5 7.5-5 7.5 5 7.5 5-3 5-7.5 5-7.5-5-7.5-5Z"/><circle cx="10" cy="10" r="2.3"/>'}
        </svg>
      </button>
    `;

    header.addEventListener("click", (e) => {
      if (e.target.closest(".eye-btn")) return;
      if (state.collapsedColors.has(grp.color)) state.collapsedColors.delete(grp.color);
      else state.collapsedColors.add(grp.color);
      renderPartsTree();
    });

    header.querySelector(".eye-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.hiddenColors.has(grp.color)) state.hiddenColors.delete(grp.color);
      else state.hiddenColors.add(grp.color);
      if (viewer) viewer.setHiddenColors(state.hiddenColors);
      renderPartsTree();
    });

    card.appendChild(header);

    if (!isCollapsed) {
      const list = document.createElement("div");
      list.className = "color-group-parts";
      for (const part of grp.parts) {
        const row = document.createElement("div");
        const isActive = state.soloPartId === part.part_id;
        row.className = `part-row${isActive ? " active" : ""}`;
        const volCm3 = (Number(part.volume_mm3) || 0) / 1000;
        row.innerHTML = `
          <span class="part-row-name">${escapeHtml(part.name || part.part_id)}</span>
          <span class="part-row-vol">${volCm3.toFixed(1)}cm³</span>
        `;
        row.addEventListener("click", () => {
          if (state.soloPartId === part.part_id) state.soloPartId = null;
          else state.soloPartId = part.part_id;
          if (viewer) viewer.setSoloPart(state.soloPartId);
          renderPartsTree();
        });
        row.addEventListener("dblclick", () => {
          state.soloPartId = null;
          if (viewer) viewer.setSoloPart(null);
          renderPartsTree();
        });
        list.appendChild(row);
      }
      card.appendChild(list);
    }

    tree.appendChild(card);
  }
}

// ---------------- UI Helpers & Event Wiring ----------------

function syncSegmented(containerSel, attrName, value) {
  const container = $(containerSel);
  if (!container) return;
  for (const btn of container.querySelectorAll("button")) {
    btn.classList.toggle("active", btn.getAttribute(attrName) === value);
  }
}

function setExplodePercent(pct, updateViewMode = true) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  state.explodePct = clamped;
  $("#explode-slider").value = String(clamped);
  $("#explode-readout").textContent = `${clamped}%`;
  if (viewer) viewer.setExplodeFactor(clamped / 100);
  if (updateViewMode && clamped > 0 && state.viewMode === "assembled") {
    state.viewMode = "exploded";
    syncSegmented("#viewport-mode-group", "data-viewmode", "exploded");
    $("#explode-hud").classList.add("highlighted");
  }
  const project = getActiveProject();
  const count = project
    ? (state.viewMode === "print_bed" ? project.print_bed_parts : project.assembled_parts).length
    : 0;
  updateViewportPill(count);
}

function stopExplodeAnimation() {
  if (state.explodeAnimId !== null) {
    cancelAnimationFrame(state.explodeAnimId);
    state.explodeAnimId = null;
  }
}

function toggleExplodeAnimation() {
  if (state.explodeAnimId !== null) {
    stopExplodeAnimation();
    return;
  }
  if (state.viewMode === "print_bed") {
    state.viewMode = "exploded";
    syncSegmented("#viewport-mode-group", "data-viewmode", "exploded");
    syncViewerParts(true);
  }
  let dir = state.explodePct >= 95 ? -1 : 1;
  const step = () => {
    const next = state.explodePct + dir * 2;
    if (next >= 100) {
      setExplodePercent(100, true);
      state.explodeAnimId = null;
      return;
    }
    if (next <= 0) {
      setExplodePercent(0, false);
      state.explodeAnimId = null;
      return;
    }
    setExplodePercent(next, true);
    state.explodeAnimId = requestAnimationFrame(step);
  };
  state.explodeAnimId = requestAnimationFrame(step);
}

function bindEvents() {
  // Top mode tabs
  for (const tab of $$(".mode-tab")) {
    tab.addEventListener("click", () => {
      const next = tab.getAttribute("data-mode");
      if (next === state.mode) return;
      state.mode = next;
      state.soloPartId = null;
      state.hiddenColors.clear();
      for (const t of $$(".mode-tab")) {
        const active = t.getAttribute("data-mode") === next;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      }
      $("#panel-minecraft").classList.toggle("hidden", next !== "minecraft");
      $("#panel-studio").classList.toggle("hidden", next !== "studio");
      if (viewer) viewer.setHoverBox(null);

      if (next === "studio" && !state.projects.studio) {
        if (state.studio.primitives.length === 0 && state.studio.voxels.size === 0 && state.studioTemplates.length > 0) {
          loadStudioTemplate(state.studio.templateId, true);
        } else {
          generateStudioScene(true);
        }
      } else {
        syncViewerParts(true);
        renderInspector();
      }
    });
  }

  // Viewport mode pills
  for (const btn of $$("#viewport-mode-group .seg-btn")) {
    btn.addEventListener("click", () => {
      stopExplodeAnimation();
      const mode = btn.getAttribute("data-viewmode");
      state.viewMode = mode;
      syncSegmented("#viewport-mode-group", "data-viewmode", mode);
      $("#explode-hud").classList.toggle("highlighted", mode === "exploded");
      if (mode === "exploded" && state.explodePct < 10) {
        setExplodePercent(65, false);
      } else if (mode === "assembled") {
        setExplodePercent(0, false);
      }
      syncViewerParts(true);
      renderPartsTree();
    });
  }

  // Bed size selector
  $("#bed-size-select").addEventListener("change", (e) => {
    const [w, d] = e.target.value.split(",").map(Number);
    state.bedSizeMm = [w || 220, d || 220];
    if (viewer) viewer.setBedSize(state.bedSizeMm);
    scheduleRegenerate(50);
  });

  // Quick export
  $("#quick-export-btn").addEventListener("click", () => exportFile("separated"));

  // Export buttons
  for (const btn of $$("[data-export]")) {
    btn.addEventListener("click", () => exportFile(btn.getAttribute("data-export")));
  }

  // Camera HUD
  for (const btn of $$("[data-cam]")) {
    btn.addEventListener("click", () => {
      if (!viewer) return;
      const cam = btn.getAttribute("data-cam");
      if (cam === "fit") viewer.fitToScene();
      else viewer.setCameraPreset(cam);
    });
  }

  $("#wireframe-toggle").addEventListener("click", (e) => {
    state.wireframe = !state.wireframe;
    e.currentTarget.classList.toggle("active", state.wireframe);
    if (viewer) viewer.setWireframe(state.wireframe);
  });

  // Explode slider HUD
  $("#explode-slider").addEventListener("input", (e) => {
    stopExplodeAnimation();
    setExplodePercent(Number(e.target.value), true);
  });
  $("#explode-play-btn").addEventListener("click", toggleExplodeAnimation);
  $("#explode-reset-btn").addEventListener("click", () => {
    stopExplodeAnimation();
    setExplodePercent(0, false);
    if (state.viewMode === "exploded") {
      state.viewMode = "assembled";
      syncSegmented("#viewport-mode-group", "data-viewmode", "assembled");
      $("#explode-hud").classList.remove("highlighted");
      syncViewerParts(true);
    }
  });

  // Clear solo/hidden colors
  $("#clear-solo-btn").addEventListener("click", () => {
    state.soloPartId = null;
    state.hiddenColors.clear();
    if (viewer) {
      viewer.setSoloPart(null);
      viewer.setHiddenColors(state.hiddenColors);
    }
    renderPartsTree();
  });

  // ---- Minecraft controls ----
  const usernameForm = $("#mc-username-form");
  const usernameInput = $("#mc-username-input");
  const fetchSkinBtn = $("#mc-fetch-skin-btn");
  if (usernameForm) {
    usernameForm.addEventListener("submit", (e) => {
      e.preventDefault();
      fetchMinecraftUsername();
    });
  } else if (fetchSkinBtn) {
    fetchSkinBtn.addEventListener("click", () => fetchMinecraftUsername());
  }
  if (usernameInput) {
    usernameInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        fetchMinecraftUsername();
      }
    });
  }

  const dropzone = $("#skin-dropzone");
  const fileInput = $("#skin-file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) handleSkinFileUpload(fileInput.files[0]);
    fileInput.value = "";
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSkinFileUpload(e.dataTransfer.files[0]);
    }
  });

  // 2D Skin Editor
  const skinCanvas = $("#skin-editor-canvas");
  let isPaintingSkin = false;
  skinCanvas.addEventListener("pointerdown", (e) => {
    isPaintingSkin = true;
    skinCanvas.setPointerCapture(e.pointerId);
    const pt = getSkinPixelCoords(e);
    if (pt) applySkinToolAt(pt[0], pt[1]);
  });
  skinCanvas.addEventListener("pointermove", (e) => {
    if (!isPaintingSkin || state.mc.skinTool === "eyedropper") return;
    const pt = getSkinPixelCoords(e);
    if (pt) applySkinToolAt(pt[0], pt[1]);
  });
  skinCanvas.addEventListener("pointerup", (e) => {
    isPaintingSkin = false;
    try { skinCanvas.releasePointerCapture(e.pointerId); } catch (_err) { /* ignore */ }
  });
  $("#skin-uv-overlay").addEventListener("change", (e) => {
    state.mc.showUvOverlay = e.target.checked;
    redrawSkinEditorCanvas();
  });
  for (const btn of $$("#skin-tool-group .seg-btn")) {
    btn.addEventListener("click", () => {
      state.mc.skinTool = btn.getAttribute("data-skintool");
      syncSegmented("#skin-tool-group", "data-skintool", state.mc.skinTool);
    });
  }
  $("#skin-brush-color").addEventListener("input", (e) => {
    const hex = normalizeHex(e.target.value);
    state.mc.skinBrushColor = hex;
    $("#skin-brush-hex").textContent = hex;
  });
  $("#apply-skin-edits-btn").addEventListener("click", () => {
    state.mc.customSkinBase64 = skinDataCanvas.toDataURL("image/png");
    state.mc.skinDirty = false;
    renderPresetCards();
    showToast("Applied 2D skin edits.", "success", 1800);
    generateMinecraft(false);
  });
  $("#reset-skin-btn").addEventListener("click", () => {
    state.mc.skinDirty = false;
    state.mc.customMerges = {};
    state.mc.mergeSourceColor = null;
    if (state.mc.originalSkinDataUrl) {
      loadDataUrlIntoSkinEditor(state.mc.originalSkinDataUrl);
      if (state.mc.customSkinBase64) state.mc.customSkinBase64 = state.mc.originalSkinDataUrl;
    }
    generateMinecraft(false);
  });

  // Minecraft sliders & toggles
  $("#mc-color-tolerance").addEventListener("input", (e) => {
    state.mc.colorTolerance = Number(e.target.value);
    updateColorToleranceReadout();
    updateMaxColorsReadout();
    scheduleRegenerate(260);
  });
  $("#mc-max-colors").addEventListener("input", (e) => {
    let val = Number(e.target.value);
    if (val === 1) val = 2; // avoid meaningless 1-color snap
    state.mc.maxColors = val;
    updateMaxColorsReadout();
    scheduleRegenerate(260);
  });
  $("#mc-outer-layer").addEventListener("change", (e) => {
    state.mc.includeOuterLayer = e.target.checked;
    updateOuterScaleReadout();
    generateMinecraft(false);
  });
  $("#mc-outer-scale").addEventListener("input", (e) => {
    state.mc.outerLayerScale = Number(e.target.value);
    updateOuterScaleReadout();
    scheduleRegenerate(200);
  });
  $("#mc-separate-color").addEventListener("change", (e) => {
    state.mc.separateByColor = e.target.checked;
    generateMinecraft(false);
  });
  $("#mc-articulated").addEventListener("change", (e) => {
    state.mc.articulatedLimbs = e.target.checked;
    generateMinecraft(false);
  });
  for (const btn of $$("#mc-arm-style-group .seg-btn")) {
    btn.addEventListener("click", () => {
      state.mc.armStyle = btn.getAttribute("data-arms");
      syncSegmented("#mc-arm-style-group", "data-arms", state.mc.armStyle);
      generateMinecraft(false);
    });
  }
  $("#mc-voxel-scale").addEventListener("input", (e) => {
    const heightMm = Math.max(50, Math.min(350, Number(e.target.value) || 80));
    state.mc.voxelSizeMm = heightMm / 32.0;
    $("#mc-voxel-scale-readout").textContent = `${Math.round(heightMm)} mm (${state.mc.voxelSizeMm.toFixed(2)} mm/px)`;
    updateOuterScaleReadout();
    scheduleRegenerate(260, true);
  });
  $("#mc-connector-type").addEventListener("change", (e) => {
    state.mc.connectorType = e.target.value;
    generateMinecraft(false);
  });
  const syncMcClearance = (val) => {
    const c = Math.max(0.05, Math.min(0.8, Number(val) || 0.2));
    state.mc.clearanceMm = c;
    $("#mc-clearance").value = c.toFixed(2);
    for (const pill of $$("[data-mc-clearance]")) {
      pill.classList.toggle("active", Math.abs(Number(pill.getAttribute("data-mc-clearance")) - c) < 0.005);
    }
    scheduleRegenerate(200);
  };
  $("#mc-clearance").addEventListener("change", (e) => syncMcClearance(e.target.value));
  for (const pill of $$("[data-mc-clearance]")) {
    pill.addEventListener("click", () => syncMcClearance(pill.getAttribute("data-mc-clearance")));
  }

  // ---- Studio sub-tabs ----
  for (const sub of $$(".subtab")) {
    sub.addEventListener("click", () => {
      const next = sub.getAttribute("data-subtab");
      state.studioSubtab = next;
      for (const s of $$(".subtab")) s.classList.toggle("active", s.getAttribute("data-subtab") === next);
      $("#subtab-primitives").classList.toggle("hidden", next !== "primitives");
      $("#subtab-voxels").classList.toggle("hidden", next !== "voxels");
      state.studio.boxStart = null;
      if (viewer) viewer.setHoverBox(null);
      updateVoxelToolHint();
    });
  }

  // Templates
  $("#studio-template-select").addEventListener("change", (e) => {
    const t = state.studioTemplates.find((x) => x.id === e.target.value);
    $("#template-desc").textContent = t ? t.description : "";
  });
  $("#load-template-btn").addEventListener("click", () => {
    loadStudioTemplate($("#studio-template-select").value, true);
  });

  // Add primitive shapes
  for (const btn of $$("[data-shape]")) {
    btn.addEventListener("click", () => addPrimitive(btn.getAttribute("data-shape")));
  }

  // Primitive inspector fields
  const updateSelectedPrim = (fn, immediate = false) => {
    const prim = state.studio.primitives.find((p) => p.id === state.studio.selectedPrimId);
    if (!prim) return;
    fn(prim);
    renderPrimitiveList();
    if (immediate) generateStudioScene(false);
    else scheduleRegenerate(200);
  };
  $("#prim-name").addEventListener("input", (e) => updateSelectedPrim((p) => { p.name = e.target.value; }));
  $("#prim-color").addEventListener("input", (e) => {
    const hex = normalizeHex(e.target.value);
    $("#prim-color-hex").textContent = hex;
    updateSelectedPrim((p) => { p.color = hex; });
  });
  const bindVec3 = (ids, prop, minVal = -Infinity) => {
    ids.forEach((id, axis) => {
      $(id).addEventListener("change", (e) => {
        const val = Math.max(minVal, Number(e.target.value) || 0);
        updateSelectedPrim((p) => { p[prop][axis] = val; }, true);
      });
    });
  };
  bindVec3(["#prim-pos-x", "#prim-pos-y", "#prim-pos-z"], "pos");
  bindVec3(["#prim-size-x", "#prim-size-y", "#prim-size-z"], "size", 1);
  bindVec3(["#prim-rot-x", "#prim-rot-y", "#prim-rot-z"], "rot");

  $("#prim-duplicate-btn").addEventListener("click", () => {
    const prim = state.studio.primitives.find((p) => p.id === state.studio.selectedPrimId);
    if (!prim) return;
    const idx = state.studio.primSeq++;
    const copy = {
      ...prim,
      id: `${prim.type}_${idx}_${Date.now().toString(36).slice(-3)}`,
      name: `${prim.name} Copy`,
      pos: [prim.pos[0] + prim.size[0] + 4, prim.pos[1], prim.pos[2]],
      size: [...prim.size],
      rot: [...prim.rot],
    };
    state.studio.primitives.push(copy);
    state.studio.selectedPrimId = copy.id;
    renderPrimitiveList();
    renderPrimitiveInspector();
    generateStudioScene(false);
  });

  $("#prim-delete-btn").addEventListener("click", () => {
    const id = state.studio.selectedPrimId;
    if (!id) return;
    state.studio.primitives = state.studio.primitives.filter((p) => p.id !== id);
    state.studio.selectedPrimId = state.studio.primitives[0]?.id || null;
    renderPrimitiveList();
    renderPrimitiveInspector();
    generateStudioScene(false);
  });

  // Voxel Sculptor tools
  for (const btn of $$("#voxel-tool-group .tool-btn")) {
    btn.addEventListener("click", () => {
      state.studio.voxelTool = btn.getAttribute("data-vtool");
      state.studio.boxStart = null;
      for (const b of $$("#voxel-tool-group .tool-btn")) {
        b.classList.toggle("active", b.getAttribute("data-vtool") === state.studio.voxelTool);
      }
      updateVoxelToolHint();
    });
  }
  $("#voxel-symmetry").addEventListener("change", (e) => {
    state.studio.voxelSymmetry = e.target.checked;
  });
  $("#voxel-custom-color").addEventListener("input", (e) => {
    const hex = normalizeHex(e.target.value);
    state.studio.voxelColor = hex;
    $("#voxel-color-hex").textContent = hex;
    renderVoxelPalette();
  });
  $("#studio-voxel-size").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    state.studio.voxelSizeMm = val;
    $("#studio-voxel-size-readout").textContent = `${val.toFixed(1)} mm`;
    scheduleRegenerate(220);
  });
  $("#clear-voxels-btn").addEventListener("click", () => {
    state.studio.voxels.clear();
    state.studio.boxStart = null;
    updateVoxelCountBadge();
    generateStudioScene(false);
  });

  // Shared Studio controls
  $("#studio-separate-color").addEventListener("change", (e) => {
    state.studio.separateByColor = e.target.checked;
    generateStudioScene(false);
  });
  $("#studio-voxel-fusion").addEventListener("change", (e) => {
    state.studio.voxelFusion = e.target.checked;
    generateStudioScene(false);
  });
  $("#studio-connector-type").addEventListener("change", (e) => {
    state.studio.connectorType = e.target.value;
    generateStudioScene(false);
  });
  const syncStClearance = (val) => {
    const c = Math.max(0.05, Math.min(0.8, Number(val) || 0.2));
    state.studio.clearanceMm = c;
    $("#studio-clearance").value = c.toFixed(2);
    for (const pill of $$("[data-st-clearance]")) {
      pill.classList.toggle("active", Math.abs(Number(pill.getAttribute("data-st-clearance")) - c) < 0.005);
    }
    scheduleRegenerate(200);
  };
  $("#studio-clearance").addEventListener("change", (e) => syncStClearance(e.target.value));
  for (const pill of $$("[data-st-clearance]")) {
    pill.addEventListener("click", () => syncStClearance(pill.getAttribute("data-st-clearance")));
  }

  // ---- DFM Material & Nozzle controls ----
  const matSelect = $("#dfm-material-select");
  if (matSelect) {
    matSelect.addEventListener("change", (e) => {
      state.dfmMaterial = String(e.target.value || "PLA").toUpperCase();
      scheduleRegenerate(80);
    });
  }
  const nozzleSelect = $("#dfm-nozzle-select");
  if (nozzleSelect) {
    nozzleSelect.addEventListener("change", (e) => {
      state.dfmNozzleMm = Number(e.target.value) || 0.4;
      scheduleRegenerate(80);
    });
  }
  const autoFitBtn = $("#apply-dfm-clearance-btn");
  if (autoFitBtn) {
    autoFitBtn.addEventListener("click", () => {
      const rec = FDM_RECOMMENDED_CLEARANCE[state.dfmMaterial] ?? 0.20;
      if (state.mode === "minecraft") {
        syncMcClearance(rec);
      } else {
        syncStClearance(rec);
      }
      showToast(`Applied ${state.dfmMaterial} clearance: ${rec.toFixed(2)} mm`, "success", 2200);
    });
  }
}

// ---------------- Boot ----------------

async function boot() {
  const canvas = $("#viewport-canvas");
  viewer = new Viewer3D(canvas, {
    onPick: handleViewportPick,
    onHover: handleViewportHover,
    onContextLost: (lost) => {
      if (lost) showToast("WebGL context lost. Attempting restore...", "warn");
      else showToast("WebGL context restored.", "success", 2000);
    },
  });

  renderVoxelPalette();
  updateOuterScaleReadout();
  updateColorToleranceReadout();
  updateMaxColorsReadout();
  bindEvents();

  try {
    setLoading(true, "Detecting backend mode...");
    backendMode = await detectBackendMode();
    const browserBadge = $("#browser-mode-badge");
    if (browserBadge) {
      browserBadge.classList.toggle("hidden", backendMode !== "browser");
    }
    if (backendMode === "browser") {
      await initPyodideWorker();
    }
    setLoading(true, "Loading PrintForge presets...");
    await fetchPresets();
    renderPresetCards();
    populateTemplateSelect();
    if (state.studioTemplates.length > 0) {
      loadStudioTemplate(state.studioTemplates[0].id, false);
    }
    const defaultPreset = state.minecraftPresets.find((p) => p.id === "classic_adventurer")
      || state.minecraftPresets[0];
    if (defaultPreset) {
      state.mc.presetId = defaultPreset.id;
      state.mc.originalSkinDataUrl = defaultPreset.data_url;
      loadDataUrlIntoSkinEditor(defaultPreset.data_url);
      renderPresetCards();
    }
    await generateMinecraft(true);
  } catch (err) {
    setLoading(false);
    showToast(`Startup error: ${err.message}`, "error", 6000);
  }
}

boot();
