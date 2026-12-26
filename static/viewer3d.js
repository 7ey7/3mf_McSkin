// Self-contained WebGL1 Z-up 3D CAD Viewport for PrintForge 3D Studio.
// Zero external dependencies. Supports flat-faceted shading, per-triangle colors,
// exploded view with dashed ghost connector guides, wireframe overlay, dynamic build plate,
// orbit/pan/zoom camera, and ray-triangle / build-plate picking.

// ---------------- Minimal 3D Vector & 4x4 Column-Major Matrix Math ----------------

function vec3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vec3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function vec3Scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function vec3Dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function vec3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function vec3Len(a) { return Math.hypot(a[0], a[1], a[2]); }
function vec3Norm(a) {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 1];
}

function mat4Identity() {
  const out = new Float32Array(16);
  out[0] = 1; out[5] = 1; out[10] = 1; out[15] = 1;
  return out;
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(eye, target, up) {
  const z = vec3Norm(vec3Sub(eye, target));
  let x = vec3Cross(up, z);
  if (vec3Len(x) < 1e-6) {
    // Handle looking straight down/up Z axis cleanly
    x = vec3Cross([0, 1, 0], z);
  }
  x = vec3Norm(x);
  const y = vec3Cross(z, x);

  const out = new Float32Array(16);
  out[0] = x[0]; out[4] = x[1]; out[8]  = x[2]; out[12] = -vec3Dot(x, eye);
  out[1] = y[0]; out[5] = y[1]; out[9]  = y[2]; out[13] = -vec3Dot(y, eye);
  out[2] = z[0]; out[6] = z[1]; out[10] = z[2]; out[14] = -vec3Dot(z, eye);
  out[3] = 0;    out[7] = 0;    out[11] = 0;    out[15] = 1;
  return out;
}

function mat4Invert(m) {
  const out = new Float32Array(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return null;
  det = 1.0 / det;

  out[0]  = ( a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1]  = (-a01 * b11 + a02 * b10 - a03 * b09) * det;
  out[2]  = ( a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3]  = (-a21 * b05 + a22 * b04 - a23 * b03) * det;
  out[4]  = (-a10 * b11 + a12 * b08 - a13 * b07) * det;
  out[5]  = ( a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6]  = (-a30 * b05 + a32 * b02 - a33 * b01) * det;
  out[7]  = ( a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8]  = ( a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9]  = (-a00 * b10 + a01 * b08 - a03 * b06) * det;
  out[10] = ( a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (-a20 * b04 + a21 * b02 - a23 * b00) * det;
  out[12] = (-a10 * b09 + a11 * b07 - a12 * b06) * det;
  out[13] = ( a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (-a30 * b03 + a31 * b01 - a32 * b00) * det;
  out[15] = ( a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

function unprojectPoint(clipX, clipY, clipZ, invVP) {
  const x = invVP[0] * clipX + invVP[4] * clipY + invVP[8]  * clipZ + invVP[12];
  const y = invVP[1] * clipX + invVP[5] * clipY + invVP[9]  * clipZ + invVP[13];
  const z = invVP[2] * clipX + invVP[6] * clipY + invVP[10] * clipZ + invVP[14];
  const w = invVP[3] * clipX + invVP[7] * clipY + invVP[11] * clipZ + invVP[15];
  if (Math.abs(w) < 1e-12) return [0, 0, 0];
  return [x / w, y / w, z / w];
}

function hexToRgb01(hex) {
  if (!hex || typeof hex !== "string") return [0.7, 0.74, 0.8];
  let h = hex.trim().replace(/^#/, "");
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  if (h.length < 6) return [0.7, 0.74, 0.8];
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) return [0.7, 0.74, 0.8];
  return [r / 255, g / 255, b / 255];
}

// ---------------- GLSL Shaders (WebGL1) ----------------

const MESH_VERT = `
attribute vec3 aPos;
attribute vec3 aNormal;
attribute vec3 aColor;

uniform mat4 uVP;
uniform vec3 uOffset;

varying vec3 vNormal;
varying vec3 vColor;
varying vec3 vWorldPos;

void main() {
  vec3 worldPos = aPos + uOffset;
  vWorldPos = worldPos;
  vNormal = aNormal;
  vColor = aColor;
  gl_Position = uVP * vec4(worldPos, 1.0);
}
`;

const MESH_FRAG = `
precision mediump float;

varying vec3 vNormal;
varying vec3 vColor;
varying vec3 vWorldPos;

uniform vec3 uCamPos;
uniform float uAlpha;
uniform float uDim;
uniform float uHighlight;

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);

  // Balanced hemisphere ambient (cool sky + neutral ground) so dark/saturated filaments read clearly
  float hemi = 0.5 + 0.5 * N.z;
  vec3 ambient = mix(vec3(0.34, 0.36, 0.40), vec3(0.55, 0.58, 0.62), hemi);

  // Key, fill, and subtle rim lights in Z-up space
  vec3 L1 = normalize(vec3(-0.55, -0.70, 0.90));
  vec3 L2 = normalize(vec3(0.75, 0.45, 0.35));
  vec3 L3 = normalize(vec3(0.15, 0.90, -0.20));

  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  float diff3 = max(dot(N, L3), 0.0);

  // Gentle crisp specular highlight for plastic PLA look
  vec3 H1 = normalize(L1 + V);
  float spec = pow(max(dot(N, H1), 0.0), 34.0) * 0.16;

  // Fresnel rim light
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  vec3 lit = vColor * (ambient + diff1 * 0.58 + diff2 * 0.32 + diff3 * 0.18) + vec3(spec);

  // Highlight selected part with subtle cyan-white tint & rim
  if (uHighlight > 0.01) {
    vec3 hlColor = vec3(0.06, 0.78, 0.92);
    lit = mix(lit, hlColor, 0.16 * uHighlight) + hlColor * fresnel * 0.45 * uHighlight;
  } else {
    lit += vec3(0.14, 0.22, 0.30) * fresnel * 0.10;
  }

  // Dim non-soloed parts gently toward slate
  if (uDim > 0.01) {
    float lum = dot(lit, vec3(0.299, 0.587, 0.114));
    vec3 gray = vec3(lum * 0.65);
    lit = mix(lit, gray, uDim * 0.68);
  }

  gl_FragColor = vec4(clamp(lit, 0.0, 1.0), uAlpha);
}
`;

const LINE_VERT = `
attribute vec3 aPos;
attribute vec4 aColor;

uniform mat4 uVP;
uniform vec3 uOffset;

varying vec4 vColor;

void main() {
  vColor = aColor;
  gl_Position = uVP * vec4(aPos + uOffset, 1.0);
}
`;

const LINE_FRAG = `
precision mediump float;
varying vec4 vColor;
uniform float uAlphaScale;
void main() {
  gl_FragColor = vec4(vColor.rgb, vColor.a * uAlphaScale);
}
`;

const FLAT_VERT = `
attribute vec3 aPos;
uniform mat4 uVP;
uniform vec3 uOffset;
void main() {
  gl_Position = uVP * vec4(aPos + uOffset, 1.0);
}
`;

const FLAT_FRAG = `
precision mediump float;
uniform vec4 uColor;
void main() {
  gl_FragColor = uColor;
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh) || "Shader compile error";
    gl.deleteShader(sh);
    throw new Error(info);
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || "Program link error";
    gl.deleteProgram(prog);
    throw new Error(info);
  }
  return prog;
}

// ---------------- Viewer3D Class ----------------

export class Viewer3D {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.onPick = options.onPick || null;
    this.onHover = options.onHover || null;
    this.onContextLost = options.onContextLost || null;

    this.gl = null;
    this.contextLost = false;
    this.rafId = null;
    this.needsRender = true;

    // Scene state
    this.parts = [];          // raw MeshData list
    this.gpuParts = [];       // compiled buffers & picking data
    this.bedSizeMm = [220, 220];
    this.bedCenter = [0, 0];
    this.viewMode = "assembled"; // "assembled" | "exploded" | "print_bed"
    this.explodeFactor = 0.0;
    this.targetExplodeFactor = 0.0;
    this.wireframe = false;
    this.selectedPartId = null;
    this.soloPartId = null;
    this.hiddenColors = new Set();
    this.hoverBox = null;     // { min: [x,y,z], max: [x,y,z], color: "#06b6d4" }

    // Camera state (Z-up spherical orbit)
    this.camTarget = [0, 0, 35];
    this.camGoalTarget = [0, 0, 35];
    this.camTheta = -Math.PI * 0.62; // front-left ISO (-Y is front in Minecraft)
    this.camPhi = Math.PI * 0.36;    // elevated polar angle from +Z
    this.camDist = 180;
    this.camGoalTheta = this.camTheta;
    this.camGoalPhi = this.camPhi;
    this.camGoalDist = this.camDist;
    this.lastVP = mat4Identity();
    this.lastInvVP = mat4Identity();
    this.lastCamPos = [0, -180, 90];

    // Interaction state
    this._dragging = false;
    this._dragMode = "orbit"; // "orbit" | "pan"
    this._pointerDown = false;
    this._downX = 0;
    this._downY = 0;
    this._lastX = 0;
    this._lastY = 0;
    this._movedDist = 0;
    this._activeTouches = new Map();
    this._pinchDist = 0;

    // GPU objects
    this.meshProg = null;
    this.lineProg = null;
    this.flatProg = null;
    this.plateBuf = null;
    this.gridBuf = null;
    this.gridCount = 0;
    this.borderBuf = null;
    this.borderCount = 0;
    this.axisBuf = null;
    this.axisCount = 0;
    this.guideBuf = null;
    this.guideCount = 0;
    this.hoverBuf = null;

    this._initGL();
    this._bindEvents();
    this._resize();
    this._rebuildGrid();
    this._startLoop();
  }

  _initGL() {
    const attrs = { antialias: true, alpha: false, depth: true, preserveDrawingBuffer: false };
    let gl = null;
    try {
      gl = this.canvas.getContext("webgl", attrs) || this.canvas.getContext("experimental-webgl", attrs);
    } catch (_err) {
      gl = null;
    }
    if (!gl) {
      this._showFallback("WebGL1 is unavailable in this browser context.");
      return;
    }
    this.gl = gl;

    this.meshProg = linkProgram(gl, MESH_VERT, MESH_FRAG);
    this.lineProg = linkProgram(gl, LINE_VERT, LINE_FRAG);
    this.flatProg = linkProgram(gl, FLAT_VERT, FLAT_FRAG);

    this.meshLoc = {
      aPos: gl.getAttribLocation(this.meshProg, "aPos"),
      aNormal: gl.getAttribLocation(this.meshProg, "aNormal"),
      aColor: gl.getAttribLocation(this.meshProg, "aColor"),
      uVP: gl.getUniformLocation(this.meshProg, "uVP"),
      uOffset: gl.getUniformLocation(this.meshProg, "uOffset"),
      uCamPos: gl.getUniformLocation(this.meshProg, "uCamPos"),
      uAlpha: gl.getUniformLocation(this.meshProg, "uAlpha"),
      uDim: gl.getUniformLocation(this.meshProg, "uDim"),
      uHighlight: gl.getUniformLocation(this.meshProg, "uHighlight"),
    };

    this.lineLoc = {
      aPos: gl.getAttribLocation(this.lineProg, "aPos"),
      aColor: gl.getAttribLocation(this.lineProg, "aColor"),
      uVP: gl.getUniformLocation(this.lineProg, "uVP"),
      uOffset: gl.getUniformLocation(this.lineProg, "uOffset"),
      uAlphaScale: gl.getUniformLocation(this.lineProg, "uAlphaScale"),
    };

    this.flatLoc = {
      aPos: gl.getAttribLocation(this.flatProg, "aPos"),
      uVP: gl.getUniformLocation(this.flatProg, "uVP"),
      uOffset: gl.getUniformLocation(this.flatProg, "uOffset"),
      uColor: gl.getUniformLocation(this.flatProg, "uColor"),
    };

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    this.guideBuf = gl.createBuffer();
    this.hoverBuf = gl.createBuffer();
  }

  _showFallback(message) {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    let banner = parent.querySelector(".webgl-fallback");
    if (!banner) {
      banner = document.createElement("div");
      banner.className = "webgl-fallback";
      parent.appendChild(banner);
    }
    banner.textContent = message;
  }

  _bindEvents() {
    this._onContextLost = (e) => {
      e.preventDefault();
      this.contextLost = true;
      if (this.onContextLost) this.onContextLost(true);
    };
    this._onContextRestored = () => {
      this.contextLost = false;
      this._initGL();
      this._rebuildGrid();
      this._rebuildGpuParts();
      this.requestRender();
      if (this.onContextLost) this.onContextLost(false);
    };
    this.canvas.addEventListener("webglcontextlost", this._onContextLost);
    this.canvas.addEventListener("webglcontextrestored", this._onContextRestored);

    this._onContextMenu = (e) => e.preventDefault();
    this.canvas.addEventListener("contextmenu", this._onContextMenu);

    this._onPointerDown = (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      if (e.pointerType === "touch") {
        this._activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (this._activeTouches.size === 2) {
          const pts = Array.from(this._activeTouches.values());
          this._pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
          this._dragging = false;
          return;
        }
      }
      this._pointerDown = true;
      this._dragging = true;
      this._downX = e.clientX;
      this._downY = e.clientY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this._movedDist = 0;
      if (e.button === 2 || e.button === 1 || e.shiftKey) {
        this._dragMode = "pan";
      } else {
        this._dragMode = "orbit";
      }
    };

    this._onPointerMove = (e) => {
      if (e.pointerType === "touch" && this._activeTouches.has(e.pointerId)) {
        this._activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (this._activeTouches.size === 2) {
          const pts = Array.from(this._activeTouches.values());
          const d = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
          if (this._pinchDist > 4) {
            const factor = this._pinchDist / Math.max(4, d);
            this.camGoalDist = Math.max(20, Math.min(2200, this.camGoalDist * factor));
            this.requestRender();
          }
          this._pinchDist = d;
          return;
        }
      }

      if (!this._pointerDown || !this._dragging) {
        if (this.onHover && e.pointerType === "mouse") {
          const hit = this.pickScene(e.clientX, e.clientY);
          this.onHover(hit, e);
        }
        return;
      }

      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this._movedDist += Math.hypot(dx, dy);

      if (this._dragMode === "orbit") {
        this.camGoalTheta -= dx * 0.0085;
        this.camGoalPhi = Math.max(0.05, Math.min(Math.PI - 0.08, this.camGoalPhi - dy * 0.0085));
      } else {
        // Pan in camera right / up plane
        const panScale = this.camDist * 0.0014;
        const eye = this._getEyePos(this.camTheta, this.camPhi, this.camDist, this.camTarget);
        const forward = vec3Norm(vec3Sub(this.camTarget, eye));
        let right = vec3Cross(forward, [0, 0, 1]);
        if (vec3Len(right) < 1e-5) right = [1, 0, 0];
        right = vec3Norm(right);
        const up = vec3Norm(vec3Cross(right, forward));
        const shift = vec3Add(vec3Scale(right, -dx * panScale), vec3Scale(up, dy * panScale));
        this.camGoalTarget = vec3Add(this.camGoalTarget, shift);
      }
      this.requestRender();
    };

    this._onPointerUp = (e) => {
      if (e.pointerType === "touch") {
        this._activeTouches.delete(e.pointerId);
      }
      const wasClick = this._pointerDown && this._movedDist < 5 && e.button === 0 && !e.shiftKey;
      this._pointerDown = false;
      this._dragging = false;
      try { this.canvas.releasePointerCapture(e.pointerId); } catch (_err) { /* ignore */ }
      if (wasClick && this.onPick) {
        const hit = this.pickScene(e.clientX, e.clientY);
        this.onPick(hit, e);
      }
    };

    this._onWheel = (e) => {
      e.preventDefault();
      const delta = Math.sign(e.deltaY);
      const factor = delta > 0 ? 1.12 : 0.89;
      this.camGoalDist = Math.max(18, Math.min(2200, this.camGoalDist * factor));
      this.requestRender();
    };

    this.canvas.addEventListener("pointerdown", this._onPointerDown);
    window.addEventListener("pointermove", this._onPointerMove);
    window.addEventListener("pointerup", this._onPointerUp);
    this.canvas.addEventListener("wheel", this._onWheel, { passive: false });

    this._resizeObserver = new ResizeObserver(() => this._resize());
    if (this.canvas.parentElement) {
      this._resizeObserver.observe(this.canvas.parentElement);
    } else {
      this._resizeObserver.observe(this.canvas);
    }
  }

  dispose() {
    if (this.rafId !== null) cancelAnimationFrame(this.rafId);
    if (this._resizeObserver) this._resizeObserver.disconnect();
    window.removeEventListener("pointermove", this._onPointerMove);
    window.removeEventListener("pointerup", this._onPointerUp);
    this.canvas.removeEventListener("pointerdown", this._onPointerDown);
    this.canvas.removeEventListener("wheel", this._onWheel);
    this.canvas.removeEventListener("contextmenu", this._onContextMenu);
    this.canvas.removeEventListener("webglcontextlost", this._onContextLost);
    this.canvas.removeEventListener("webglcontextrestored", this._onContextRestored);
    this._freeGpuParts();
  }

  _resize() {
    const parent = this.canvas.parentElement || this.canvas;
    const w = Math.max(1, parent.clientWidth);
    const h = Math.max(1, parent.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
    if (this.gl) {
      this.gl.viewport(0, 0, pw, ph);
    }
    this.requestRender();
  }

  requestRender() {
    this.needsRender = true;
  }

  // ---------------- Public Controls ----------------

  setBedSize(bedSizeMm) {
    if (Array.isArray(bedSizeMm) && bedSizeMm.length >= 2) {
      this.bedSizeMm = [Number(bedSizeMm[0]) || 220, Number(bedSizeMm[1]) || 220];
    }
    this._updateBedCenter();
    this._rebuildGrid();
    this.requestRender();
  }

  setViewMode(mode) {
    this.viewMode = mode || "assembled";
    this._updateBedCenter();
    this._rebuildGrid();
    this.requestRender();
  }

  setExplodeFactor(factor, immediate = false) {
    const clamped = Math.max(0, Math.min(1, Number(factor) || 0));
    this.targetExplodeFactor = clamped;
    if (immediate) this.explodeFactor = clamped;
    this.requestRender();
  }

  setWireframe(enabled) {
    this.wireframe = Boolean(enabled);
    this.requestRender();
  }

  setSelectedPart(partId) {
    this.selectedPartId = partId || null;
    this.requestRender();
  }

  setSoloPart(partId) {
    this.soloPartId = partId || null;
    this.requestRender();
  }

  setHiddenColors(colorSet) {
    this.hiddenColors = new Set(Array.from(colorSet || []).map((c) => String(c).toUpperCase()));
    this.requestRender();
  }

  setHoverBox(box) {
    this.hoverBox = box || null;
    this._rebuildHoverBox();
    this.requestRender();
  }

  setParts(parts, opts = {}) {
    this.parts = Array.isArray(parts) ? parts : [];
    if (opts.viewMode) this.viewMode = opts.viewMode;
    if (opts.bedSizeMm) this.bedSizeMm = [Number(opts.bedSizeMm[0]) || 220, Number(opts.bedSizeMm[1]) || 220];
    this._updateBedCenter();
    this._rebuildGrid();
    this._rebuildGpuParts();
    this._rebuildGuideLines();
    if (opts.fit) {
      this.fitToScene(Boolean(opts.immediate));
    }
    this.requestRender();
  }

  resetView() {
    this.setCameraPreset("iso");
    this.fitToScene(false);
  }

  setCameraPreset(preset, immediate = false) {
    switch (preset) {
      case "front":
        // Character faces -Y -> camera sits at (0, -dist, targetZ)
        this.camGoalTheta = -Math.PI * 0.5;
        this.camGoalPhi = Math.PI * 0.48;
        break;
      case "back":
        this.camGoalTheta = Math.PI * 0.5;
        this.camGoalPhi = Math.PI * 0.48;
        break;
      case "side":
      case "right":
        this.camGoalTheta = 0.0;
        this.camGoalPhi = Math.PI * 0.48;
        break;
      case "left":
        this.camGoalTheta = Math.PI;
        this.camGoalPhi = Math.PI * 0.48;
        break;
      case "top":
        this.camGoalTheta = -Math.PI * 0.5;
        this.camGoalPhi = 0.06;
        break;
      case "iso":
      default:
        this.camGoalTheta = -Math.PI * 0.62;
        this.camGoalPhi = Math.PI * 0.35;
        break;
    }
    if (immediate) {
      this.camTheta = this.camGoalTheta;
      this.camPhi = this.camGoalPhi;
    }
    this.fitToScene(immediate);
    this.requestRender();
  }

  fitToScene(immediate = false) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let found = false;

    const ex = this.viewMode === "print_bed" ? 0 : this.targetExplodeFactor;
    for (const gp of this.gpuParts) {
      if (this.hiddenColors.has(gp.colorUpper)) continue;
      const off = gp.explodeDir;
      const ox = off[0] * ex;
      const oy = off[1] * ex;
      const oz = off[2] * ex;
      found = true;
      minX = Math.min(minX, gp.bboxMin[0] + ox);
      minY = Math.min(minY, gp.bboxMin[1] + oy);
      minZ = Math.min(minZ, gp.bboxMin[2] + oz);
      maxX = Math.max(maxX, gp.bboxMax[0] + ox);
      maxY = Math.max(maxY, gp.bboxMax[1] + oy);
      maxZ = Math.max(maxZ, gp.bboxMax[2] + oz);
    }

    if (!found) {
      minX = this.bedCenter[0] - this.bedSizeMm[0] * 0.25;
      maxX = this.bedCenter[0] + this.bedSizeMm[0] * 0.25;
      minY = this.bedCenter[1] - this.bedSizeMm[1] * 0.25;
      maxY = this.bedCenter[1] + this.bedSizeMm[1] * 0.25;
      minZ = 0;
      maxZ = 40;
    }

    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const sx = Math.max(10, maxX - minX);
    const sy = Math.max(10, maxY - minY);
    const sz = Math.max(10, maxZ - minZ);
    const radius = Math.hypot(sx, sy, sz) * 0.5;
    const fov = (40 * Math.PI) / 180;
    const dist = Math.max(45, (radius / Math.sin(fov * 0.5)) * 1.18);

    this.camGoalTarget = [cx, cy, cz];
    this.camGoalDist = Math.min(1800, dist);
    if (immediate) {
      this.camTarget = [...this.camGoalTarget];
      this.camDist = this.camGoalDist;
    }
    this.requestRender();
  }

  _updateBedCenter() {
    if (this.viewMode !== "print_bed" || this.parts.length === 0) {
      this.bedCenter = [0, 0];
      return;
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    let found = false;
    for (const part of this.parts) {
      const verts = part.vertices || [];
      for (let i = 0; i < verts.length; i++) {
        const v = verts[i];
        found = true;
        if (v[0] < minX) minX = v[0];
        if (v[0] > maxX) maxX = v[0];
        if (v[1] < minY) minY = v[1];
        if (v[1] > maxY) maxY = v[1];
      }
    }
    if (!found) {
      this.bedCenter = [0, 0];
      return;
    }
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const [bw, bd] = this.bedSizeMm;
    // If print-bed parts are laid out in positive [0..bed] quadrant, align plate there.
    if (minX >= -5 && minY >= -5 && maxX <= bw + 40 && maxY <= bd + 40 && (cx > bw * 0.2 || cy > bd * 0.2)) {
      this.bedCenter = [bw * 0.5, bd * 0.5];
    } else if (Math.abs(cx) > bw * 0.35 || Math.abs(cy) > bd * 0.35) {
      this.bedCenter = [Math.round(cx / 10) * 10, Math.round(cy / 10) * 10];
    } else {
      this.bedCenter = [0, 0];
    }
  }

  // ---------------- GPU Buffer Construction ----------------

  _freeGpuParts() {
    if (!this.gl) return;
    const gl = this.gl;
    for (const gp of this.gpuParts) {
      if (gp.posBuf) gl.deleteBuffer(gp.posBuf);
      if (gp.normBuf) gl.deleteBuffer(gp.normBuf);
      if (gp.colBuf) gl.deleteBuffer(gp.colBuf);
      if (gp.wireBuf) gl.deleteBuffer(gp.wireBuf);
    }
    this.gpuParts = [];
  }

  _rebuildGpuParts() {
    if (!this.gl) return;
    const gl = this.gl;
    this._freeGpuParts();

    for (const part of this.parts) {
      const verts = part.vertices || [];
      const tris = part.triangles || [];
      if (verts.length === 0 || tris.length === 0) continue;

      const baseColorHex = String(part.color || "#94A3B8").toUpperCase();
      const baseRgb = hexToRgb01(baseColorHex);
      const triColors = Array.isArray(part.triangle_colors) && part.triangle_colors.length === tris.length
        ? part.triangle_colors
        : null;

      const triCount = tris.length;
      const positions = new Float32Array(triCount * 9);
      const normals = new Float32Array(triCount * 9);
      const colors = new Float32Array(triCount * 9);
      const wireVerts = [];
      const seenEdges = new Set();

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      let sumX = 0, sumY = 0, sumZ = 0, vCount = 0;

      const colorCache = new Map();
      const getTriRgb = (hex) => {
        if (!hex) return baseRgb;
        const key = String(hex).toUpperCase();
        let cached = colorCache.get(key);
        if (!cached) {
          cached = hexToRgb01(key);
          colorCache.set(key, cached);
        }
        return cached;
      };

      let ptr = 0;
      for (let t = 0; t < triCount; t++) {
        const tri = tris[t];
        const i0 = tri[0], i1 = tri[1], i2 = tri[2];
        const v0 = verts[i0], v1 = verts[i1], v2 = verts[i2];
        if (!v0 || !v1 || !v2) continue;

        const e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
        const e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];
        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        const nl = Math.hypot(nx, ny, nz);
        if (nl > 1e-12) {
          nx /= nl; ny /= nl; nz /= nl;
        } else {
          nx = 0; ny = 0; nz = 1;
        }

        const rgb = triColors ? getTriRgb(triColors[t]) : baseRgb;

        positions[ptr]     = v0[0]; positions[ptr + 1] = v0[1]; positions[ptr + 2] = v0[2];
        positions[ptr + 3] = v1[0]; positions[ptr + 4] = v1[1]; positions[ptr + 5] = v1[2];
        positions[ptr + 6] = v2[0]; positions[ptr + 7] = v2[1]; positions[ptr + 8] = v2[2];

        normals[ptr]     = nx; normals[ptr + 1] = ny; normals[ptr + 2] = nz;
        normals[ptr + 3] = nx; normals[ptr + 4] = ny; normals[ptr + 5] = nz;
        normals[ptr + 6] = nx; normals[ptr + 7] = ny; normals[ptr + 8] = nz;

        colors[ptr]     = rgb[0]; colors[ptr + 1] = rgb[1]; colors[ptr + 2] = rgb[2];
        colors[ptr + 3] = rgb[0]; colors[ptr + 4] = rgb[1]; colors[ptr + 5] = rgb[2];
        colors[ptr + 6] = rgb[0]; colors[ptr + 7] = rgb[1]; colors[ptr + 8] = rgb[2];
        ptr += 9;

        const triArr = [v0, v1, v2];
        for (let k = 0; k < 3; k++) {
          const p = triArr[k];
          if (p[0] < minX) minX = p[0];
          if (p[1] < minY) minY = p[1];
          if (p[2] < minZ) minZ = p[2];
          if (p[0] > maxX) maxX = p[0];
          if (p[1] > maxY) maxY = p[1];
          if (p[2] > maxZ) maxZ = p[2];
          sumX += p[0]; sumY += p[1]; sumZ += p[2]; vCount++;
        }

        // Deduplicated wireframe edges
        const edges = [[i0, i1, v0, v1], [i1, i2, v1, v2], [i2, i0, v2, v0]];
        for (const [a, b, va, vb] of edges) {
          const key = a < b ? `${a}:${b}` : `${b}:${a}`;
          if (!seenEdges.has(key)) {
            seenEdges.add(key);
            wireVerts.push(va[0], va[1], va[2], vb[0], vb[1], vb[2]);
          }
        }
      }

      const vertexCount = ptr / 3;
      if (vertexCount === 0) continue;

      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, positions.subarray(0, ptr), gl.STATIC_DRAW);

      const normBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, normals.subarray(0, ptr), gl.STATIC_DRAW);

      const colBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
      gl.bufferData(gl.ARRAY_BUFFER, colors.subarray(0, ptr), gl.STATIC_DRAW);

      const wireArr = new Float32Array(wireVerts);
      const wireBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, wireBuf);
      gl.bufferData(gl.ARRAY_BUFFER, wireArr, gl.STATIC_DRAW);

      const exDir = Array.isArray(part.explode_dir) && part.explode_dir.length >= 3
        ? [Number(part.explode_dir[0]) || 0, Number(part.explode_dir[1]) || 0, Number(part.explode_dir[2]) || 0]
        : [0, 0, 0];

      this.gpuParts.push({
        partId: part.part_id,
        name: part.name || part.part_id,
        group: part.group || "Model",
        colorUpper: baseColorHex,
        explodeDir: exDir,
        posBuf,
        normBuf,
        colBuf,
        wireBuf,
        vertexCount,
        wireVertexCount: wireArr.length / 3,
        bboxMin: [minX, minY, minZ],
        bboxMax: [maxX, maxY, maxZ],
        center: [
          vCount ? sumX / vCount : 0,
          vCount ? sumY / vCount : 0,
          vCount ? sumZ / vCount : 0,
        ],
        rawPositions: positions.subarray(0, ptr),
        rawNormals: normals.subarray(0, ptr),
      });
    }
  }

  _rebuildGrid() {
    if (!this.gl) return;
    const gl = this.gl;

    const [bw, bd] = this.bedSizeMm;
    const [cx, cy] = this.bedCenter;
    const minX = cx - bw * 0.5, maxX = cx + bw * 0.5;
    const minY = cy - bd * 0.5, maxY = cy + bd * 0.5;

    // Plate fill quad (slightly below z=0 to avoid z-fighting with grid & parts)
    const pz = -0.06;
    const plate = new Float32Array([
      minX, minY, pz,  maxX, minY, pz,  maxX, maxY, pz,
      minX, minY, pz,  maxX, maxY, pz,  minX, maxY, pz,
    ]);
    if (!this.plateBuf) this.plateBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.plateBuf);
    gl.bufferData(gl.ARRAY_BUFFER, plate, gl.STATIC_DRAW);

    // Minor (10mm) and Major (50mm) grid lines
    const lines = [];
    const pushLine = (x1, y1, z1, x2, y2, z2, r, g, b, a) => {
      lines.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
    };

    const minorCol = [0.17, 0.22, 0.30, 0.55];
    const majorCol = [0.28, 0.36, 0.48, 0.85];
    const gz = -0.02;

    const startX = Math.ceil(minX / 10) * 10;
    for (let x = startX; x <= maxX + 1e-4; x += 10) {
      const isMajor = Math.abs(Math.round(x - cx) % 50) === 0;
      const c = isMajor ? majorCol : minorCol;
      pushLine(x, minY, gz, x, maxY, gz, c[0], c[1], c[2], c[3]);
    }
    const startY = Math.ceil(minY / 10) * 10;
    for (let y = startY; y <= maxY + 1e-4; y += 10) {
      const isMajor = Math.abs(Math.round(y - cy) % 50) === 0;
      const c = isMajor ? majorCol : minorCol;
      pushLine(minX, y, gz, maxX, y, gz, c[0], c[1], c[2], c[3]);
    }

    const gridArr = new Float32Array(lines);
    if (!this.gridBuf) this.gridBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuf);
    gl.bufferData(gl.ARRAY_BUFFER, gridArr, gl.STATIC_DRAW);
    this.gridCount = gridArr.length / 7;

    // Plate border rectangle
    const border = [];
    const bc = [0.024, 0.714, 0.831, 0.58];
    const bz = 0.02;
    const bp = [
      [minX, minY, bz, maxX, minY, bz],
      [maxX, minY, bz, maxX, maxY, bz],
      [maxX, maxY, bz, minX, maxY, bz],
      [minX, maxY, bz, minX, minY, bz],
    ];
    for (const seg of bp) {
      border.push(seg[0], seg[1], seg[2], bc[0], bc[1], bc[2], bc[3]);
      border.push(seg[3], seg[4], seg[5], bc[0], bc[1], bc[2], bc[3]);
    }
    const borderArr = new Float32Array(border);
    if (!this.borderBuf) this.borderBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.borderBuf);
    gl.bufferData(gl.ARRAY_BUFFER, borderArr, gl.STATIC_DRAW);
    this.borderCount = borderArr.length / 7;

    // X/Y/Z axis triad at front-left corner of build plate (and subtle center origin cross)
    const ax = minX + 0.0;
    const ay = minY + 0.0;
    const len = 28;
    const axes = [];
    // Corner triad
    axes.push(ax, ay, 0.05, 0.94, 0.27, 0.27, 0.95,  ax + len, ay, 0.05, 0.94, 0.27, 0.27, 0.95); // X red
    axes.push(ax, ay, 0.05, 0.13, 0.77, 0.37, 0.95,  ax, ay + len, 0.05, 0.13, 0.77, 0.37, 0.95); // Y green
    axes.push(ax, ay, 0.05, 0.23, 0.51, 0.96, 0.95,  ax, ay, len,        0.23, 0.51, 0.96, 0.95); // Z blue
    // Front indicator tick at center front edge (-Y)
    axes.push(cx - 8, minY - 2, 0.05, 0.024, 0.714, 0.831, 0.75, cx, minY - 6, 0.05, 0.024, 0.714, 0.831, 0.75);
    axes.push(cx + 8, minY - 2, 0.05, 0.024, 0.714, 0.831, 0.75, cx, minY - 6, 0.05, 0.024, 0.714, 0.831, 0.75);
    const axisArr = new Float32Array(axes);
    if (!this.axisBuf) this.axisBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.axisBuf);
    gl.bufferData(gl.ARRAY_BUFFER, axisArr, gl.STATIC_DRAW);
    this.axisCount = axisArr.length / 7;
  }

  _rebuildGuideLines() {
    if (!this.gl) return;
    const gl = this.gl;
    const ex = this.viewMode === "print_bed" ? 0 : this.explodeFactor;
    if (ex < 0.04) {
      this.guideCount = 0;
      return;
    }
    const data = [];
    const dashLen = 2.6;
    const gapLen = 2.0;

    for (const gp of this.gpuParts) {
      if (this.hiddenColors.has(gp.colorUpper)) continue;
      const d = gp.explodeDir;
      const dist = vec3Len(d) * ex;
      if (dist < 1.5) continue;

      const dir = vec3Norm(d);
      const start = gp.center;
      const col = [0.06, 0.78, 0.92, 0.65];

      for (let s = 0; s < dist; s += dashLen + gapLen) {
        const s0 = s;
        const s1 = Math.min(dist, s + dashLen);
        const p0 = vec3Add(start, vec3Scale(dir, s0));
        const p1 = vec3Add(start, vec3Scale(dir, s1));
        data.push(p0[0], p0[1], p0[2], col[0], col[1], col[2], col[3]);
        data.push(p1[0], p1[1], p1[2], col[0], col[1], col[2], col[3]);
      }

      // Small origin diamond/cross tick
      const o = start;
      const r = 1.0;
      const oc = [0.95, 0.97, 1.0, 0.45];
      data.push(o[0] - r, o[1], o[2], ...oc, o[0] + r, o[1], o[2], ...oc);
      data.push(o[0], o[1] - r, o[2], ...oc, o[0], o[1] + r, o[2], ...oc);
    }

    const arr = new Float32Array(data);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.guideBuf);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.DYNAMIC_DRAW);
    this.guideCount = arr.length / 7;
  }

  _rebuildHoverBox() {
    if (!this.gl || !this.hoverBox) return;
    const gl = this.gl;
    const [x0, y0, z0] = this.hoverBox.min;
    const [x1, y1, z1] = this.hoverBox.max;
    const rgb = hexToRgb01(this.hoverBox.color || "#06b6d4");
    const a = 0.92;
    const edges = [
      [x0, y0, z0, x1, y0, z0], [x1, y0, z0, x1, y1, z0], [x1, y1, z0, x0, y1, z0], [x0, y1, z0, x0, y0, z0],
      [x0, y0, z1, x1, y0, z1], [x1, y0, z1, x1, y1, z1], [x1, y1, z1, x0, y1, z1], [x0, y1, z1, x0, y0, z1],
      [x0, y0, z0, x0, y0, z1], [x1, y0, z0, x1, y0, z1], [x1, y1, z0, x1, y1, z1], [x0, y1, z0, x0, y1, z1],
    ];
    const data = [];
    for (const e of edges) {
      data.push(e[0], e[1], e[2], rgb[0], rgb[1], rgb[2], a);
      data.push(e[3], e[4], e[5], rgb[0], rgb[1], rgb[2], a);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.hoverBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
  }

  // ---------------- Ray Picking ----------------

  pickScene(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -(((clientY - rect.top) / rect.height) * 2 - 1);

    const nearPt = unprojectPoint(ndcX, ndcY, -1, this.lastInvVP);
    const farPt = unprojectPoint(ndcX, ndcY, 1, this.lastInvVP);
    const rayDir = vec3Norm(vec3Sub(farPt, nearPt));
    const rayOrigin = nearPt;

    const ex = this.viewMode === "print_bed" ? 0 : this.explodeFactor;
    let bestT = Infinity;
    let bestHit = null;

    // Intersect visible mesh triangles using Moller-Trumbore
    for (const gp of this.gpuParts) {
      if (this.hiddenColors.has(gp.colorUpper)) continue;
      if (this.soloPartId && gp.partId !== this.soloPartId) continue;

      const ox = gp.explodeDir[0] * ex;
      const oy = gp.explodeDir[1] * ex;
      const oz = gp.explodeDir[2] * ex;

      // Quick AABB slab reject
      const bmin = [gp.bboxMin[0] + ox, gp.bboxMin[1] + oy, gp.bboxMin[2] + oz];
      const bmax = [gp.bboxMax[0] + ox, gp.bboxMax[1] + oy, gp.bboxMax[2] + oz];
      if (!this._rayIntersectsAABB(rayOrigin, rayDir, bmin, bmax, bestT)) continue;

      const pos = gp.rawPositions;
      const norm = gp.rawNormals;
      const rox = rayOrigin[0] - ox;
      const roy = rayOrigin[1] - oy;
      const roz = rayOrigin[2] - oz;

      for (let i = 0; i < pos.length; i += 9) {
        const v0x = pos[i], v0y = pos[i + 1], v0z = pos[i + 2];
        const e1x = pos[i + 3] - v0x, e1y = pos[i + 4] - v0y, e1z = pos[i + 5] - v0z;
        const e2x = pos[i + 6] - v0x, e2y = pos[i + 7] - v0y, e2z = pos[i + 8] - v0z;

        const hx = rayDir[1] * e2z - rayDir[2] * e2y;
        const hy = rayDir[2] * e2x - rayDir[0] * e2z;
        const hz = rayDir[0] * e2y - rayDir[1] * e2x;
        const a = e1x * hx + e1y * hy + e1z * hz;
        if (a > -1e-7 && a < 1e-7) continue;

        const f = 1.0 / a;
        const sx = rox - v0x, sy = roy - v0y, sz = roz - v0z;
        const u = f * (sx * hx + sy * hy + sz * hz);
        if (u < 0.0 || u > 1.0) continue;

        const qx = sy * e1z - sz * e1y;
        const qy = sz * e1x - sx * e1z;
        const qz = sx * e1y - sy * e1x;
        const v = f * (rayDir[0] * qx + rayDir[1] * qy + rayDir[2] * qz);
        if (v < 0.0 || u + v > 1.0) continue;

        const t = f * (e2x * qx + e2y * qy + e2z * qz);
        if (t > 1e-4 && t < bestT) {
          bestT = t;
          bestHit = {
            hitType: "mesh",
            part_id: gp.partId,
            name: gp.name,
            point: [
              rayOrigin[0] + rayDir[0] * t,
              rayOrigin[1] + rayDir[1] * t,
              rayOrigin[2] + rayDir[2] * t,
            ],
            normal: [norm[i], norm[i + 1], norm[i + 2]],
            distance: t,
          };
        }
      }
    }

    // Also test build plate z=0 plane
    if (Math.abs(rayDir[2]) > 1e-6) {
      const tPlane = -rayOrigin[2] / rayDir[2];
      if (tPlane > 1e-4 && tPlane < bestT) {
        const px = rayOrigin[0] + rayDir[0] * tPlane;
        const py = rayOrigin[1] + rayDir[1] * tPlane;
        const [bw, bd] = this.bedSizeMm;
        const [cx, cy] = this.bedCenter;
        if (Math.abs(px - cx) <= bw * 0.5 && Math.abs(py - cy) <= bd * 0.5) {
          bestHit = {
            hitType: "bed",
            part_id: null,
            name: "Build Plate",
            point: [px, py, 0],
            normal: [0, 0, 1],
            distance: tPlane,
          };
        }
      }
    }

    return bestHit;
  }

  _rayIntersectsAABB(ro, rd, bmin, bmax, maxDist) {
    let tmin = -Infinity;
    let tmax = maxDist;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(rd[i]) < 1e-8) {
        if (ro[i] < bmin[i] || ro[i] > bmax[i]) return false;
      } else {
        const inv = 1.0 / rd[i];
        let t1 = (bmin[i] - ro[i]) * inv;
        let t2 = (bmax[i] - ro[i]) * inv;
        if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return false;
      }
    }
    return tmax >= 0;
  }

  // ---------------- Render Loop ----------------

  _getEyePos(theta, phi, dist, target) {
    const sinPhi = Math.sin(phi);
    return [
      target[0] + dist * sinPhi * Math.cos(theta),
      target[1] + dist * sinPhi * Math.sin(theta),
      target[2] + dist * Math.cos(phi),
    ];
  }

  _startLoop() {
    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      if (this.contextLost || !this.gl) return;

      // Smooth damping for camera and explode slider
      const damp = 0.24;
      let animating = false;

      if (Math.abs(this.camGoalTheta - this.camTheta) > 1e-4) {
        this.camTheta += (this.camGoalTheta - this.camTheta) * damp;
        animating = true;
      } else this.camTheta = this.camGoalTheta;

      if (Math.abs(this.camGoalPhi - this.camPhi) > 1e-4) {
        this.camPhi += (this.camGoalPhi - this.camPhi) * damp;
        animating = true;
      } else this.camPhi = this.camGoalPhi;

      if (Math.abs(this.camGoalDist - this.camDist) > 1e-2) {
        this.camDist += (this.camGoalDist - this.camDist) * damp;
        animating = true;
      } else this.camDist = this.camGoalDist;

      for (let i = 0; i < 3; i++) {
        if (Math.abs(this.camGoalTarget[i] - this.camTarget[i]) > 1e-2) {
          this.camTarget[i] += (this.camGoalTarget[i] - this.camTarget[i]) * damp;
          animating = true;
        } else this.camTarget[i] = this.camGoalTarget[i];
      }

      const prevEx = this.explodeFactor;
      if (Math.abs(this.targetExplodeFactor - this.explodeFactor) > 1e-3) {
        this.explodeFactor += (this.targetExplodeFactor - this.explodeFactor) * 0.22;
        animating = true;
      } else {
        this.explodeFactor = this.targetExplodeFactor;
      }
      if (Math.abs(this.explodeFactor - prevEx) > 1e-4) {
        this._rebuildGuideLines();
      }

      if (this.needsRender || animating) {
        this.needsRender = false;
        this._render();
      }
    };
    tick();
  }

  _render() {
    const gl = this.gl;
    const w = this.canvas.width;
    const h = this.canvas.height;
    if (w <= 0 || h <= 0) return;

    gl.clearColor(0.055, 0.068, 0.095, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const aspect = w / h;
    const eye = this._getEyePos(this.camTheta, this.camPhi, this.camDist, this.camTarget);
    const proj = mat4Perspective((40 * Math.PI) / 180, aspect, 1.0, 6000.0);
    const view = mat4LookAt(eye, this.camTarget, [0, 0, 1]);
    const vp = mat4Multiply(proj, view);
    this.lastVP = vp;
    this.lastInvVP = mat4Invert(vp) || mat4Identity();
    this.lastCamPos = eye;

    // 1. Build plate surface quad
    gl.useProgram(this.flatProg);
    gl.uniformMatrix4fv(this.flatLoc.uVP, false, vp);
    gl.uniform3f(this.flatLoc.uOffset, 0, 0, 0);
    gl.uniform4f(this.flatLoc.uColor, 0.085, 0.105, 0.145, 0.92);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.plateBuf);
    gl.enableVertexAttribArray(this.flatLoc.aPos);
    gl.vertexAttribPointer(this.flatLoc.aPos, 3, gl.FLOAT, false, 0, 0);
    gl.disable(gl.CULL_FACE);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.enable(gl.CULL_FACE);

    // 2. Grid lines, border, and axes
    gl.useProgram(this.lineProg);
    gl.uniformMatrix4fv(this.lineLoc.uVP, false, vp);
    gl.uniform3f(this.lineLoc.uOffset, 0, 0, 0);
    gl.uniform1f(this.lineLoc.uAlphaScale, 1.0);
    gl.enableVertexAttribArray(this.lineLoc.aPos);
    gl.enableVertexAttribArray(this.lineLoc.aColor);

    const drawColoredLines = (buf, count) => {
      if (!buf || count <= 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.vertexAttribPointer(this.lineLoc.aPos, 3, gl.FLOAT, false, 28, 0);
      gl.vertexAttribPointer(this.lineLoc.aColor, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(gl.LINES, 0, count);
    };

    drawColoredLines(this.gridBuf, this.gridCount);
    drawColoredLines(this.borderBuf, this.borderCount);
    drawColoredLines(this.axisBuf, this.axisCount);

    // 3. Opaque and dimmed mesh passes
    const ex = this.viewMode === "print_bed" ? 0 : this.explodeFactor;
    gl.useProgram(this.meshProg);
    gl.uniformMatrix4fv(this.meshLoc.uVP, false, vp);
    gl.uniform3f(this.meshLoc.uCamPos, eye[0], eye[1], eye[2]);
    gl.enableVertexAttribArray(this.meshLoc.aPos);
    gl.enableVertexAttribArray(this.meshLoc.aNormal);
    gl.enableVertexAttribArray(this.meshLoc.aColor);

    const opaqueParts = [];
    const dimmedParts = [];

    for (const gp of this.gpuParts) {
      if (this.hiddenColors.has(gp.colorUpper)) continue;
      if (this.soloPartId && gp.partId !== this.soloPartId) {
        dimmedParts.push(gp);
      } else {
        opaqueParts.push(gp);
      }
    }

    const drawMeshList = (list, isDimmed) => {
      for (const gp of list) {
        const isSelected = this.selectedPartId === gp.partId || this.soloPartId === gp.partId;
        gl.uniform3f(
          this.meshLoc.uOffset,
          gp.explodeDir[0] * ex,
          gp.explodeDir[1] * ex,
          gp.explodeDir[2] * ex
        );
        gl.uniform1f(this.meshLoc.uAlpha, isDimmed ? 0.22 : 1.0);
        gl.uniform1f(this.meshLoc.uDim, isDimmed ? 1.0 : 0.0);
        gl.uniform1f(this.meshLoc.uHighlight, isSelected ? 1.0 : 0.0);

        gl.bindBuffer(gl.ARRAY_BUFFER, gp.posBuf);
        gl.vertexAttribPointer(this.meshLoc.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, gp.normBuf);
        gl.vertexAttribPointer(this.meshLoc.aNormal, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, gp.colBuf);
        gl.vertexAttribPointer(this.meshLoc.aColor, 3, gl.FLOAT, false, 0, 0);

        if (this.wireframe) {
          gl.enable(gl.POLYGON_OFFSET_FILL);
          gl.polygonOffset(1.0, 1.0);
        }
        gl.drawArrays(gl.TRIANGLES, 0, gp.vertexCount);
        if (this.wireframe) {
          gl.disable(gl.POLYGON_OFFSET_FILL);
        }
      }
    };

    gl.depthMask(true);
    drawMeshList(opaqueParts, false);

    if (dimmedParts.length > 0) {
      gl.depthMask(false);
      drawMeshList(dimmedParts, true);
      gl.depthMask(true);
    }

    // 4. Optional wireframe overlay
    if (this.wireframe) {
      gl.useProgram(this.flatProg);
      gl.uniformMatrix4fv(this.flatLoc.uVP, false, vp);
      gl.enableVertexAttribArray(this.flatLoc.aPos);
      for (const gp of opaqueParts) {
        const isSelected = this.selectedPartId === gp.partId || this.soloPartId === gp.partId;
        gl.uniform3f(
          this.flatLoc.uOffset,
          gp.explodeDir[0] * ex,
          gp.explodeDir[1] * ex,
          gp.explodeDir[2] * ex
        );
        gl.uniform4f(
          this.flatLoc.uColor,
          isSelected ? 0.06 : 0.03,
          isSelected ? 0.85 : 0.05,
          isSelected ? 0.98 : 0.08,
          isSelected ? 0.85 : 0.45
        );
        gl.bindBuffer(gl.ARRAY_BUFFER, gp.wireBuf);
        gl.vertexAttribPointer(this.flatLoc.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.LINES, 0, gp.wireVertexCount);
      }
    }

    // 5. Exploded view dashed ghost connector guides
    if (this.viewMode !== "print_bed" && this.guideCount > 0 && ex >= 0.04) {
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(this.lineLoc.uVP, false, vp);
      gl.uniform3f(this.lineLoc.uOffset, 0, 0, 0);
      gl.uniform1f(this.lineLoc.uAlphaScale, Math.min(1.0, ex * 1.6));
      gl.enableVertexAttribArray(this.lineLoc.aPos);
      gl.enableVertexAttribArray(this.lineLoc.aColor);
      drawColoredLines(this.guideBuf, this.guideCount);
    }

    // 6. Voxel hover preview wireframe box
    if (this.hoverBox) {
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(this.lineLoc.uVP, false, vp);
      gl.uniform3f(this.lineLoc.uOffset, 0, 0, 0);
      gl.uniform1f(this.lineLoc.uAlphaScale, 1.0);
      gl.enableVertexAttribArray(this.lineLoc.aPos);
      gl.enableVertexAttribArray(this.lineLoc.aColor);
      drawColoredLines(this.hoverBuf, 24);
    }
  }
}
