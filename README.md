# PrintForge 3D Studio

Browser-basierter **Multi-Color 3D-Druck-Generator** für Minecraft-Skins und parametrische CAD-/Voxel-Modelle — mit **100 % wasserdichten 2-Manifold-Meshes**, klebefreien **Snap-Fit-Pegs / Dovetails / Tenon-Mortise-Steckverbindungen**, Explosionsansicht, Druckbett-Anordnung und `.3mf`-Export.

## Live-Demo (GitHub Pages)

```
https://7ey7.github.io/pixelstudio/
```

(z. B. `https://7ey7.github.io/pixelstudio/`)

> **Hinweis zum Browser-Modus:** Auf GitHub Pages läuft das komplette Python-Backend (`numpy` + `Pillow` + `backend/*.py`) direkt im Browser per **Pyodide (WebAssembly)** in einem Web Worker. Beim ersten Laden werden ~10–20 s benötigt und es ist eine Internetverbindung für das Pyodide-CDN (`cdn.jsdelivr.net`) sowie die Minecraft-Skin-Suche (`mc-heads.net` / `minotar.net`) erforderlich.

### GitHub Pages aktivieren

1. Repository auf GitHub öffnen → **Settings → Pages**
2. Unter **Build and deployment** → **Source**: `Deploy from a branch`
3. Branch: `main` / Folder: `/ (root)` auswählen und speichern
4. Die leere Datei `.nojekyll` im Repo-Root stellt sicher, dass `backend/__init__.py` ausgeliefert wird.

## Lokal starten (Python-Server)

```bash
pip install -r requirements.txt
python server.py
```

Danach im Browser öffnen: `http://127.0.0.1:8765/`

---

## English Summary

**PrintForge 3D Studio** converts Minecraft skins (presets, PNG uploads, or username lookup) and parametric CAD / voxel scenes into **watertight, 2-manifold multi-color `.3mf` files** with glue-free snap-fit pegs, dovetails, and pixel inlays.

- **GitHub Pages (Browser Mode):** Runs the exact `backend/*.py` modules client-side via **Pyodide** (WebAssembly Python + `numpy` + `Pillow`) inside a Web Worker. Requires internet access on first load (~10–20 s) for Pyodide CDN (`cdn.jsdelivr.net`) and CORS-friendly skin lookup (`mc-heads.net` / `minotar.net`). Enable via **Settings → Pages → Deploy from a branch → `main` / `/ (root)`**.
- **Local Server Mode:** Run `pip install -r requirements.txt && python server.py` and open `http://127.0.0.1:8765/` (supports direct Mojang API skin lookups and offline operation).
