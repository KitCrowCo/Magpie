"""modules/svg/worker.py - FastAPI worker converting PNG/RGBA/JPG images into clean SVG files via VTracer."""
from __future__ import annotations

import asyncio
import base64
import io
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR") or Path.cwd() / "outputs")

PRESETS: dict[str, dict[str, Any]] = {
    "icon_clean": {"colormode": "color", "hierarchical": "stacked", "mode": "spline", "filter_speckle": 6, "color_precision": 5, "layer_difference": 24, "corner_threshold": 60, "length_threshold": 4.0, "max_iterations": 10, "splice_threshold": 45, "path_precision": 3},
    "illustration": {"colormode": "color", "hierarchical": "stacked", "mode": "spline", "filter_speckle": 4, "color_precision": 6, "layer_difference": 16, "corner_threshold": 60, "length_threshold": 4.0, "max_iterations": 10, "splice_threshold": 45, "path_precision": 3},
    "diagram_sharp": {"colormode": "color", "hierarchical": "cutout", "mode": "polygon", "filter_speckle": 4, "color_precision": 6, "layer_difference": 20, "corner_threshold": 45, "length_threshold": 3.5, "max_iterations": 10, "splice_threshold": 45, "path_precision": 3},
    "lineart_bw": {"colormode": "binary", "hierarchical": "stacked", "mode": "spline", "filter_speckle": 4, "color_precision": 6, "layer_difference": 16, "corner_threshold": 60, "length_threshold": 4.0, "max_iterations": 10, "splice_threshold": 45, "path_precision": 3},
}

class VectorizeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    image: str
    preset: str = "icon_clean"
    colormode: Optional[str] = None
    hierarchical: Optional[str] = None
    mode: Optional[str] = None
    filter_speckle: Optional[int] = None
    color_precision: Optional[int] = None
    layer_difference: Optional[int] = None
    corner_threshold: Optional[int] = None
    length_threshold: Optional[float] = None
    max_iterations: Optional[int] = None
    splice_threshold: Optional[int] = None
    path_precision: Optional[int] = None
    output_name: Optional[str] = None

def _unique_path(base_dir: Path, stem: str, ext: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    clean = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem).strip("_") or "vector"
    cand = base_dir / f"{clean}{ext}"
    idx = 2
    while cand.exists():
        cand = base_dir / f"{clean}_{idx}{ext}"
        idx += 1
    return cand

def _decode_image_bytes(val: str) -> bytes:
    s = str(val or "").strip()
    if not s: raise HTTPException(status_code=400, detail="image is required")
    if s.startswith("data:image/"):
        return base64.b64decode(s.split(",", 1)[1])
    p = Path(s)
    if not p.is_absolute(): p = OUTPUT_DIR / p
    if not p.is_file(): raise HTTPException(status_code=400, detail=f"Image file not found: {val}")
    return p.read_bytes()

def _do_vectorize(req: VectorizeRequest) -> dict[str, Any]:
    import vtracer
    t0 = time.monotonic()
    raw = _decode_image_bytes(req.image)
    opts = dict(PRESETS.get(req.preset) or PRESETS["icon_clean"])
    for key in ("colormode", "hierarchical", "mode", "filter_speckle", "color_precision", "layer_difference", "corner_threshold", "length_threshold", "max_iterations", "splice_threshold", "path_precision"):
        val = getattr(req, key, None)
        if val not in (None, ""): opts[key] = val

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = _unique_path(OUTPUT_DIR, req.output_name or f"svg_{stamp}", ".svg")
    with tempfile.TemporaryDirectory(prefix="vtracer_") as td:
        inp = Path(td) / "input.png"
        with Image.open(io.BytesIO(raw)) as im:
            # Preserve alpha channel cleanly for transparent RGBA PNGs from Qwen-Image-2.1
            im.convert("RGBA").save(inp, format="PNG")
        vtracer.convert_image_to_svg_py(str(inp), str(dest), **opts)

    if not dest.is_file():
        raise HTTPException(status_code=500, detail="vtracer did not produce an output SVG file")
    svg_bytes = dest.stat().st_size
    return {
        "file_name": dest.relative_to(OUTPUT_DIR).as_posix(),
        "bytes": svg_bytes,
        "preset": req.preset,
        "elapsed_s": round(time.monotonic() - t0, 3)
    }

app = FastAPI(title="Magpie SVG VTracer Worker")

@app.get("/system/status")
async def system_status():
    return {"status": "ready", "backend": "vtracer", "presets": sorted(PRESETS.keys())}

@app.post("/vectorize")
async def vectorize(req: VectorizeRequest):
    return await asyncio.to_thread(_do_vectorize, req)
