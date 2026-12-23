"""modules/sd_cpp/worker.py - model-agnostic image & video worker supervising stable-diffusion.cpp (sd-server + sd-cli).
Verified against Magpie core/services.py (shared process group for atomic kill_tree) and core/contain.py (trust_env=False
loopback inside Linux netns) plus Dec 2026 stable-diffusion.cpp native /sdcpp/v1/{img_gen,vid_gen} schema."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shlex
import socket
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException
from PIL import Image, PngImagePlugin
from pydantic import BaseModel, ConfigDict

import listing

# --- Configuration ---

IMAGE_DIR = Path(os.environ.get("IMAGE_DIR") or Path.cwd() / "image_models")
TEXT_MODELS_DIR = Path(os.environ["TEXT_MODELS_DIR"]) if os.environ.get("TEXT_MODELS_DIR") else None
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR") or Path.cwd() / "outputs")
EMBED_VAULT_DIR = Path(os.environ.get("EMBED_VAULT_DIR") or Path.cwd() / "vault")
SD_SERVER_BIN = os.environ.get("SD_SERVER_BIN") or "sd-server"
SD_CLI_BIN = os.environ.get("SD_CLI_BIN") or "sd-cli"
BACKEND_MODE = (os.environ.get("SD_BACKEND_MODE") or "server").strip().lower()
DEFAULT_MODEL = os.environ.get("SD_DEFAULT_MODEL") or ""
DEFAULT_OFFLOAD = os.environ.get("SD_DEFAULT_OFFLOAD") or "clip_cpu"
DEFAULT_FA = os.environ.get("SD_DIFFUSION_FA", "1") != "0"
DEFAULT_VAE_TILING = os.environ.get("SD_VAE_TILING", "1") != "0"
EXTRA_SERVER_ARGS = shlex.split(os.environ.get("SD_EXTRA_SERVER_ARGS") or "")

SLOT_CLI_FLAGS = {
    "llm": "--llm",
    "llm_vision": "--llm_vision",
    "vae": "--vae",
    "t5xxl": "--t5xxl",
    "clip_vision": "--clip_vision",
}

# --- Worker State & Locking ---

GPU_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "status": "ready",
    "backend": "sd_cpp",
    "backend_mode": BACKEND_MODE,
    "busy": False,
    "stop_requested": False,
    "job_id": None,
    "sd_job_id": None,
    "loaded_model": None,
    "active_recipe": None,
    "active_family": None,
    "active_profile": None,
    "step": 0,
    "total": 0,
    "stage": "idle",
    "started_at": None,
    "last_error": None,
    "server_port": None,
    "server_pid": None,
    "server_signature": None
}
_SD_PROC: subprocess.Popen | None = None
_CLI_PROC: subprocess.Popen | None = None

# --- Request Schemas (Exact Superset of Magpie/modules/image/worker.py) ---

class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    prompt: Optional[str] = ""
    negative_prompt: Optional[str] = ""
    embed_job_id: Optional[str] = None
    image_path: Optional[str] = None
    image: Optional[str] = None
    mask_image: Optional[str] = None
    reference_image: Optional[str] = None
    reference_images: list[str] = []
    control_image: Optional[str] = None
    control_strength: Optional[float] = 0.8
    strength: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    sigmas: Optional[str] = None
    shift: Optional[float] = None
    seed: int = -1
    model_path: Optional[str] = None
    recipe: Optional[str] = None
    loras: list[Any] = []
    vae_tiling: Optional[bool] = None
    offload_mode: Optional[str] = None
    rgba: bool = False
    layout_json: Optional[str] = None
    sequence_dir: Optional[str] = None
    output_name: Optional[str] = None
    meta: list[str] = ["prompt", "negative_prompt", "width", "height", "guidance_scale", "steps", "seed", "loras", "model_path", "recipe", "rgba"]

class SequenceRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    items: list[dict[str, Any]] = []
    sequence_dir: Optional[str] = None
    defaults: dict[str, Any] = {}

class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    mode: str = "text_to_video"
    prompt: str = ""
    negative_prompt: str = ""
    image: Optional[str] = None
    end_image: Optional[str] = None
    model_path: Optional[str] = None
    recipe: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    frames: Optional[int] = None
    fps: Optional[int] = None
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    shift: Optional[float] = None
    seed: int = -1
    loras: list[Any] = []
    offload_mode: Optional[str] = None
    output_format: str = "gif"

# --- Utility Helpers ---

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])

def _align(val: int, mult: int) -> int:
    if mult <= 1: return val
    return max(mult, int(round(val / mult)) * mult)

def _unique_path(base_dir: Path, stem: str, ext: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    clean = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem).strip("_") or "image"
    cand = base_dir / f"{clean}{ext}"
    idx = 2
    while cand.exists():
        cand = base_dir / f"{clean}_{idx}{ext}"
        idx += 1
    return cand

def _kill_child(proc: subprocess.Popen | None) -> None:
    """Terminate a child process directly (kept in the worker's own process group so Magpie kill_tree reaps both)."""
    if proc is None or proc.poll() is not None: return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass

def _read_vault_prompt(embed_job_id: str | None) -> str:
    if not embed_job_id: return ""
    job_dir = EMBED_VAULT_DIR / "jobs" / str(embed_job_id)
    for name in ("meta.json", "job.json", "request.json"):
        fp = job_dir / name
        if fp.is_file():
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                txt = data.get("prompt") or data.get("text") or ""
                if txt: return str(txt)
            except Exception:
                continue
    return ""

def _load_image_b64_and_size(val: str | None) -> tuple[str | None, tuple[int, int] | None]:
    """Normalize a data URI or OUTPUT_DIR-relative path into raw base64 and pixel dimensions."""
    if not val: return None, None
    s = str(val).strip()
    if s.startswith("data:image/"):
        b64 = s.split(",", 1)[1]
        raw = base64.b64decode(b64)
        with Image.open(io.BytesIO(raw)) as im:
            return s, im.size
    p = Path(s)
    if not p.is_absolute(): p = OUTPUT_DIR / p
    if not p.is_file(): raise HTTPException(status_code=400, detail=f"Image file not found: {val}")
    raw = p.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        size = im.size
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}", size

def _save_temp_image(val: str | None, tmp_dir: Path, name: str) -> Path | None:
    if not val: return None
    s = str(val).strip()
    if s.startswith("data:image/"):
        raw = base64.b64decode(s.split(",", 1)[1])
        out = tmp_dir / f"{name}.png"
        out.write_bytes(raw)
        return out
    p = Path(s)
    if not p.is_absolute(): p = OUTPUT_DIR / p
    if not p.is_file(): raise HTTPException(status_code=400, detail=f"Image file not found: {val}")
    return p

def _normalize_loras(loras: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in loras or []:
        if isinstance(item, dict):
            path = str(item.get("path") or item.get("name") or "").strip()
            scale = float(item["scale"]) if item.get("scale") is not None else float(item.get("strength", 1.0))
            if path and scale != 0.0:
                out.append({"path": path, "multiplier": scale})
        elif isinstance(item, str) and item.strip():
            out.append({"path": item.strip(), "multiplier": 1.0})
    return out

def _apply_prompt_wrappers(prompt: str, profile: dict[str, Any], rgba: bool, layout_json: str | None) -> str:
    text = prompt.strip()
    if layout_json and layout_json.strip():
        sep = "\n"
        text = f"{text}{sep}{layout_json.strip()}" if text else layout_json.strip()
    if rgba:
        wrap = profile.get("rgba_wrap") or {}
        pref = str(wrap.get("prefix") or "")
        suf = str(wrap.get("suffix") or "")
        if pref and not text.lower().startswith(pref.strip().lower()):
            text = f"{pref}{text}"
        if suf and suf.strip().lower() not in text.lower():
            text = f"{text}{suf}"
    return text

def _select_model_entry(model_path: str | None, recipe: str | None, kind: str = "image") -> tuple[dict[str, Any], dict[str, Any]]:
    catalog = listing.scan_catalog(IMAGE_DIR, TEXT_MODELS_DIR)
    profiles = listing.load_profiles(IMAGE_DIR)
    models = catalog["models"]
    target = model_path or STATE.get("loaded_model") or DEFAULT_MODEL

    entry: dict[str, Any] | None = None
    if target:
        low = target.lower()
        entry = next((m for m in models if m["name"].lower() == low or Path(m["name"]).name.lower() == low or m["path"].lower() == low), None)
    if entry is None and recipe:
        entry = next((m for m in models if m.get("profile_id") == recipe or m.get("sd_recipe") == recipe), None)
    if entry is None:
        entry = next((m for m in models if (kind == "video" and "text_to_video" in m["capabilities"]) or (kind != "video" and "image_generate" in m["capabilities"])), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"No matching {kind} model found under {IMAGE_DIR}. Place GGUF/safetensors weights in diffusion_models/ or transformers/.")
    if entry.get("missing_components"):
        missing_str = ", ".join(entry["missing_components"])
        raise HTTPException(status_code=400, detail=f"""Model {entry['name']} is missing required components: {missing_str}""")
    prof = profiles.get(recipe or entry["profile_id"]) or profiles.get(entry["profile_id"]) or {}
    return entry, prof

# --- Model-Pinned Managed sd-server Lifecycle ---
# Launches sd-server with exact CLI paths (--diffusion-model, --llm, --llm_vision, --vae, --t5xxl, --sigmas)
# so shared encoders in text_models/gguf_local/ work outside --model-dir with zero weight duplication.

def _build_server_cmd(port: int, entry: dict[str, Any], profile: dict[str, Any], offload_mode: str, vae_tiling: bool, sigmas: str | None, eager: bool = False) -> list[str]:
    cmd = [
        SD_SERVER_BIN,
        "--listen-ip", "127.0.0.1",
        "--listen-port", str(port),
        "--model-dir", str(IMAGE_DIR),
        "--diffusion-model", entry["path"],
    ]
    for sk, sv in (entry.get("slots") or {}).items():
        if sk in SLOT_CLI_FLAGS and sv:
            cmd += [SLOT_CLI_FLAGS[sk], sv]
    lora_dir = IMAGE_DIR / "lora"
    if lora_dir.is_dir():
        cmd += ["--lora-model-dir", str(lora_dir)]
    if sigmas:
        cmd += ["--sigmas", str(sigmas)]
    if DEFAULT_FA:
        cmd += ["--attn-type", "off,diffusion=flash"]
    if vae_tiling:
        cmd.append("--vae-tiling")
    if offload_mode == "sequential":
        cmd.append("--offload-to-cpu")
    elif offload_mode == "clip_cpu":
        cmd.append("--clip-on-cpu")
    elif offload_mode == "vae_cpu":
        cmd.append("--vae-on-cpu")
    if eager:
        cmd.append("--eager-load")
    cmd += EXTRA_SERVER_ARGS
    return cmd

def _unload_sd_server() -> None:
    global _SD_PROC
    _kill_child(_SD_PROC)
    _SD_PROC = None
    with STATE_LOCK:
        STATE.update({
            "loaded_model": None,
            "active_recipe": None,
            "active_family": None,
            "active_profile": None,
            "server_port": None,
            "server_pid": None,
            "server_signature": None,
            "stage": "idle",
        })

def _ensure_sd_server(entry: dict[str, Any], profile: dict[str, Any], offload_mode: str, vae_tiling: bool, sigmas: str | None, eager: bool = False) -> int:
    global _SD_PROC
    slots_sig = tuple(sorted((entry.get("slots") or {}).items()))
    sig = (entry["path"], slots_sig, offload_mode, vae_tiling, sigmas or "", tuple(EXTRA_SERVER_ARGS))
    if _SD_PROC is not None and _SD_PROC.poll() is None and STATE.get("server_signature") == sig and STATE.get("server_port"):
        return int(STATE["server_port"])
    _unload_sd_server()
    port = _free_port()
    cmd = _build_server_cmd(port, entry, profile, offload_mode, vae_tiling, sigmas, eager=eager)
    try:
        # Deliberately keep child in worker's own process group so Magpie core/services.py kill_tree reaps both!
        _SD_PROC = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"sd-server binary not found at {SD_SERVER_BIN}: {exc}") from exc

    deadline = time.monotonic() + (180.0 if eager else 60.0)
    url = f"http://127.0.0.1:{port}/sdcpp/v1/capabilities"
    with httpx.Client(timeout=2.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            if _SD_PROC.poll() is not None:
                out = _SD_PROC.stdout.read().decode("utf-8", errors="replace")[-1500:] if _SD_PROC.stdout else ""
                raise HTTPException(status_code=503, detail=f"sd-server exited during startup (code {_SD_PROC.returncode}): {out}")
            try:
                r = client.get(url)
                if r.status_code < 500:
                    with STATE_LOCK:
                        STATE.update({
                            "loaded_model": entry["name"],
                            "active_recipe": entry.get("sd_recipe"),
                            "active_family": entry.get("family"),
                            "active_profile": entry.get("profile_id"),
                            "server_port": port,
                            "server_pid": _SD_PROC.pid,
                            "server_signature": sig,
                        })
                    return port
            except Exception:
                pass
            time.sleep(0.25)
    _unload_sd_server()
    raise HTTPException(status_code=504, detail="Timed out waiting for sd-server to become ready.")

# --- Native Dec 2026 /sdcpp/v1/{img_gen,vid_gen} Payload Builders ---

def _build_sdcpp_img_payload(req: GenerationRequest, profile: dict[str, Any], prompt_text: str, init_uri: str | None, mask_uri: str | None, ref_uris: list[str], ctrl_uri: str | None, width: int, height: int, steps: int, cfg: float) -> dict[str, Any]:
    defs = profile.get("defaults") or {}
    sample_params: dict[str, Any] = {
        "sample_steps": steps,
        "guidance": {"txt_cfg": cfg},
    }
    sampler = req.sampler if req.sampler else defs.get("sampler")
    if sampler: sample_params["sample_method"] = sampler
    scheduler = req.scheduler if req.scheduler else defs.get("scheduler")
    if scheduler: sample_params["scheduler"] = scheduler
    shift = req.shift if req.shift is not None else defs.get("shift")
    if shift is not None: sample_params["flow_shift"] = float(shift)

    payload: dict[str, Any] = {
        "prompt": prompt_text,
        "negative_prompt": req.negative_prompt or "",
        "width": width,
        "height": height,
        "seed": req.seed,
        "output_format": "png",
        "sample_params": sample_params,
    }
    if init_uri:
        payload["init_image"] = init_uri
        payload["strength"] = float(req.strength) if req.strength is not None else 0.75
    if mask_uri: payload["mask_image"] = mask_uri
    if ref_uris: payload["ref_images"] = ref_uris
    if ctrl_uri:
        payload["control_image"] = ctrl_uri
        if req.control_strength is not None: payload["control_strength"] = float(req.control_strength)
    loras = _normalize_loras(req.loras)
    if loras: payload["lora"] = loras
    return payload

def _save_png_with_meta(raw_bytes: bytes, dest: Path, meta: dict[str, Any], keep_alpha: bool) -> str:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        if keep_alpha and im.mode != "RGBA": im = im.convert("RGBA")
        info = PngImagePlugin.PngInfo()
        info.add_text("portal_meta", json.dumps(meta, ensure_ascii=False))
        im.save(dest, format="PNG", pnginfo=info)
    return dest.relative_to(OUTPUT_DIR).as_posix()

def _extract_image_bytes(job_body: dict[str, Any]) -> bytes:
    res = job_body.get("result") or job_body
    for key in ("images", "data", "outputs"):
        items = res.get(key)
        if isinstance(items, list) and items:
            first = items[0]
            if isinstance(first, str):
                b64 = first.split(",", 1)[1] if first.startswith("data:") else first
                return base64.b64decode(b64)
            if isinstance(first, dict):
                b64_val = first.get("b64_json") or first.get("base64") or first.get("image") or first.get("data")
                if b64_val:
                    s = str(b64_val)
                    return base64.b64decode(s.split(",", 1)[1] if s.startswith("data:") else s)
    raise HTTPException(status_code=502, detail=f"Unexpected sd-server result payload keys: {list(res.keys())}")

# --- Execution Paths (sd-server & sd-cli) ---

def _run_via_server(payload: dict[str, Any], entry: dict[str, Any], profile: dict[str, Any], offload_mode: str, vae_tiling: bool, sigmas: str | None, endpoint: str = "/sdcpp/v1/img_gen") -> dict[str, Any]:
    port = _ensure_sd_server(entry, profile, offload_mode, vae_tiling, sigmas, eager=False)
    base = f"http://127.0.0.1:{port}"
    timeout = httpx.Timeout(connect=10.0, read=3600.0, write=60.0, pool=10.0)
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        r = client.post(f"{base}{endpoint}", json=payload)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"sd-server rejected job ({r.status_code}): {r.text[:1000]}")
        body = r.json()
        sd_job_id = body.get("id") or body.get("job_id")
        if not sd_job_id: return body
        with STATE_LOCK:
            STATE["sd_job_id"] = sd_job_id
            STATE["stage"] = body.get("status") or "queued"
        while True:
            if STATE.get("stop_requested"):
                try: client.post(f"{base}/sdcpp/v1/jobs/{sd_job_id}/cancel")
                except Exception: pass
                raise HTTPException(status_code=409, detail="stopped")
            jr = client.get(f"{base}/sdcpp/v1/jobs/{sd_job_id}")
            if jr.status_code >= 400:
                raise HTTPException(status_code=502, detail=f"sd-server job poll failed ({jr.status_code}): {jr.text[:500]}")
            jbody = jr.json()
            prog = jbody.get("progress") or {}
            with STATE_LOCK:
                STATE["stage"] = jbody.get("status") or STATE["stage"]
                if isinstance(prog, dict):
                    if prog.get("step") is not None: STATE["step"] = int(prog["step"])
                    if prog.get("total") is not None or prog.get("steps") is not None:
                        STATE["total"] = int(prog["total"] if prog.get("total") is not None else prog["steps"])
            st = str(jbody.get("status") or "").lower()
            if st in ("completed", "succeeded", "done"): return jbody
            if st in ("cancelled", "canceled"): raise HTTPException(status_code=409, detail="stopped")
            if st in ("failed", "error"):
                err_val = jbody.get("error") or jbody
                raise HTTPException(status_code=500, detail=f"sd-server job failed: {err_val}")
            time.sleep(0.35)

def _run_via_cli(req: GenerationRequest, entry: dict[str, Any], profile: dict[str, Any], prompt_text: str, width: int, height: int, steps: int, cfg: float, offload_mode: str, vae_tiling: bool, sigmas: str | None, dest: Path) -> bytes:
    global _CLI_PROC
    defs = profile.get("defaults") or {}
    slots = entry.get("slots") or {}
    tmp_dir = OUTPUT_DIR / ".sd_cpp_tmp" / uuid.uuid4().hex
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        cmd = [SD_CLI_BIN, "--diffusion-model", entry["path"], "-p", prompt_text, "-W", str(width), "-H", str(height), "--steps", str(steps), "--cfg-scale", str(cfg), "--seed", str(req.seed), "-o", str(dest)]
        if req.negative_prompt: cmd += ["-n", req.negative_prompt]
        for sk, sv in slots.items():
            if sk in SLOT_CLI_FLAGS and sv: cmd += [SLOT_CLI_FLAGS[sk], sv]
        sampler = req.sampler if req.sampler else defs.get("sampler")
        if sampler: cmd += ["--sampling-method", str(sampler)]
        if sigmas: cmd += ["--sigmas", str(sigmas)]
        shift = req.shift if req.shift is not None else defs.get("shift")
        if shift is not None: cmd += ["--flow-shift", str(shift)]
        if DEFAULT_FA: cmd += ["--attn-type", "off,diffusion=flash"]
        if vae_tiling: cmd.append("--vae-tiling")
        if offload_mode == "sequential": cmd.append("--offload-to-cpu")
        elif offload_mode == "clip_cpu": cmd.append("--clip-on-cpu")
        elif offload_mode == "vae_cpu": cmd.append("--vae-on-cpu")
        init_p = _save_temp_image(req.image or req.image_path, tmp_dir, "init")
        if init_p: cmd += ["-i", str(init_p), "--strength", str(req.strength if req.strength is not None else 0.75)]
        mask_p = _save_temp_image(req.mask_image, tmp_dir, "mask")
        if mask_p: cmd += ["--mask", str(mask_p)]
        refs = [r for r in ([req.reference_image] + list(req.reference_images or [])) if r]
        for idx, rval in enumerate(refs):
            rp = _save_temp_image(rval, tmp_dir, f"ref_{idx}")
            if rp: cmd += ["-r", str(rp)]
        ctrl_p = _save_temp_image(req.control_image, tmp_dir, "control")
        if ctrl_p: cmd += ["--control-net-image", str(ctrl_p), "--control-strength", str(req.control_strength if req.control_strength is not None else 0.8)]
        lora_dir = IMAGE_DIR / "lora"
        if lora_dir.is_dir(): cmd += ["--lora-model-dir", str(lora_dir)]
        loras = _normalize_loras(req.loras)
        if loras:
            tags = [f"""<lora:{Path(item['path']).stem}:{item['multiplier']}>""" for item in loras]
            cmd[cmd.index("-p") + 1] = f"""{prompt_text} {' '.join(tags)}""".strip()
        cmd += EXTRA_SERVER_ARGS
        _CLI_PROC = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out_lines: list[str] = []
        assert _CLI_PROC.stdout is not None
        for raw_ln in iter(_CLI_PROC.stdout.readline, b""):
            if STATE.get("stop_requested"):
                _kill_child(_CLI_PROC)
                raise HTTPException(status_code=409, detail="stopped")
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if ln: out_lines.append(ln)
        rc = _CLI_PROC.wait()
        if rc != 0 or not dest.is_file():
            tail = "\n".join(out_lines[-12:])
            raise HTTPException(status_code=500, detail=f"sd-cli failed (code {rc}): {tail}")
        return dest.read_bytes()
    finally:
        _CLI_PROC = None
        for fp in tmp_dir.glob("*"):
            try: fp.unlink()
            except Exception: pass
        try: tmp_dir.rmdir()
        except Exception: pass

# --- Core Generation & Video Routines ---

def _do_generate(req: GenerationRequest) -> dict[str, Any]:
    with GPU_LOCK:
        entry, profile = _select_model_entry(req.model_path, req.recipe, kind="image")
        defs = profile.get("defaults") or {}
        prompt_raw = (req.prompt or "").strip() or _read_vault_prompt(req.embed_job_id)
        if not prompt_raw and not (req.image or req.image_path or req.reference_image or req.reference_images):
            raise HTTPException(status_code=400, detail="Prompt or input image is required.")
        prompt_text = _apply_prompt_wrappers(prompt_raw, profile, req.rgba, req.layout_json)

        init_uri, init_size = _load_image_b64_and_size(req.image or req.image_path)
        mask_uri, _ = _load_image_b64_and_size(req.mask_image)
        ctrl_uri, _ = _load_image_b64_and_size(req.control_image)
        ref_inputs = [r for r in ([req.reference_image] + list(req.reference_images or [])) if r]
        ref_uris: list[str] = []
        first_ref_size: tuple[int, int] | None = None
        for rval in ref_inputs:
            uri, sz = _load_image_b64_and_size(rval)
            if uri:
                ref_uris.append(uri)
                if first_ref_size is None: first_ref_size = sz

        align = int(defs.get("align") or 16)
        ref_dim = init_size or first_ref_size
        w = int(req.width) if req.width is not None else int(defs.get("width") or 1024)
        h = int(req.height) if req.height is not None else int(defs.get("height") or 1024)
        if ref_dim is not None:
            if w == 0 and h == 0: w, h = ref_dim
            elif w == 0 and h > 0: w = int(round(h * (ref_dim[0] / max(1, ref_dim[1]))))
            elif h == 0 and w > 0: h = int(round(w * (ref_dim[1] / max(1, ref_dim[0]))))
        else:
            if w == 0: w = int(defs.get("width") or 1024)
            if h == 0: h = int(defs.get("height") or 1024)
        w = _align(max(64, w), align)
        h = _align(max(64, h), align)

        steps = int(req.steps) if req.steps is not None and req.steps > 0 else int(defs.get("steps") or 25)
        cfg = float(req.guidance_scale) if req.guidance_scale is not None else float(defs.get("guidance_scale") if defs.get("guidance_scale") is not None else 1.0)
        offload_mode = req.offload_mode if req.offload_mode else DEFAULT_OFFLOAD
        vae_tiling = req.vae_tiling if req.vae_tiling is not None else DEFAULT_VAE_TILING
        sigmas = req.sigmas if req.sigmas else defs.get("sigmas")
        job_id = uuid.uuid4().hex[:12]

        with STATE_LOCK:
            STATE.update({
                "busy": True, "stop_requested": False, "job_id": job_id, "sd_job_id": None,
                "loaded_model": entry["name"], "active_recipe": entry.get("sd_recipe"),
                "active_family": entry.get("family"), "active_profile": entry.get("profile_id"),
                "step": 0, "total": steps, "stage": "running",
                "started_at": datetime.now(timezone.utc).isoformat(), "last_error": None
            })

        t0 = time.monotonic()
        out_dir = OUTPUT_DIR / req.sequence_dir if req.sequence_dir else OUTPUT_DIR
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fam = entry.get("family", "sd")
        stem = req.output_name or f"{fam}_{stamp}"
        dest = _unique_path(out_dir, stem, ".png")

        try:
            if BACKEND_MODE == "cli":
                raw_png = _run_via_cli(req, entry, profile, prompt_text, w, h, steps, cfg, offload_mode, vae_tiling, sigmas, dest)
            else:
                payload = _build_sdcpp_img_payload(req, profile, prompt_text, init_uri, mask_uri, ref_uris, ctrl_uri, w, h, steps, cfg)
                job_res = _run_via_server(payload, entry, profile, offload_mode, vae_tiling, sigmas)
                raw_png = _extract_image_bytes(job_res)

            meta_record = {
                "prompt": prompt_text, "negative_prompt": req.negative_prompt or "",
                "model_path": entry["name"], "profile_id": entry["profile_id"],
                "family": entry["family"], "width": w, "height": h, "steps": steps,
                "guidance_scale": cfg, "seed": req.seed, "rgba": req.rgba,
                "loras": _normalize_loras(req.loras), "elapsed_s": round(time.monotonic() - t0, 2)
            }
            rel_out = _save_png_with_meta(raw_png, dest, meta_record, keep_alpha=req.rgba)
            return {
                "file_name": rel_out,
                "job_id": job_id,
                "model_path": entry["name"],
                "profile_id": entry["profile_id"],
                "width": w,
                "height": h,
                "steps": steps,
                "guidance_scale": cfg,
                "rgba": req.rgba,
                "elapsed_s": meta_record["elapsed_s"]
            }
        except HTTPException as exc:
            with STATE_LOCK: STATE["last_error"] = str(exc.detail)
            raise
        except Exception as exc:
            with STATE_LOCK: STATE["last_error"] = str(exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            with STATE_LOCK: STATE.update({"busy": False, "stage": "idle", "sd_job_id": None})

def _do_video(req: VideoRequest) -> dict[str, Any]:
    with GPU_LOCK:
        entry, profile = _select_model_entry(req.model_path, req.recipe, kind="video")
        defs = profile.get("defaults") or {}
        init_uri, _ = _load_image_b64_and_size(req.image)
        end_uri, _ = _load_image_b64_and_size(req.end_image)
        align = int(defs.get("align") or 16)
        w = _align(req.width if req.width is not None and req.width > 0 else int(defs.get("width") or 832), align)
        h = _align(req.height if req.height is not None and req.height > 0 else int(defs.get("height") or 480), align)
        frames = int(req.frames) if req.frames is not None and req.frames > 0 else int(defs.get("video_frames") or 33)
        fps = int(req.fps) if req.fps is not None and req.fps > 0 else int(defs.get("fps") or 16)
        steps = int(req.steps) if req.steps is not None and req.steps > 0 else int(defs.get("steps") or 25)
        cfg = float(req.guidance_scale) if req.guidance_scale is not None else float(defs.get("guidance_scale") or 5.0)
        offload_mode = req.offload_mode if req.offload_mode else DEFAULT_OFFLOAD
        sigmas = defs.get("sigmas")

        sample_params: dict[str, Any] = {"sample_steps": steps, "guidance": {"txt_cfg": cfg}}
        if defs.get("sampler"): sample_params["sample_method"] = defs["sampler"]
        if defs.get("scheduler"): sample_params["scheduler"] = defs["scheduler"]
        shift = req.shift if req.shift is not None else defs.get("shift")
        if shift is not None: sample_params["flow_shift"] = float(shift)

        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt or "",
            "width": w,
            "height": h,
            "video_frames": frames,
            "fps": fps,
            "seed": req.seed,
            "sample_params": sample_params,
        }
        if init_uri: payload["init_image"] = init_uri
        if end_uri: payload["end_image"] = end_uri
        loras = _normalize_loras(req.loras)
        if loras: payload["lora"] = loras

        with STATE_LOCK:
            STATE.update({
                "busy": True, "stop_requested": False, "loaded_model": entry["name"],
                "active_recipe": entry.get("sd_recipe"), "active_family": entry.get("family"),
                "step": 0, "total": steps, "stage": "running_video",
                "started_at": datetime.now(timezone.utc).isoformat(), "last_error": None
            })
        try:
            job_res = _run_via_server(payload, entry, profile, offload_mode, DEFAULT_VAE_TILING, sigmas, endpoint="/sdcpp/v1/vid_gen")
            res = job_res.get("result") or job_res
            frames_data = res.get("frames") or res.get("images") or []
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            seq_dir = OUTPUT_DIR / f"video_{stamp}"
            seq_dir.mkdir(parents=True, exist_ok=True)
            saved_frames: list[Path] = []
            for idx, item in enumerate(frames_data):
                s = item if isinstance(item, str) else (item.get("b64_json") or item.get("data") or "")
                raw = base64.b64decode(s.split(",", 1)[1] if s.startswith("data:") else s)
                fp = seq_dir / f"frame_{idx:04d}.png"
                fp.write_bytes(raw)
                saved_frames.append(fp)
            fmt = req.output_format.lower() if req.output_format else "gif"
            out_file = _unique_path(OUTPUT_DIR, f"clip_{stamp}", f".{fmt}")
            if saved_frames and fmt == "gif":
                imgs = [Image.open(fp).convert("RGBA") for fp in saved_frames]
                imgs[0].save(out_file, save_all=True, append_images=imgs[1:], duration=int(1000 / max(1, fps)), loop=0)
            elif saved_frames:
                subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(seq_dir / "frame_%04d.png"), "-pix_fmt", "yuv420p", str(out_file)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {
                "file_name": out_file.relative_to(OUTPUT_DIR).as_posix() if out_file.is_file() else seq_dir.relative_to(OUTPUT_DIR).as_posix(),
                "frames_dir": seq_dir.relative_to(OUTPUT_DIR).as_posix(),
                "frame_count": len(saved_frames),
                "fps": fps,
                "model_path": entry["name"]
            }
        except HTTPException as exc:
            with STATE_LOCK: STATE["last_error"] = str(exc.detail)
            raise
        except Exception as exc:
            with STATE_LOCK: STATE["last_error"] = str(exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            with STATE_LOCK: STATE.update({"busy": False, "stage": "idle", "sd_job_id": None})

# --- FastAPI App & Sunbird Painter Action Endpoints ---

@asynccontextmanager
async def lifespan(_app: FastAPI):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    yield
    _kill_child(_CLI_PROC)
    _unload_sd_server()

app = FastAPI(title="Magpie sd_cpp Worker", lifespan=lifespan)

@app.get("/system/status")
async def system_status():
    with STATE_LOCK: snap = dict(STATE)
    snap["sd_server_bin_exists"] = Path(SD_SERVER_BIN).is_file()
    snap["sd_cli_bin_exists"] = Path(SD_CLI_BIN).is_file()
    snap["image_dir"] = str(IMAGE_DIR)
    return snap

@app.get("/system/progress")
async def system_progress():
    with STATE_LOCK:
        return {
            "busy": STATE["busy"],
            "job_id": STATE["job_id"],
            "step": STATE["step"],
            "total": STATE["total"],
            "stage": STATE["stage"],
            "loaded_model": STATE["loaded_model"],
            "started_at": STATE["started_at"]
        }

@app.post("/system/load")
async def system_load(model_path: Optional[str] = None, model: Optional[str] = None, offload_mode: Optional[str] = None):
    """Eagerly load the selected model into sd-server (Sunbird Painter > Load button)."""
    def _do_load():
        with GPU_LOCK:
            entry, profile = _select_model_entry(model_path or model, None, kind="image")
            defs = profile.get("defaults") or {}
            port = _ensure_sd_server(entry, profile, offload_mode or DEFAULT_OFFLOAD, DEFAULT_VAE_TILING, defs.get("sigmas"), eager=True)
            return {"status": "loaded", "loaded_model": entry["name"], "profile_id": entry["profile_id"], "server_port": port}
    return await asyncio.to_thread(_do_load)

@app.post("/system/unload")
async def system_unload():
    """Stop sd-server and free all GPU/unified RAM while keeping worker alive (Sunbird Painter > Unload button)."""
    def _do_unload():
        with GPU_LOCK:
            _unload_sd_server()
            return {"status": "unloaded", "loaded_model": None}
    return await asyncio.to_thread(_do_unload)

@app.post("/system/clear_error")
async def system_clear_error():
    with STATE_LOCK:
        STATE["last_error"] = None
    return {"status": "ok", "last_error": None}

@app.post("/system/stop")
async def system_stop():
    with STATE_LOCK:
        STATE["stop_requested"] = True
        sd_job_id = STATE.get("sd_job_id")
        port = STATE.get("server_port")
    if sd_job_id and port:
        try:
            async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
                await client.post(f"http://127.0.0.1:{port}/sdcpp/v1/jobs/{sd_job_id}/cancel")
        except Exception:
            pass
    if _CLI_PROC is not None: _kill_child(_CLI_PROC)
    return {"status": "stopping", "job_id": STATE.get("job_id")}

@app.get("/models")
async def list_models():
    return await asyncio.to_thread(listing.scan_catalog, IMAGE_DIR, TEXT_MODELS_DIR)

@app.get("/recipes")
async def list_recipes():
    profiles = await asyncio.to_thread(listing.load_profiles, IMAGE_DIR)
    return {"recipes": list(profiles.values())}

@app.post("/generate")
async def generate(req: GenerationRequest):
    return await asyncio.to_thread(_do_generate, req)

@app.post("/generate/sequence")
async def generate_sequence(req: SequenceRequest):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seq_dir = req.sequence_dir or f"seq_{stamp}"
    results = []
    for idx, item in enumerate(req.items):
        merged = dict(req.defaults)
        merged.update(item)
        merged["sequence_dir"] = seq_dir
        merged.setdefault("output_name", f"frame_{idx:04d}")
        results.append(await asyncio.to_thread(_do_generate, GenerationRequest(**merged)))
    return {"sequence_dir": seq_dir, "count": len(results), "results": results}

@app.post("/video")
async def video(req: VideoRequest):
    return await asyncio.to_thread(_do_video, req)
