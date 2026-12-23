"""modules/sd_cpp/listing.py - data-driven model, companion-component, and LoRA discovery for stable-diffusion.cpp.
Pure stdlib so Magpie lists models while the worker is stopped. Reuses shared LLM GGUFs in text_models/gguf_local/
and emits fit_ram_gb / native_encode facts consumed directly by Aviary fit.py and steps.py."""
from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WEIGHT_EXTS = {".gguf", ".safetensors", ".ckpt", ".pt", ".pth"}
MODEL_SUBDIRS = ("diffusion_models", "transformers", "checkpoints", "video")
AUX_SUBDIRS = ("text_encoders", "llm", "vae", "VAE", "clip", "clip_vision", "controlnet", "upscalers")
GGUF_TYPE_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def _gguf_str(f) -> str:
    raw = f.read(8)
    if len(raw) < 8: raise EOFError("short gguf string length")
    n = struct.unpack("<Q", raw)[0]
    if n > 1_000_000: raise ValueError("implausible gguf string length")
    return f.read(n).decode("utf-8", errors="replace")

def _gguf_val(f, vtype: int) -> Any:
    if vtype == 8: return _gguf_str(f)
    if vtype == 9:
        hdr = f.read(12)
        if len(hdr) < 12: raise EOFError("short gguf array header")
        etype, count = struct.unpack("<IQ", hdr)
        if count > 4096: return f"<array:{count}>"
        return [_gguf_val(f, etype) for _ in range(count)]
    fmt = GGUF_TYPE_FMT.get(vtype)
    if fmt is None: raise ValueError(f"unknown gguf type {vtype}")
    sz = struct.calcsize(fmt)
    data = f.read(sz)
    if len(data) < sz: raise EOFError("short gguf scalar")
    return struct.unpack(fmt, data)[0]

def probe_gguf_header(path: Path) -> dict[str, Any]:
    """Read general.architecture and general.name from a GGUF header without loading weights."""
    if path.suffix.lower() != ".gguf": return {}
    meta: dict[str, Any] = {}
    try:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF": return {}
            _ver, _tc, kv_count = struct.unpack("<IQQ", f.read(20))
            for _ in range(min(kv_count, 256)):
                key = _gguf_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                val = _gguf_val(f, vtype)
                if key in ("general.architecture", "general.name", "general.file_type", "general.quantization_version"):
                    meta[key] = val
    except Exception:
        return meta
    return meta

def resolve_roots(ctx: Any = None) -> tuple[Path, Path | None]:
    """Resolve image_models and optional text_models directories from Magpie ctx or env."""
    img_root: Path | None = None
    txt_root: Path | None = None
    if ctx is not None:
        locs = getattr(ctx, "locations", None) or (ctx.get("locations") if isinstance(ctx, dict) else None)
        if isinstance(locs, dict):
            if locs.get("image_models"): img_root = Path(locs["image_models"])
            if locs.get("text_models"): txt_root = Path(locs["text_models"])
    if img_root is None:
        env_img = os.environ.get("IMAGE_DIR") or os.environ.get("SD_IMAGE_DIR")
        img_root = Path(env_img) if env_img else Path.cwd() / "image_models"
    if txt_root is None:
        env_txt = os.environ.get("TEXT_MODELS_DIR") or os.environ.get("ENCODER_MODELS")
        txt_root = Path(env_txt) if env_txt else None
    return img_root, txt_root

def load_profiles(img_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load shipped profiles.json and merge any user profiles from image_models/recipes/*.json."""
    profiles: dict[str, dict[str, Any]] = {}
    shipped = HERE / "profiles.json"
    if shipped.is_file():
        data = json.loads(shipped.read_text(encoding="utf-8"))
        for pid, cfg in (data.get("profiles") or {}).items():
            profiles[pid] = dict(cfg, id=pid, source="shipped")
    if img_root is not None:
        user_dir = img_root / "recipes"
        if user_dir.is_dir():
            for fp in sorted(user_dir.glob("*.json")):
                try: raw = json.loads(fp.read_text(encoding="utf-8"))
                except Exception: continue
                if isinstance(raw, dict) and isinstance(raw.get("profiles"), dict):
                    for pid, cfg in raw["profiles"].items():
                        profiles[pid] = dict(cfg, id=pid, source=fp.name)
                elif isinstance(raw, dict) and (raw.get("id") or raw.get("sd_recipe")):
                    pid = str(raw.get("id") or fp.stem)
                    profiles[pid] = dict(raw, id=pid, source=fp.name)
    return profiles

def _walk_weights(root: Path, exts: set[str] = WEIGHT_EXTS) -> list[Path]:
    found: list[Path] = []
    if not root.is_dir(): return found
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=True):
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix.lower() in exts: found.append(p)
    return found

def _rel_posix(path: Path, root: Path) -> str:
    try: return path.relative_to(root).as_posix()
    except ValueError: return path.as_posix()

def collect_aux_pool(img_root: Path, txt_root: Path | None) -> list[tuple[str, Path]]:
    """Collect candidate encoder/VAE/mmproj/ControlNet files across image_models and shared text_models."""
    pool: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for sub in AUX_SUBDIRS:
        for p in _walk_weights(img_root / sub):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                pool.append((_rel_posix(p, img_root), p))
    if img_root.is_dir():
        for p in sorted(img_root.iterdir()):
            if p.is_file() and p.suffix.lower() in WEIGHT_EXTS:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    pool.append((_rel_posix(p, img_root), p))
    if txt_root is not None and txt_root.is_dir():
        for sub in ("gguf_local", ""):
            base = txt_root / sub if sub else txt_root
            if not base.is_dir(): continue
            for p in _walk_weights(base, {".gguf"}):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    pool.append((f"text_models/{_rel_posix(p, txt_root)}", p))
    return pool

def _match_patterns(text: str, patterns: list[str], exclude: list[str] | None = None) -> bool:
    low = text.lower()
    if exclude and any(re.search(pat, low, re.IGNORECASE) for pat in exclude): return False
    return any(re.search(pat, low, re.IGNORECASE) for pat in patterns)

def match_profile(rel_path: str, gguf_meta: dict[str, Any], profiles: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    haystack = " ".join(str(x) for x in (rel_path, gguf_meta.get("general.name", ""), gguf_meta.get("general.architecture", "")) if x)
    for prof in profiles.values():
        pats = prof.get("match") or []
        if pats and _match_patterns(haystack, pats): return prof
    return None

def resolve_slots(profile: dict[str, Any], aux_pool: list[tuple[str, Path]]) -> tuple[dict[str, str], list[str]]:
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for slot_name, spec in (profile.get("slots") or {}).items():
        pats = spec.get("patterns") or []
        excl = spec.get("exclude") or []
        hit = next(((label, path) for label, path in aux_pool if _match_patterns(label, pats, excl)), None)
        if hit is not None:
            resolved[slot_name] = str(hit[1])
        elif spec.get("required"):
            joined = " | ".join(pats)
            missing.append(f"{slot_name} ({joined})")
    return resolved, missing

def _caps_for_profile(profile: dict[str, Any] | None) -> list[str]:
    if profile is None: return ["image_generate", "image_sequence"]
    if profile.get("kind") == "video":
        caps = ["text_to_video", "image_to_video"]
        if (profile.get("features") or {}).get("start_end_frames"): caps.append("start_end_to_video")
        return caps
    return ["image_generate", "image_sequence"]

def scan_catalog(img_root: Path, txt_root: Path | None = None) -> dict[str, Any]:
    """Return full catalog of discovered diffusion/video models, resolved companion slots, profiles, and LoRAs."""
    profiles = load_profiles(img_root)
    aux_pool = collect_aux_pool(img_root, txt_root)
    model_entries: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    for sub in MODEL_SUBDIRS:
        for p in _walk_weights(img_root / sub):
            rp = p.resolve()
            if rp in seen_paths: continue
            seen_paths.add(rp)
            rel = _rel_posix(p, img_root)
            if "mmproj" in rel.lower() or "vae" in p.name.lower(): continue
            meta = probe_gguf_header(p)
            prof = match_profile(rel, meta, profiles)
            slots, missing = resolve_slots(prof, aux_pool) if prof else ({}, [])
            st = p.stat()
            size_bytes = st.st_size
            size_gb = round(size_bytes / (1024 ** 3), 2)
            slot_gb = round(sum(Path(sp).stat().st_size for sp in slots.values() if Path(sp).is_file()) / (1024 ** 3), 2)
            total_stack_gb = round(size_gb + slot_gb, 2)
            fit_ram_gb = round(total_stack_gb * 1.15 + 2.5, 2)
            caps = _caps_for_profile(prof)
            defs = dict(prof.get("defaults") or {}) if prof else {"steps": 25, "guidance_scale": 4.0, "width": 1024, "height": 1024}
            feats = dict(prof.get("features") or {}) if prof else {"txt2img": True, "img2img": True, "inpaint": True, "lora": True}
            entry = {
                "name": rel,
                "path": str(p),
                "paths": [{"location": "image_models", "path": rel}],
                "size": size_bytes,
                "mtime": st.st_mtime,
                "format": p.suffix.lstrip(".").lower(),
                "size_gb": size_gb,
                "total_stack_gb": total_stack_gb,
                "fit_ram_gb": fit_ram_gb,
                "capabilities": caps,
                "profile_id": prof["id"] if prof else "generic_sd",
                "tier": prof.get("tier", "optional") if prof else "optional",
                "family": prof.get("family", "generic") if prof else "generic",
                "sd_recipe": prof.get("sd_recipe") if prof else None,
                "label": prof.get("label", rel) if prof else rel,
                "defaults": defs,
                "features": feats,
                "slots": slots,
                "missing_components": missing,
                "ready": len(missing) == 0,
                "facts": {
                    "capabilities": caps,
                    "native_encode": True,
                    "fit_ram_gb": fit_ram_gb,
                    "total_stack_gb": total_stack_gb,
                    "profile_id": prof["id"] if prof else "generic_sd",
                    "family": prof.get("family", "generic") if prof else "generic",
                    "defaults": defs,
                    "features": feats,
                    "missing_components": missing,
                    "ready": len(missing) == 0
                },
                "gguf": meta,
                "backend": "sd_cpp"
            }
            model_entries.append(entry)

    lora_entries: list[dict[str, Any]] = []
    lora_root = img_root / "lora"
    if lora_root.is_dir():
        for p in _walk_weights(lora_root, {".safetensors", ".gguf", ".pt"}):
            rel_lora = _rel_posix(p, lora_root)
            parts = Path(rel_lora).parts
            family_hint = parts[0] if len(parts) > 1 else "any"
            st = p.stat()
            lora_entries.append({
                "name": rel_lora,
                "path": str(p),
                "size": st.st_size,
                "mtime": st.st_mtime,
                "family": family_hint,
                "size_mb": round(st.st_size / (1024 ** 2), 1),
                "capabilities": ["image_lora"],
                "facts": {"family": family_hint, "capabilities": ["image_lora"]},
                "backend": "sd_cpp"
            })

    return {
        "models": model_entries,
        "loras": lora_entries,
        "profiles": list(profiles.values()),
        "image_dir": str(img_root),
        "text_models_dir": str(txt_root) if txt_root else None
    }

def models(ctx: Any = None) -> list[dict[str, Any]]:
    """Magpie listing hook for diffusion/video models served by sd_cpp."""
    img_root, txt_root = resolve_roots(ctx)
    return scan_catalog(img_root, txt_root)["models"]

def loras(ctx: Any = None) -> list[dict[str, Any]]:
    """Magpie listing hook for family-tagged image/video LoRAs."""
    img_root, txt_root = resolve_roots(ctx)
    return scan_catalog(img_root, txt_root)["loras"]
