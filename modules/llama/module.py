"""modules/llama/module.py - llama.cpp as one adapter: chat (vision through a projector file), completion, embeddings and decision models, each on a llama-server of its own that the node's scheduler starts, stops and accounts for.
The main server is planned per request from the machine and the model (planner.py, optimizer_rules.json), probes the real GPU allocatable ceiling via llama-server --list-devices, and learns from failures. Its KV state is saved to a ring on disk, its LoRA scales change live."""
import os, re, copy, contextlib, glob, json, time, types, shutil, signal, asyncio, subprocess
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone
import httpx
from core import settings, budget, services, jobs, journal, hardware, drivers, pools
from core.adapters import Adapter
from core.http import Router, HTTPException, json_body
from core.services import Service
from modules.llm import oai
from modules.llama import planner as optim
from modules.llama.gguf_lite import Reader, PREC as _PREC, pairing, fits, why_not, source_repos

router = Router()
def models_dir() -> str: return str(settings.location("text_models"))
def local_dir() -> str: return os.path.join(models_dir(), "gguf_local")
def lora_dir() -> str: return str(settings.location("loras"))
def cache_dir() -> str: return str(settings.location("cache"))
def server_bin() -> str: return str((drivers.state("llama").get("provides") or {}).get("server") or "")

_BIN_FEAT_CACHE: dict = {}

def _binary_features(bin_path: str = "") -> dict:
    """Informant probe: inspects installed llama-server --help once (cached by resolved path + mtime) so Magpie only passes CLI flags this exact binary supports (crucial for upstream Windows releases vs custom forks)."""
    raw = bin_path or server_bin()
    bp = raw if (raw and os.path.exists(raw)) else (shutil.which(raw) if raw else "")
    if not bp:
        return {"kv_unified": False, "no_cache_idle_slots": False, "slot_save_path": False, "load_mode": False, "sps": False}
    try: mt = os.path.getmtime(bp)
    except OSError: mt = 0.0
    key = (bp, mt)
    if key in _BIN_FEAT_CACHE: return dict(_BIN_FEAT_CACHE[key])
    try:
        p = subprocess.run([bp, "--help"], capture_output=True, text=True, timeout=8.0)
        txt = (p.stdout or "") + "\n" + (p.stderr or "")
    except Exception:
        txt = ""
    feats = {
        "kv_unified": "--kv-unified" in txt or "-kvu" in txt,
        "no_cache_idle_slots": "--no-cache-idle-slots" in txt,
        "slot_save_path": "--slot-save-path" in txt,
        "load_mode": "--load-mode" in txt,
        "sps": "-sps" in txt or "--slot-prompt-similarity" in txt,
        "ctx_checkpoints": "--ctx-checkpoints" in txt,
        "cache_ram": "--cache-ram" in txt,
    }
    _BIN_FEAT_CACHE[key] = feats
    return dict(feats)
KV_RING_SIZE, KV_AUTOSAVE_IDLE_S, KV_MIN_FREE_GB = int(os.getenv("KV_RING_SIZE", 3)), int(os.getenv("KV_AUTOSAVE_IDLE_S", 45)), float(os.getenv("KV_MIN_FREE_GB", 5))
INFER_TIMEOUT_S = float(os.getenv("LLAMA_INFER_TIMEOUT_S", 1200))
CRASH_LOG_MAX_LINES = 2000
STREAM_HOLD_S = 43200   # how long slots 0 and 1 stay held after a conversation last used them
def crash_log() -> str: return str(settings.location("logs") / "llama_launches.jsonl")
def trajectory_log() -> str: return str(settings.location("logs") / "draft_trajectories.jsonl")
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4"}
LAST_CRASH, LAST_RESTORE, SPEED = {}, {}, {}
def _crash_file() -> Path: return settings.STATE / "llama_last_crash.json"
def last_crash() -> dict: return LAST_CRASH or (json.loads(_crash_file().read_text()) if _crash_file().exists() else {})
A: dict = {"adapter": None}

def _now(): return datetime.now(timezone.utc).isoformat()
def _fsize(p):
    try: return os.path.getsize(p)
    except OSError: return 0
def opt(body: dict, key: str, default=None):
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    return o.get(key, body.get(key, default))
def extract_session(body): return re.sub(r"[^A-Za-z0-9_-]", "_", str(opt(body, "cache_session") or "default"))[:64]
def extract_loras(body): return [os.path.basename(str(p)) for p in _names(opt(body, "lora_paths")) if str(p).strip()]
def _lora_file(name: str) -> str: return next((f for f in (name, f"{name}.gguf") if os.path.isfile(os.path.join(lora_dir(), f))), "")
def held_loras(body) -> tuple:
    """(the adapters a request asks for that are here, those that are not). (None, []): it names none, so it takes the model as it is loaded; "none" asks for the model without any."""
    asked = extract_loras(body)
    if not asked: return None, []
    return [f for f in map(_lora_file, asked) if f], [n for n in asked if n != "none" and not _lora_file(n)]

def _names(v) -> list:
    if isinstance(v, str): return (json.loads(v) if v.strip().startswith("[") else [v]) if v.strip() else []
    return list(v or [])

# --- Models (Ollama store and local GGUF files, one list; reads files only) ---

def _gguf_roots() -> list:
    """All directories that may hold local GGUF text/decision models (text_models/gguf_local, text_models, and models/gguf_local if distinct)."""
    roots = [local_dir(), models_dir()]
    try:
        m_root = str(settings.location("models"))
        alt = os.path.join(m_root, "gguf_local")
        if os.path.realpath(alt) not in {os.path.realpath(r) for r in roots}:
            roots.append(alt)
    except Exception:
        pass
    return roots

_NON_GGUF_EXT = (".part", ".incomplete", ".tmp", ".json", ".jsonl", ".txt", ".md", ".log", ".py", ".sh", ".yaml", ".yml", ".bin", ".sha256", ".safetensors", ".onnx", ".pt", ".pth", ".zip", ".tar", ".gz")

def _is_gguf_file(p: str) -> bool:
    """True if p is a .gguf file OR a regular file whose 4-byte header is b'GGUF' (handles extensionless GGUFs like Kev-9B-Q4_K_M)."""
    low = os.path.basename(p).lower()
    if low.startswith(".") or low.endswith(_NON_GGUF_EXT): return False
    if low.endswith(".gguf"): return True
    try:
        with open(p, "rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False

def _gguf_files() -> list:
    """All GGUF files under gguf_local/**, text_models/** (excluding loras/cache/manifests/blobs), and models/gguf_local/**, symlink-aware, case-insensitive, magic-header-aware, realpath-deduplicated."""
    found, seen_real = [], set()
    skip_dirs = {os.path.realpath(d) for d in (lora_dir(), cache_dir(), os.path.join(models_dir(), "manifests"), os.path.join(models_dir(), "blobs"))}
    def add(p: str):
        if not os.path.isfile(p): return
        rp = os.path.realpath(p)
        if rp not in seen_real:
            seen_real.add(rp)
            found.append(p)
    for base_d in _gguf_roots():
        if not os.path.isdir(base_d): continue
        for dp, dns, fns in os.walk(base_d, followlinks=True):
            dns[:] = [d for d in sorted(dns) if not d.startswith(".") and os.path.realpath(os.path.join(dp, d)) not in skip_dirs]
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                if _is_gguf_file(p):
                    add(p)
    return sorted(found)

def scan_models() -> list:
    out, mdir, bdir = [], os.path.join(models_dir(), "manifests"), os.path.join(models_dir(), "blobs")
    for root, _, files in os.walk(mdir):
        for file in files:
            mp = os.path.join(root, file)
            parts = [p for p in os.path.relpath(mp, mdir).split(os.sep) if p not in ("registry.ollama.ai", "library")]
            if len(parts) < 2: continue
            try:
                layer = next(l for l in json.loads(Path(mp).read_text()).get("layers", []) if l.get("mediaType") == "application/vnd.ollama.image.model")
                blob = os.path.join(bdir, layer["digest"].replace(":", "-"))
                if os.path.exists(blob): out.append({"name": parts[-2] if parts[-1] == "latest" else f"{parts[-2]}:{parts[-1]}", "path": blob, "files": [blob], "size": _fsize(blob), "mtime": os.path.getmtime(mp), "source": "ollama_store", "manifest": mp})
            except Exception: continue
    for f in _gguf_files():
        if _is_projector(f): continue
        shard = re.search(r"-(\d+)-of-\d+\.gguf$", f)
        if shard and int(shard.group(1)) != 1: continue
        files = sorted(glob.glob(re.sub(r"-\d+-of-(\d+)\.gguf$", r"-*-of-\1.gguf", f))) if shard else [f]
        out.append({"name": re.sub(r"-\d+-of-\d+$", "", os.path.splitext(os.path.basename(f))[0]), "path": f, "files": files, "size": sum(_fsize(x) for x in files), "mtime": os.path.getmtime(f), "source": "local", "manifest": None})
    return out

def _tag(n: str) -> str: return n if ":" in n else f"{n}:latest"
def find_model(requested: str): return next((m for m in scan_models() if _tag(m["name"]) == _tag(requested.strip())), None)

def require_model(requested: str) -> dict:
    m = find_model(requested)
    if not m: raise HTTPException(status_code=404, detail=f"Model not found: {requested}")
    return m

@lru_cache(maxsize=64)
def gguf_info(path: str) -> dict:
    r = Reader(path)
    arch = r.fields.get("general.architecture")
    g = lambda k: r.fields.get(f"{arch}.{k}")
    layers, heads, kvh, emb, hd = g("block_count"), g("attention.head_count"), g("attention.head_count_kv"), g("embedding_length"), g("attention.key_length")
    hd = hd or ((emb // (max(heads) if isinstance(heads, list) else heads)) if emb and heads else None)
    ival = g("full_attention_interval")
    kv_layers = sum(1 for x in kvh if x) if isinstance(kvh, list) else (layers // ival if ival and layers else layers)
    kv_sum = (sum(kvh) if isinstance(kvh, list) else kvh * kv_layers) if kvh and layers else None
    sw, swp = g("attention.sliding_window"), g("attention.sliding_window_pattern")
    swa_l = sum(1 for x in swp if x) if isinstance(swp, list) else ((kv_layers - kv_layers // int(swp)) if (isinstance(swp, int) and swp > 1 and kv_layers) else None)
    full_l = (kv_layers - swa_l) if (swa_l is not None and kv_layers is not None) else None
    n_params = sum(t["n_elements"] for t in r.tensors)
    size = sum(_fsize(f) for f in glob.glob(re.sub(r"-\d+-of-(\d+)\.gguf$", r"-*-of-\1.gguf", path))) or _fsize(path)
    return {"general.architecture": arch, "file_type": FILE_TYPES.get(r.fields.get("general.file_type"), r.fields.get("general.file_type")), "block_count": layers, "kv_layers": kv_layers, "sliding_window": sw, "full_kv_layers": full_l, "swa_layers": swa_l, "mtp": any(".nextn." in t["name"] for t in r.tensors), "nextn_layers": g("nextn_predict_layers"), "head_count": heads, "head_count_kv": kvh, "embedding_length": emb, "context_length": g("context_length"), "pooling_type": g("pooling_type"), "kv_bytes_per_token_f16": 2 * kv_sum * hd * 2 if kv_sum and hd else None, "params_b": round(n_params / 1e9, 2), "experts": g("expert_count"), "experts_used": g("expert_used_count"), "bpw": round(size * 8 / n_params, 2) if n_params else None}

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_EFFORT_WORDS = (re.compile(r"""reasoning_effort\s*(?:==|!=)\s*["']([\w-]+)["']"""), re.compile(r"""["']([\w-]+)["']\s*(?:==|!=)\s*reasoning_effort"""), re.compile(r"""reasoning_effort\s*\|\s*default\(\s*["']([\w-]+)["']"""), re.compile(r"""set\s+reasoning_effort\s*=\s*["']([\w-]+)["']"""), re.compile(r"""reasoning_effort\s+(?:not\s+)?in\s*[\[(]([^\])]*)"""))

@lru_cache(maxsize=64)
def _template_efforts(path: str, mtime: float) -> tuple:
    t = str(Reader(path).fields.get("tokenizer.chat_template") or "")
    return tuple(dict.fromkeys(w.lower() for rx in _EFFORT_WORDS for m in rx.finditer(t) for w in (re.findall(r"""["']([\w-]+)["']""", m.group(1)) if rx is _EFFORT_WORDS[-1] else [m.group(1)])))

_FACTS: dict = {}
_REFUSED_PATTERNS = (
    re.compile(r"""Unexpected reasoning effort\s+\\?["']?([\w-]*)\\?["']?\.?\s*Supported (?:types|values|levels)\s*(?:are|:)\s*([^"\\\n}]+)""", re.I),
    re.compile(r"""reasoning_effort\s+\\?["']?([\w-]*)\\?["']?\s+is not supported[^:\n]*supported (?:levels|values|types)\s*(?:are|:)\s*([^"\\\n}]+)""", re.I),
    re.compile(r"""reasoning_effort[^\n]*supported (?:levels|values|types)\s*(?:are|:)\s*([^"\\\n}]+)""", re.I),
)

def _facts_file(): return _crash_file().parent / "template_facts.json"
def facts(name: str) -> dict:
    if not _FACTS and _facts_file().is_file(): _FACTS.update(json.loads(_facts_file().read_text()))
    return _FACTS.get(name, {})
def learn(name: str, **found):
    facts(name)
    _FACTS[name] = {**_FACTS.get(name, {}), **found}
    _facts_file().write_text(json.dumps(_FACTS, indent=1))
    print(f"[LLAMA] learned of {name}'s chat template: {found}", flush=True)

def refused_effort(detail: str):
    s = str(detail or "")
    for rx in _REFUSED_PATTERNS:
        if (m := rx.search(s)):
            raw_list = m.group(m.lastindex or 1)
            got = [w for w in (x.strip().lower().replace("(default)", "").strip() for x in re.split(r",|/|\band\b|\bor\b", raw_list.rstrip(". "))) if re.fullmatch(r"[\w-]+", w)]
            if got: return got
    return None

def effort_levels(m: dict) -> tuple:
    if isinstance(facts(m["name"]).get("efforts"), list): return tuple(facts(m["name"])["efforts"])
    return _template_efforts(m["path"], os.path.getmtime(m["path"])) if _is_gguf_file(str(m.get("path", ""))) else ()

def effort_for(m: dict, asked: str):
    if not asked: return None
    if own := (_own(m).get("effort") or {}).get(asked): return own
    words = effort_levels(m)
    if facts(m["name"]).get("kwargs") is False: return None
    if asked in words or not words or asked == "none": return asked if asked in words else None
    ranked = [w for w in words if w in EFFORTS]
    return min(ranked, key=lambda w: abs(EFFORTS.index(w) - EFFORTS.index(asked))) if ranked and asked in EFFORTS else None

def _off_effort(m: dict):
    """Lowest supported reasoning_effort value to disable/minimize thinking (none -> minimal -> low -> lowest known) on models whose template reads reasoning_effort."""
    if not m: return None
    if own := (_own(m).get("effort") or {}).get("none"): return own
    words = effort_levels(m)
    for pref in ("none", "minimal", "low"):
        if pref in words: return pref
    ranked = [w for w in words if w in EFFORTS]
    if ranked: return min(ranked, key=EFFORTS.index)
    if words: return None
    try:
        if _is_gguf_file(str(m.get("path", ""))) and "reasoning_effort" in str(Reader(m["path"]).fields.get("tokenizer.chat_template") or ""):
            return "none"
    except Exception:
        pass
    return None

def model_meta_sync(m: dict) -> dict:
    try: return gguf_info(m["path"])
    except Exception as e: return {"error": str(e)}

async def model_meta(m: dict) -> dict: return await asyncio.to_thread(model_meta_sync, m)

def _base(name: str) -> str: return _PREC.sub("", re.sub(r"(?i)mmproj[-_.]?|[-_.]?mmproj", "", Path(name).stem)).lower()

@lru_cache(maxsize=512)
def _ident(path: str, mtime: float) -> dict:
    try: return pairing(Reader(path).fields)
    except (OSError, ValueError, KeyError) as e: return {"arch": None, "named": "", "width": None, "ptype": "", "mrope": False, "deep": False, "vision": False, "audio": False, "inside": False, "error": str(e)}

VISION_ARCHS = ("vl", "gemma3", "llama4", "mistral3", "pixtral", "idefics", "smolvlm", "internvl", "minicpmv", "llava", "glm4v", "moondream")

def ident(path: str) -> dict: return _ident(path, os.path.getmtime(path))
def projectors() -> list: return sorted(f for f in _gguf_files() if _is_projector(f))
def _is_projector(f: str) -> bool: return "mmproj" in os.path.basename(f).lower() or ident(f)["arch"] == "clip"
def _own(m: dict) -> dict: return settings.get(settings.path("llama", "models", m["name"]), {}) or {}
def _fit(m: dict, p: str): return fits(ident(m["path"]), ident(p))
def _why_not(m: dict, p: str) -> str: return why_not(ident(m["path"]), ident(p))

def _family(m: dict, p: str) -> bool:
    a, f = re.sub(r"[^a-z]", "", str(ident(m["path"])["arch"] or "").lower()), re.sub(r"[^a-z]", "", ident(p)["ptype"].split("_")[0].lower())
    return bool(a and f) and (f in a or a in f)

def _rank(m: dict, p: str) -> tuple:
    me, it, a, b = ident(m["path"]), ident(p), _base(re.sub(r"-\d+-of-\d+\.gguf$", ".gguf", m["path"])), _base(p)
    return (os.path.dirname(p) != os.path.dirname(m["path"]) or os.path.dirname(m["path"]) == local_dir().rstrip("/"), not (me["named"] and me["named"] == it["named"]), not (a and a == b), not _family(m, p), -len(os.path.commonprefix([a, b])), p)

def projector(m: dict) -> tuple:
    own = str(_own(m).get("mmproj") or "").strip()
    if own.lower() == "none": return None, "its setting says it has none"
    if own: return (p, "its setting") if os.path.exists(p := own if os.path.isabs(own) else os.path.join(local_dir(), own)) else (None, f"its setting names {own}, which is not on this node")
    if m.get("manifest"): return ((p, "the Ollama store's projector layer") if (p := _layer(m["manifest"], "application/vnd.ollama.image.projector")) else (None, "the Ollama store holds no projector for it"))
    w, here = ident(m["path"])["width"], [p for p in projectors() if ident(p)["vision"] or ident(p)["audio"]]
    fits_, maybe = sorted((p for p in here if _fit(m, p)), key=lambda p: _rank(m, p)), sorted((p for p in here if _fit(m, p) is None and not all(_rank(m, p)[:3])), key=lambda p: _rank(m, p))
    if not (fits_ or maybe): return None, f"""no projector here fits it (it takes width {w}): {"; ".join(f"{os.path.relpath(p, local_dir())} {_why_not(m, p)}" for p in here)}""" if here else "there is no projector file on this node (gguf_local)"
    best = (fits_ or maybe)[0]
    r = _rank(m, best)
    why = "in its own folder" if not r[0] else "the same model in both headers" if not r[1] else "the same file name" if not r[2] else f"""its type ({ident(best)["ptype"]}) is this model's family""" if not r[3] else f"""the closest file name (its type {ident(best)["ptype"] or "is not said"})"""
    sure = f"its width fits ({w})" if fits_ else "neither header says a width, so it is a guess"
    many = [p for p in (fits_ or maybe) if _rank(m, p)[:4] == r[:4]]
    return best, f"""{sure}; {why}{f" - one of {len(many)} that fit equally: pick one in Projector to be sure" if len(many) > 1 and r[:3] == (True, True, True) else ""}"""

def _mmproj(m: dict) -> list: return [p] if (p := projector(m)[0]) else []
def _proj_used(m: dict): return (_mmproj(m) or [None])[0] if os.getenv("LLAMA_MMPROJ", "auto") != "off" else None
def _effective_bytes(m: dict) -> int: return int(m.get("size") or 0) + (_fsize(mm) if (mm := _proj_used(m)) else 0)

def _caps(m: dict) -> list:
    if own := _own(m).get("capabilities"): return list(own)
    low_name = str(m.get("name") or "").lower()
    if any(k in low_name for k in ("kev-", "kev_", "openjev", "systemone", "laya")):
        return ["decide", "chat", "generate", *(["vision"] if _proj_used(m) else [])]
    meta, embed = model_meta_sync(m), settings.get("llama.embed_archs", [])
    if meta.get("general.architecture") in embed or meta.get("pooling_type"): return ["embed"]
    return ["chat", "generate", "decide", *(["vision"] if _proj_used(m) else [])]

def vision_facts(m: dict) -> dict:
    p, how, me = *projector(m), ident(m["path"])
    hint = "" if p else "Its file carries its own vision part (the way Ollama's own engine keeps it): llama-server needs a separate projector - Look for its projector (below) finds one that fits, or let an Ollama serve it." if me.get("inside") else f"""Its architecture ({me["arch"]}) usually comes with a vision projector: Look for its projector (below) finds the ones that fit on Hugging Face and fetches one beside it; or put its mmproj GGUF anywhere in gguf_local yourself: it is found by its width, whatever its name.""" if any(x in str(me.get("arch") or "").lower() for x in VISION_ARCHS) else ""
    return {"hint": hint, "projector": settings.where(p) if p else None, "file": os.path.relpath(p, local_dir()) if p and p.startswith(local_dir()) else p, "how": how, "audio": bool(p and ident(p)["audio"]), "width": me["width"], "projectors_here": [{"file": os.path.relpath(x, local_dir()), "who": ident(x)["named"], "width": ident(x)["width"], "fits": _fit(m, x), "vision": ident(x)["vision"], "audio": ident(x)["audio"]} for x in projectors()], "set": {k: v for k, v in _own(m).items() if k in ("mmproj", "capabilities")}, "settings_at": settings.path("llama", "models", m["name"]), "can": ["chat", "generate", "decide", "vision", "embed"]}

def _held(m: dict) -> dict:
    paths = [settings.where(f) for f in m["files"]]
    if m["source"] != "ollama_store": return {"paths": [*paths, *(settings.where(p) for p in _mmproj(m))], "remove": paths, "rename": {**settings.where(m["files"][0]), "style": "file"} if len(m["files"]) == 1 else {}}
    used = {d for mp in glob.glob(os.path.join(models_dir(), "manifests", "**", "*"), recursive=True) if os.path.isfile(mp) and mp != m["manifest"] for d in _digests(mp)}
    mine = [os.path.join(models_dir(), "blobs", d.replace(":", "-")) for d in _digests(m["manifest"]) if d not in used]
    name, proj = m["name"].replace(":latest", "").replace(":", "_").replace("/", "_"), _layer(m["manifest"], "application/vnd.ollama.image.projector")
    srcs, dsts = [m["path"], *([proj] if proj else [])], [os.path.join(local_dir(), name, f"{name}.gguf"), os.path.join(local_dir(), name, f"mmproj-{name}.gguf")] if proj else [os.path.join(local_dir(), f"{name}.gguf")]
    return {"paths": [settings.where(f) for f in srcs], "copy_as": [settings.where(d) for d in dsts], "unstore": [{"from": settings.where(f), "to": settings.where(d)} for f, d in zip(srcs, dsts)], "remove": [settings.where(m["manifest"]), *[settings.where(b) for b in mine if os.path.exists(b)]], "rename": {**settings.where(m["manifest"]), "style": "ollama_tag"}}

def _layer(manifest: str, kind: str):
    try: d = next((x["digest"] for x in json.loads(Path(manifest).read_text()).get("layers") or [] if x.get("mediaType") == kind), None)
    except (OSError, ValueError): return None
    return os.path.join(models_dir(), "blobs", d.replace(":", "-")) if d and os.path.exists(os.path.join(models_dir(), "blobs", d.replace(":", "-"))) else None

def _digests(manifest: str) -> list:
    try: d = json.loads(Path(manifest).read_text())
    except (OSError, ValueError): return []
    return [x["digest"] for x in [d.get("config") or {}, *(d.get("layers") or [])] if x.get("digest")]

def tags_entry(m: dict) -> dict:
    up = m["name"].upper()
    ql, ps = re.search(r"(I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32)", up), re.search(r"(\d+(?:\.\d+)?)B", up)
    a = A["adapter"]
    return {"name": m["name"], "model": m["name"], "modified_at": datetime.fromtimestamp(m["mtime"], tz=timezone.utc).isoformat(), "size": m["size"], "source": m["source"], "loaded": bool(a and any(s.model and s.model["name"] == m["name"] and s.ready() for s in a.mains.values())), "slots": (sv_run.slots if a and (sv_run := next((s for s in a.mains.values() if s.model and s.model["name"] == m["name"] and s.ready()), None)) else parallel(m)), **({"slots_open": max(1, sv_live.slots - 2)} if a and (sv_live := next((s for s in a.mains.values() if s.model and s.model["name"] == m["name"] and s.ready() and s.live_stream and s.slots > 1), None)) else {}), **({"slots_why": AUTO_WHY[m["name"]]} if AUTO_WHY.get(m["name"]) else {}), **({"running": {"slots": sv.slots, "ctx_each": int(sv.plan["params"].get("ctx") or 0) // max(sv.slots, 1), "window": sv.window, "why": sv.meta.get("parallel_why", "")}} if a and (sv := next((s for s in a.mains.values() if s.model and s.model["name"] == m["name"] and s.ready()), None)) and sv.plan else {}), **_held(m), "details": {"format": "gguf", "quantization_level": ql.group(1) if ql else "", "parameter_size": f"{ps.group(1)}B" if ps else "", "bpw_est": round(m["size"] * 8 / (float(ps.group(1)) * 1e9), 2) if ps else None}}

# --- Crash classification ---

def _model_entry(m: dict) -> dict:
    try:
        return {**tags_entry(m), "capabilities": _caps(m), "vision": vision_facts(m), "reasoning_levels": list(effort_levels(m)), "format": "gguf", "mtime": m["mtime"]}
    except Exception as e:
        print(f"[LLAMA] skipping unreadable metadata for {m.get('name')}: {type(e).__name__}: {e}", flush=True)
        return {"name": m["name"], "model": m["name"], "size": m.get("size", 0), "source": m.get("source", "local"), "capabilities": ["chat", "generate", "decide"], "format": "gguf", "mtime": m.get("mtime", 0), "error": f"{type(e).__name__}: {e}"}

def _lora_entries() -> list:
    """The adapters in the loras folder, each offered by its file name: what an identity or a request names under lora_paths."""
    d = Path(lora_dir())
    return [{"name": f.name, "capabilities": ["lora"], "size": f.stat().st_size, "mtime": f.stat().st_mtime, "format": "gguf"} for f in sorted(d.glob("*.gguf"))] if d.is_dir() else []

def standby() -> list: return [_model_entry(m) for m in scan_models()] + _lora_entries()

def _oom_kills() -> int:
    tot, found = 0, False
    for p in (Path("/sys/fs/cgroup/memory.events"), Path("/proc/vmstat")):
        if not p.exists(): continue
        try:
            for l in p.read_text().splitlines():
                if l.startswith("oom_kill "):
                    tot += int(l.split()[1])
                    found = True
                    break
        except OSError:
            pass
    return tot if found else -1

def classify_exit(tail: list, returncode: int = 0, oom_killed: bool = False) -> str:
    if oom_killed: return "memory_host"
    t = "\n".join(tail).lower()
    if any(k in t for k in ("out of memory", "failed to allocate", "unable to allocate", "std::bad_alloc", "alloc_buffer", "outofdevicememory", "out_of_device_memory", "erroroutofhostmemory", "radv/amdgpu: failed", "erroroutofdevicememory", "not enough memory", "vulkan0: failed to allocate")): return "memory"
    if any(k in t for k in ("rocm error", "invalid device function", "hiperror", "illegal memory access", "hsa_status", "gpu hang", "hw exception", "devicelost", "device_lost", "device lost")): return "gpu_fault"
    if "unknown model architecture" in t or "unknown architecture" in t: return "unsupported"
    if returncode in (-9, 137) and hardware.facts()["phone"]: return "android"
    return {-9: "killed", 137: "killed", -15: "stopped", 143: "stopped", -11: "crashed", 139: "crashed", -6: "aborted", 134: "aborted", -4: "illegal_instruction", 132: "illegal_instruction"}.get(returncode, "unknown")
EXIT_HINT = {"android": "Android ended it: since version 12 it stops programs that work hard while Termux is not on the screen. In Termux, in Magpie's folder: sh phone_limits.sh check - it says how to allow it on this phone", "node_stopping": "the node was shutting down (a restart or an update) and stopped it while it loaded - not a fault of the model; it loads again when next asked", "killed": "killed from outside (SIGKILL) without an out-of-memory record: the node stopping it, a person, or a supervisor", "unsupported": "this llama.cpp build does not know the model's architecture: Update its programs (Settings > Machines) brings llama.cpp to its newest; some new models need a build that is not merged yet", "crashed": "llama-server crashed (segmentation fault) without saying why: often a model this build reads wrongly, or the GPU driver", "aborted": "llama-server stopped itself (an assertion): the lines before it usually name the check", "illegal_instruction": "the build uses processor instructions this machine lacks: install again on this machine", "gpu_fault": "the GPU reset or refused the work (Vulkan device lost, a ROCm fault): on an APU usually GPU-side memory over what the kernel lets it map (GTT / TTM limit), one GPU job running past the driver's timeout, or an old Mesa or kernel. This plan is marked as faulting and the next load plans around it. Asio > Resources > What is available, measured shows the machine's GPU memory set aside and shared"}

async def _settle(most_s: float = 30.0) -> float:
    a, t0 = hardware.mem_avail_gb(), time.time()
    while time.time() - t0 < most_s:
        await asyncio.sleep(1.0)
        if abs((b := hardware.mem_avail_gb()) - a) < 0.2: return b
        a = b
    return a

def _held_now(own: str = "") -> str:
    run = [(s.name, (budget.LEASES.get(s.name) or {}).get("ram_gb", 0.0)) for s in services.running()]
    rest = hardware.facts()["ram_gb"] - hardware.mem_avail_gb() - sum(g for _, g in run)
    coming = [(n, l["ram_gb"]) for n, l in budget.LEASES.items() if not l["measured"] and n != own and n not in {s.name for s in services.running()}]
    return ", ".join([*(f"{n} {g:.1f} GB" for n, g in run if g), *(f"{n} {g:.1f} GB reserved while it starts" for n, g in coming if g), f"outside this node's programs {max(0.0, rest):.1f} GB", f"kept for the system {budget.reserve_gb():.1f} GB (resources.reserve_gb)"])

def _too_far_over(plan: dict, own: str = "") -> str:
    e, margin = plan.get("est") or {}, float(settings.get("llama.overcommit_gb", 1))
    if plan.get("fits") is not False or not e.get("ram_gb") or e["ram_gb"] - e.get("host_budget_gb", 0) <= margin: return ""
    # On Windows, WDDM + system-managed pagefile trims idle desktop working sets dynamically (matching Ollama);
    # allow start whenever GPU heap covers GPU layers and total RAM stays under 78% of installed RAM (real failures still teach bad_gpu_gb/bad_ram_gb).
    if os.name == "nt":
        g_bud = float(e.get("gpu_budget_gb") or 0.0)
        tot_ram = float((hardware.facts() or {}).get("ram_gb") or 0.0)
        if g_bud > 0 and float(e.get("gpu_gb") or 0.0) <= g_bud + 0.5 and (not tot_ram or float(e["ram_gb"]) <= tot_ram * 0.78):
            return ""
    return f"""not started: {plan.get("model")} at context {e.get("ctx")} needs about {e["ram_gb"]} GB of system RAM ({e.get("gpu_gb")} GB on the GPU) and this machine can give it {e.get("host_budget_gb")} GB now (GPU {e.get("gpu_budget_gb")} GB). Holding memory: {_held_now(own)}. A load this far over can stall the whole machine. Free memory (stop what holds it), lower the context window, or raise llama.overcommit_gb in node.json to try anyway."""

def _exit_said(proc, tail: list) -> str:
    sig_s = (" (" + signal.Signals(-proc.returncode).name + ")") if (proc.returncode is not None and proc.returncode < 0 and -proc.returncode in signal.valid_signals()) else ""
    noise = ("cleaning up before exit", "exiting due to model loading error")
    useful = [l.strip() for l in tail if l.strip() and not any(n in l.lower() for n in noise)]
    picked = useful[-8:] if useful else [l.strip() for l in tail[-5:] if l.strip()]
    return f"""exit {proc.returncode}{sig_s}; cause lines: {" | ".join(picked) or "none"}"""

async def smoke_test(c: httpx.AsyncClient) -> dict:
    for _ in range(10):
        try:
            r = await c.post("/completion", json={"prompt": "The capital of France is", "n_predict": 12, "temperature": 0, "cache_prompt": False}, timeout=45.0)
            if r.status_code == 503 and "loading model" in r.text.lower():
                await asyncio.sleep(1.0)
                continue
            text = (r.json().get("content") or "").strip() if r.status_code == 200 else ""
            if r.status_code != 200: return {"ok": None, "detail": f"HTTP {r.status_code}: {r.text[:120]}"}
            return {"ok": not (len(text) < 2 or (len(text) >= 6 and len(set(text.replace(" ", ""))) <= 2)), "text": text[:60]}
        except Exception as e:
            return {"ok": None, "detail": str(e)}
    return {"ok": None, "detail": "still loading model after 10s"}

# --- The main server & real joint fit ---

AUTO_WHY = {}
FIT_SEEN = {}
AUTO = {}

def parallel(model: dict) -> int:
    if n := pools.wanted(model["name"]): return n
    v = settings.get("llama.parallel", "auto")
    cap_gb = float(settings.get("llama.parallel_max_gb", 0) or 0)
    if cap_gb > 0 and model["size"] / 1e9 > cap_gb and str(v).lower() != "auto": return 1
    return AUTO.get(model["name"]) or int(settings.get("llama.parallel_guess", 4)) if str(v).lower() == "auto" else max(1, int(v))

def _per_slot(body: dict) -> int:
    """Per-slot context floor: requested num_ctx, else llama.parallel_ctx (default 32768 to match agent workloads instead of cramping slots to 8K)."""
    return _asked_ctx(body) or int(settings.get("llama.parallel_ctx", 32768))

def for_output(model: dict, body: dict) -> bool:
    """Whether slots are chosen for the most text per hour in all (batch work) instead of the soonest single answer. llama.parallel_goal "aggregate" or "single" decides it; "auto": aggregate for background requests (priority below 0) and for a model that a background pool here lists."""
    goal = str(settings.get("llama.parallel_goal", "auto")).lower()
    return goal == "aggregate" if goal in ("aggregate", "single") else int(opt(body, "priority", 0) or 0) < 0 or pools.background(model["name"])

def _output(n: int, ngl: int, layers: int) -> float:
    """Estimated text per hour of n requests at once with ngl of all layers on the GPU, against one request with every layer there (1.0): each further request costs the others llama.parallel_cost of their speed, a layer off the GPU takes cpu_layer_slowdown times as long."""
    slow = next((float(x["set"]["cpu_layer_slowdown"]) for x in optim.load_rules()["rules"] if "cpu_layer_slowdown" in (x.get("set") or {})), 3.0)
    return n / (1 + float(settings.get("llama.parallel_cost", 0.25)) * (n - 1)) * layers / (ngl + (layers - ngl) * slow)

def _precise(p: dict, body: dict) -> bool:
    """Whether a plan stores its context no coarser than llama.parallel_kv_floor (or as the request asked)."""
    order, floor, kv = optim.load_rules()["kv_order"], str(settings.get("llama.parallel_kv_floor", "q8_0") or ""), p["params"].get("kv_cache_type")
    return bool(opt(body, "kv_cache_type")) or floor not in order or kv not in order or order.index(kv) >= order.index(floor)

def most_output(plan_of, enough, most: int, meta: dict) -> tuple:
    """(n, why): the requests at once with the most text per hour. Every n that fits is weighed, layers leaving the GPU included; of those within 5% of the best the smallest is taken, as each of its answers comes sooner."""
    layers, rows = int(meta.get("block_count") or 0) + 1, []
    for n in range(1, max(1, most) + 1):
        if not enough(p := plan_of(n), n): break
        rows.append((n, _ngl_of(p, meta), _output(n, _ngl_of(p, meta), layers)))
    if not rows: return 1, ""
    best = max(x[2] for x in rows)
    n, ngl, out = next(x for x in rows if x[2] >= best * 0.95)
    return n, f"""{n} at once gives about {out / rows[0][2]:.1f}x the text per hour of 1 at once, with {ngl} of {layers} layers on the GPU (1 at once: {rows[0][1]}); weighed 1 to {rows[-1][0]} for total output (llama.parallel_goal)"""

def _ngl_of(plan: dict, meta: dict) -> int:
    """Normalized GPU layer count (99 -> L+1)."""
    L = int(meta.get("block_count") or 0)
    ng = int((plan.get("params") or {}).get("ngl") or 0)
    return (L + 1) if ng >= 99 or ng > L else ng

def _reply_most(sv, body: dict) -> dict:
    """A limit on the answer of a request that names none, when the owner set one (llama.reply_most); without it an answer may fill the context."""
    return {"n_predict": most} if int(opt(body, "num_predict") or 0) <= 0 and (most := int(settings.get("llama.reply_most", 0) or 0)) > 0 else {}

def _slot_ctx_cap(sv) -> int:
    tot = int((sv.plan.get("params") or {}).get("ctx") or sv.meta.get("ctx") or 0)
    return tot if sv.kv_unified else (tot // max(1, sv.slots))

def auto_fit(model: dict, meta: dict, body: dict, keep: bool = True, room_gb: float = 0.0) -> tuple:
    """Solves real concurrent fit (n, why not n+1) using actual usable memory (not a blind 0.7x double-tax). Batch work (for_output) takes the n with the most text per hour (most_output); for everything else
    hard invariants are preserved for every multi-slot candidate:
      1. Every slot gets at least `per` tokens of context (requested num_ctx or 32768 default).
      2. GPU layer offload NEVER drops below single-stream `base_ngl` (never pushes layers onto CPU just to cram extra slots).
      3. KV precision stays at single-stream precision unless `llama.parallel_kv_floor` allows stepping down (still preserving `base_ngl`)."""
    per, most = _per_slot(body), int(settings.get("llama.parallel_most", 16))
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    empty = bool(body.get("_empty"))
    usable_ram = round(room_gb, 1) if room_gb > 0 else round(max(1.0, hardware.facts()["ram_gb"] - budget.reserve_gb()), 1)
    key = (model["name"], per, most, usable_ram, o.get("kv_cache_type"), json.dumps(optim.fit_set(), sort_keys=True), empty, for_output(model, body))
    if not keep and (seen := FIT_SEEN.get(key)) and time.time() - seen[0] < float(settings.get("llama.fit_keep_s", 600)): return seen[1], seen[2]

    is_uni = str(o.get("kv_pool") or "").strip().lower() == "unified"

    def planned(n, kv=None):
        tot_n = per if is_uni else (per * n)
        req = {**body, **o, "num_ctx": tot_n, "_slots": n, "_ram_room_gb": usable_ram, **({"kv_cache_type": kv} if kv else {})}
        return optim.plan(model["size"], meta, optim.setup(meta, req, model["name"]), model["name"])

    if key[-1] and not is_uni:
        lo, why = most_output(lambda n: planned(n, o.get("kv_cache_type")), lambda p, n: bool(p.get("fits")) and int(p["params"].get("ctx") or 0) >= per * n and (n == 1 or _precise(p, body)), most, meta)
        FIT_SEEN[key] = (time.time(), lo, why)
        if keep: AUTO[model["name"]], AUTO_WHY[model["name"]] = lo, why
        return lo, why

    base1 = planned(1, o.get("kv_cache_type"))
    kv = o.get("kv_cache_type") or base1["params"].get("kv_cache_type")
    base_ngl = _ngl_of(base1, meta)

    def ok_with(n, kv_t) -> bool:
        p = planned(n, kv_t)
        need_ctx = per if is_uni else (per * n)
        return bool(p.get("fits")) and int(p["params"].get("ctx") or 0) >= need_ctx and _ngl_of(p, meta) >= base_ngl and p["params"].get("kv_cache_type") == kv_t

    def search(fn) -> int:
        lo, hi = 1, max(1, most)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if fn(mid) else (lo, mid - 1)
        return lo

    lo, floor = search(lambda n: ok_with(n, kv)), str(settings.get("llama.parallel_kv_floor", "q8_0") or "")
    if floor and kv in ("f16", "bf16", "f32") and floor != kv and not o.get("kv_cache_type") and lo < most:
        lo2 = search(lambda n: ok_with(n, floor))
        if lo2 > lo:
            why = (_why_more(planned(lo2 + 1, floor), lo2 + 1, per, floor, base_ngl, meta) if lo2 < most else f"{most} is llama.parallel_most") + f" (context stored as {floor} so {lo2} fit at full GPU offload; {kv} gave {lo})"
            FIT_SEEN[key] = (time.time(), lo2, why)
            if keep: AUTO[model["name"]], AUTO_WHY[model["name"]] = lo2, why
            return lo2, why
    why = _why_more(planned(lo + 1, kv), lo + 1, per, kv, base_ngl, meta) if lo < most else f"{most} is llama.parallel_most"
    FIT_SEEN[key] = (time.time(), lo, why)
    if keep: AUTO[model["name"]], AUTO_WHY[model["name"]] = lo, why
    return lo, why

@contextlib.contextmanager
def _as_alone(on: bool):
    if not on:
        yield
        return
    ext, room = dict(optim.EXTERNAL), optim.GPU_ROOM["gb"]
    optim.reserve_external(0.0, 0.0, "nothing (planned as if alone)")
    optim.gpu_room(None)
    try: yield
    finally: optim.EXTERNAL.update(ext); optim.gpu_room(room)

def _set_flag(args: list, flag: str, val) -> list:
    a = list(args)
    if flag in a and a.index(flag) + 1 < len(a): a[a.index(flag) + 1] = str(val)
    else: a.extend([flag, str(val)])
    return a

def _flag_val(args: list, flag: str, default: str = "") -> str:
    return str(args[args.index(flag) + 1]) if flag in args and args.index(flag) + 1 < len(args) else default

def _role_args(role: str, body: dict = None) -> tuple:
    """Baseline role args overlaid with Portal's operational plan (options in body always win over Magpie defaults)."""
    a = [str(x) for x in (settings.get(f"llama.roles.{role}.args", []) or [])]
    body = body or {}
    if (v := opt(body, "num_ctx")) not in (None, "", 0, "0"): a = _set_flag(a, "-c", int(v))
    if (v := opt(body, "ngl") if opt(body, "ngl") not in (None, "") else opt(body, "num_gpu")) not in (None, ""): a = _set_flag(a, "-ngl", int(v))
    if (v := opt(body, "threads")) not in (None, "", 0, "0"): a = _set_flag(a, "-t", int(v))
    if (v := opt(body, "kv_cache_type")) not in (None, ""):
        a = _set_flag(_set_flag(a, "--cache-type-k", str(v)), "--cache-type-v", str(v))
    np_val = max(1, int(opt(body, "parallel") or 1))
    # Strip any duplicate -np from baseline args since load() emits -np explicitly
    while "-np" in a:
        idx = a.index("-np")
        del a[idx:idx + 2]
    return a, _flag_val(a, "-c", "8192"), np_val

def _whole_input(args: list) -> list:
    a = [str(x) for x in args]
    if "--embedding" not in a and "--embeddings" not in a or "-c" not in a: return a
    c = int(a[a.index("-c") + 1])
    for f in ("-b", "-ub"):
        if f in a: a[a.index(f) + 1] = str(max(c, int(a[a.index(f) + 1])))
        else: a += [f, str(c)]
    return a

def _why_more(p: dict, n: int, per: int, kv, base_ngl: int = 0, meta: dict = None) -> str:
    e = p.get("est") or {}
    if not p.get("fits"): return f"""{n} at once would need GPU {e.get("gpu_gb")} of {e.get("gpu_budget_gb")} GB and RAM {e.get("ram_gb")} of {e.get("host_budget_gb")} GB (weights {e.get("weights_gb")} GB, KV {e.get("kv_gb")} GB)"""
    if meta and base_ngl and _ngl_of(p, meta) < base_ngl: return f"""{n} at once would push layers off GPU ({_ngl_of(p, meta)} vs {base_ngl} layers; GPU {e.get("gpu_gb")} of {e.get("gpu_budget_gb")} GB)"""
    if p["params"].get("kv_cache_type") != kv: return f"""{n} at once only with context stored as {p["params"].get("kv_cache_type")} instead of {kv}"""
    return f"""{n} at once would get {int(p["params"].get("ctx") or 0) // n} tokens each of the {per} asked: GPU {e.get("gpu_gb")} of {e.get("gpu_budget_gb")} GB budget, {e.get("ngl")} layers on the GPU"""

def _asked_ctx(body: dict) -> int:
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    return int(o.get("num_ctx") or body.get("num_ctx") or 0)

def _scaled(body: dict, n: int) -> dict:
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    return {**body, "options": {**o, "num_ctx": int(o["num_ctx"]) * n}} if n > 1 and o.get("num_ctx") else body

def _choice_label(c: dict) -> str: return f"""KV {c["kv"]}: {c["ctx"]} tokens, {min(c["ngl"], c["of_layers"])}/{c["of_layers"]} layers on the GPU - {c["gpu_gb"]} GB GPU, {c["ram_gb"]} GB RAM (KV {c["kv_gb"]} GB){" - chosen" if c["chosen"] else ""}"""
def _kv_said(k: dict) -> str: return f"""KV cache checked at the last load: {k["measured_gb"]} GB reported by llama-server against {k["estimated_gb"]} GB estimated ({k["kv"]}, {k["ctx"]} tokens, {k["at"]}) - estimates now corrected by {k["correction"]}""" if k else "KV cache not yet checked against a load of this model: its size is the formula's"

def _since_start(sv: Service, most: int = 4_000_000) -> str:
    with open(sv.log, "rb") as f:
        f.seek(max(0, f.seek(0, 2) - most))
        t = f.read().decode(errors="replace")
    return t[t.rfind("\n=== "):]

class MainServer(Service):
    def __init__(self, name: str = "llama:main"):
        super().__init__(name, {"health": "/health", "slots": 1, "stop_timeout_s": 15}, events="llama", owner="llama")
        self.model, self.plan, self.loras, self.session, self.oom_before, self.killed, self.autosave, self.kv_check, self.mmproj, self.most, self.window, self.req_slots, self.req_per_ctx, self.kv_unified, self.batching, self.stream_at, self.slot_toks, self.file_toks, self.asked_at = None, {}, [], "default", -1, set(), None, {}, None, 1, 0, 0, 0, False, False, 0.0, {}, {}, {}   # batching: its slots were chosen for total output; stream_at: when a conversation kept on a numbered slot was last asked for here (live_stream); slot_toks: slot -> the tokens of the prompt last read into it; file_toks: context file -> the tokens it was saved with; asked_at: slot -> when a request last came to it
        self.spec["idle_stop_s"] = 0
        self.why_again = ""   # what the server before this one lacked (misfit), when it was stopped for that
        self._inter_active, self._inter_idle, self._inter_busy = 0, asyncio.Event(), asyncio.Event()   # how many live answers are under way, and both sides of that to wait for
        self._inter_idle.set()
        self._step = asyncio.Lock()   # one branch at a time reads a little beside a long live answer
        self.slot_meta = {}

    @property
    def live_stream(self) -> bool: return time.time() - self.stream_at < STREAM_HOLD_S   # a conversation is kept on Slot 1 here, so slots 0 and 1 are held for it

    def _log_attempt(self, event: str, **extra):
        name = self.model["name"] if self.model else None
        journal.event(f"llama.{event}", model=name, params=self.plan.get("params", {}), est=self.plan.get("est"), experiments=self.plan.get("experiments"), **extra)
        try:
            with open(crash_log(), "a") as f: f.write(json.dumps({"t": _now(), "event": event, "model": name, "params": self.plan.get("params", {}), "experiments": self.plan.get("experiments"), "env": self.plan.get("env"), **extra}) + "\n")
            if _fsize(crash_log()) > 2_000_000:
                keep = open(crash_log()).readlines()[-CRASH_LOG_MAX_LINES:]
                open(crash_log(), "w").writelines(keep)
        except OSError as e: print(f"[LLAMA] crash log write failed: {e}", flush=True)

    def note_exit(self, name: str, gb: float, kind: str = "") -> str:
        tail, proc = self.tail(120), self.proc
        kind = kind or ("node_stopping" if services.STOPPING["now"] else classify_exit(tail, proc.returncode, self.oom_before >= 0 and _oom_kills() > self.oom_before))
        LAST_CRASH.clear()
        LAST_CRASH.update({"t": _now(), "model": name, "returncode": proc.returncode, "kind": kind, "hint": EXIT_HINT.get(kind, ""), "mode": self.plan.get("mode"), "params": self.plan.get("params"), "est": self.plan.get("est"), "notes": self.plan.get("notes"), "experiments": self.plan.get("experiments"), "env": self.plan.get("env"), "tail": tail})
        print(f"[OPT] llama-server exited rc={proc.returncode} classified={kind} - details at /api/optimizer/last_crash", flush=True)
        self._log_attempt("crash", kind_=kind, returncode=proc.returncode)
        if kind == "memory" and (learned := optim.measure_compute(self.plan, name, _since_start(self))): LAST_CRASH["learned"] = {"compute": learned}
        elif kind == "memory": optim.mark(name, "bad", gb)
        elif kind == "memory_host": optim.mark(name, "bad_host", gb, ram_gb=self.plan.get("est", {}).get("ram_gb", 0))
        elif kind in ("gpu_fault", "stall"): optim.mark(name, "fault", gb, optim.fault_key(self.plan))
        _crash_file().write_text(json.dumps(LAST_CRASH, indent=1))
        self.status = f"failed ({kind})"
        return kind

    def budget_plan(self, model: dict, meta: dict, body: dict, n: int = 0) -> tuple:
        empty = bool(body.get("_empty"))
        ram, gpu = (0.0, 0.0) if empty else budget.held_by_others(self.name)
        optim.reserve_external(gpu, ram, "nothing (planned as if alone)" if empty else "other services on this node")
        n = n or parallel(model)
        body = _scaled(body, n)
        room = budget.can_free(services.REG, self.name, alone=empty)
        optim.gpu_room(None if empty or (free := optim.gpu_free_gb(room)) is None else free + ((budget.LEASES.get(self.name) or {}).get("gpu_gb", 0.0) if self.alive() else 0.0))
        s = optim.setup(meta, {**body, **(body.get("options") if isinstance(body.get("options"), dict) else {}), "_slots": n, "_ram_room_gb": room}, model["name"])
        return s, optim.plan(_effective_bytes(model), meta, s, model["name"])

    def slots_plan(self, model: dict, meta: dict, body: dict, most: int = 0, fresh: bool = True) -> tuple:
        o = {**body, **(body.get("options") if isinstance(body.get("options"), dict) else {})}
        if not optim.info().get("_gpu_probed"):
            try: optim.probe_gpu_heap(server_bin())
            except Exception: pass
        # Portal Server override: enact Portal's plan (parallel, num_ctx, kv_cache_type, kv_pool, min_slots).
        # Fits total KV pool to real node memory under UPPER bounds rather than hard-multiplying max_ctx * slots into OOM.
        if o.get("portal_plan"):
            min_n = max(0, int(o.get("min_slots") or 0))
            want_n = max(1, int(o.get("parallel") or 1), min_n)
            kv_pool_req = str(o.get("kv_pool") or "").strip().lower()
            is_uni = (kv_pool_req == "unified") and want_n > 1
            portal_tot = int(o.get("portal_total_ctx") or 0)
            per_ctx = int(o.get("num_ctx") or 0) or (portal_tot if is_uni else (portal_tot // max(1, int(o.get("parallel") or 1)))) or 32768
            trained_one = int(meta.get("context_length") or 0)
            if trained_one > 0: per_ctx = min(per_ctx, trained_one)
            min_per = min(per_ctx, int(o.get("min_ctx") or settings.get("llama.parallel_min_ctx", 4096) or 4096))
            ctx_strict = "ctx" in optim.firm_params(optim.load_rules(), o)
            ram, gpu = (0.0, 0.0) if body.get("_empty") else budget.held_by_others(self.name)
            optim.reserve_external(gpu, ram, "other services on this node")
            room = budget.can_free(services.REG, self.name, alone=bool(body.get("_empty")))
            optim.gpu_room(None if body.get("_empty") or (free := optim.gpu_free_gb(room)) is None else free + ((budget.LEASES.get(self.name) or {}).get("gpu_gb", 0.0) if self.alive() else 0.0))
            want_kv = o.get("kv_cache_type") or "q8_0"
            kv_floor = str(settings.get("llama.parallel_kv_floor", "q8_0") or "")
            kv_tries = list(dict.fromkeys([want_kv, *(["q8_0"] if want_kv in ("f16", "bf16") else []), *([kv_floor] if kv_floor and kv_floor != want_kv else [])]))
            base_o = {k: v for k, v in o.items() if k not in ("ngl", "num_gpu", "portal_total_ctx", "mode", "firm", "floors")}
            # Measure single-slot baseline GPU offload at a safe baseline ctx so huge per_ctx never zeros out base_ngl.
            eff_b = _effective_bytes(model)
            s1 = optim.setup(meta, {**body, **base_o, "mode": "UPPER", "num_ctx": min(per_ctx, 32768), "kv_cache_type": kv_tries[0], "firm": ["kv_cache_type"], "floors": {"ctx": min(per_ctx, 4096)}, "_slots": 1, "_ram_room_gb": room}, model["name"])
            base_ngl = _ngl_of(optim.plan(eff_b, meta, s1, model["name"]), meta)

            def _try_plan(n_try: int, kv_try: str, tot_cap: int, tot_floor: int, ngl_fl: int):
                floors = {**(o.get("floors") or {}), **({"ngl": ngl_fl} if ngl_fl > 0 else {}), **({} if ctx_strict else {"ctx": tot_floor})}
                firm_l = ["ctx", "kv_cache_type"] if ctx_strict else ["kv_cache_type"]
                enacted_opts = {**base_o, **({} if ctx_strict else {"mode": "UPPER"}), "num_ctx": tot_cap, "kv_cache_type": kv_try, "firm": firm_l, **({"floors": floors} if floors else {})}
                enacted = {**body, "options": enacted_opts}
                s = optim.setup(meta, {**enacted, **enacted_opts, "_slots": n_try, "_ram_room_gb": room}, model["name"])
                pl = optim.plan(eff_b, meta, s, model["name"])
                e = pl.get("est") or {}
                eff_room = max(room, float(e.get("host_budget_gb") or 0))
                ram_over = max(0.0, float(e.get("ram_gb") or 0) - eff_room)
                gpu_over = max(0.0, float(e.get("gpu_gb") or 0) - float(e.get("gpu_budget_gb") or 0))
                ram_ok = bool(pl.get("fits")) and ram_over <= 0.05
                return s, pl, ram_ok, _ngl_of(pl, meta), ram_over + gpu_over

            best_partial, best_any, best_any_key = None, None, None
            n_seq = [want_n] if is_uni else list(range(want_n, 0, -1))
            for kv_try in kv_tries:
                for n_try in n_seq:
                    tot_cap = (portal_tot if (is_uni and portal_tot >= min_per) else min(trained_one * n_try if trained_one else per_ctx * n_try, per_ctx * n_try))
                    tot_floor = min(tot_cap, min_per if is_uni else (min_per * n_try))
                    # Pass 1: preserve full single-stream GPU offload (base_ngl)
                    s, pl, ram_ok, ng_got, over = _try_plan(n_try, kv_try, tot_cap, tot_floor, base_ngl)
                    if ram_ok and ng_got >= base_ngl:
                        return n_try, s, pl
                    # Pass 2: allow partial GPU offload (>0 layers) before ever accepting CPU-only ngl=0
                    s2, pl2, ram_ok2, ng_got2, over2 = _try_plan(n_try, kv_try, tot_cap, tot_floor, 0)
                    if ram_ok2 and ng_got2 > 0 and (best_partial is None or (ng_got2, n_try) > (_ngl_of(best_partial[2], meta), best_partial[0])):
                        best_partial = (n_try, s2, pl2)
                    cand_key = (0 if ram_ok2 else 1, round(over2, 3), -ng_got2, -n_try)
                    if best_any is None or cand_key < best_any_key:
                        best_any, best_any_key = (n_try, s2, pl2), cand_key
            if best_partial is not None: return best_partial
            return best_any
        asked, most = _asked_ctx(body), most or (parallel(model) if pools.wanted(model["name"]) or str(settings.get("llama.parallel", "auto")).lower() != "auto" else int(settings.get("llama.parallel_most", 16)) if for_output(model, body) else min(parallel(model), 4))
        if asked and "ctx" in optim.firm_params(optim.load_rules(), o):
            if (n := int(o.get("parallel") or 0)): return n, *self.budget_plan(model, meta, body, n)
        if asked: return self._most_at_once(model, meta, body, most, asked if "ctx" in optim.firm_params(optim.load_rules(), o) else max(asked, int(settings.get("llama.parallel_min_ctx", 4096))), fresh)
        min_per = int(settings.get("llama.parallel_min_ctx", 4096))
        for n_try in range(max(1, most), 0, -1):
            s, plan = self.budget_plan(model, meta, body, n_try)
            if plan.get("fits"):
                p = plan["params"]
                return (min(n_try, max(1, int(p.get("ctx") or 0) // min_per)) if p.get("ctx") else n_try), s, plan
        s, plan = self.budget_plan(model, meta, body, 1)
        return 1, s, plan

    def _most_at_once(self, model: dict, meta: dict, body: dict, most: int, asked: int, fresh: bool = True) -> tuple:
        o = body.get("options") if isinstance(body.get("options"), dict) else {}
        key = ("at_once", model["name"], asked, most, o.get("kv_cache_type"), json.dumps(optim.fit_set(), sort_keys=True), bool(body.get("_empty")), for_output(model, body))
        if not fresh and (seen := FIT_SEEN.get(key)) and time.time() - seen[0] < float(settings.get("llama.fit_keep_s", 600)): lo, why = seen[1], seen[2]
        elif key[-1]:
            lo, why = most_output(lambda k: self.budget_plan(model, meta, body, k)[1], lambda p, k: bool(p.get("fits")) and int(p["params"].get("ctx") or 0) >= asked * k and (k == 1 or _precise(p, body)), most, meta)
            FIT_SEEN[key] = (time.time(), lo, why)
        else:
            base_ngl = _ngl_of(self.budget_plan(model, meta, body, 1)[1], meta)
            ok = lambda k: bool((p := self.budget_plan(model, meta, body, k)[1]).get("fits")) and int(p["params"].get("ctx") or 0) >= asked * k and _ngl_of(p, meta) >= base_ngl
            lo, hi = 1, max(1, most)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if ok(mid) else (lo, mid - 1)
            why = "" if lo >= most else _why_more(nxt := self.budget_plan(model, meta, body, lo + 1)[1], lo + 1, asked, nxt["params"].get("kv_cache_type"), base_ngl, meta)
            FIT_SEEN[key] = (time.time(), lo, why)
        s, plan = self.budget_plan(model, meta, body, lo)
        return lo, s, {**plan, "at_once_why": why or (f"""{most} is the most wanted here ({"the pool's number" if pools.wanted(model["name"]) else "llama.parallel"})""" if lo > 1 else "")}

    def misfit(self, model: dict, body: dict, is_warm: bool = False) -> str:
        """What the running server lacks for a request, in words; "" when it holds this exact model, LoRAs and mmproj with enough slots and context per slot. A request that only plans differently is not turned away: that would close the server under the streams it serves."""
        if not self.model or self.model["path"] != model["path"]: return "another model"
        if (want := held_loras(body)[0]) is not None and set(self.loras) != set(want): return f"""LoRAs {", ".join(self.loras) or "none"} -> {", ".join(want) or "none"}"""
        if self.mmproj != _proj_used(model): return "another projector"
        if self.live_stream and not is_warm and str(opt(body, "id_slot")) != "1": return ""   # a branch or background work runs in the layout there is: only the live conversation itself, or loading on purpose, may have the server its context sits in loaded again
        o = body.get("options") if isinstance(body.get("options"), dict) else {}
        kv_req = str(o.get("kv_pool") or "").strip().lower()
        if kv_req in ("unified", "split") and (kv_req == "unified") != bool(self.kv_unified): return f"""slots {"sharing one context" if self.kv_unified else "with a context each"} -> {kv_req}"""
        want_n = max(int(o.get("parallel") or 0), int(o.get("min_slots") or 0))
        want_per = int(o.get("num_ctx") or body.get("num_ctx") or 0) or (int(o.get("portal_total_ctx") or 0) // max(1, int(o.get("parallel") or 1)) if o.get("portal_total_ctx") else 0)
        total_ctx = int((self.plan.get("params") or {}).get("ctx") or self.meta.get("ctx") or 0)
        have_per = max(total_ctx if self.kv_unified else (total_ctx // max(1, self.slots)), self.req_per_ctx)
        want_kv, have_kv = str(o.get("kv_cache_type") or "").strip().lower(), str((self.plan.get("params") or {}).get("kv_cache_type") or self.meta.get("kv") or "").strip().lower()
        # Only reload for kv_cache_type if explicitly requested by a portal_plan warm/load call (never mid-session from routine chat/branch turns)
        if is_warm and o.get("portal_plan") and want_kv and have_kv and want_kv != have_kv and self.active == 0: return f"KV type {have_kv} -> {want_kv}"
        if want_n > max(self.slots, self.req_slots): return f"slots {self.slots} -> {want_n}"
        if want_per > have_per: return f"context for one request {have_per} -> {want_per}"
        return ""

    def satisfied(self, model: dict, body: dict, is_warm: bool = False) -> bool: return not self.misfit(model, body, is_warm)

    async def before_stop(self):
        if self.slots > 1: return
        try: print(f"[KV] {await ring_save(self, self.session)}", flush=True)
        except Exception as e: print(f"[KV] save before stopping failed: {e}", flush=True)

    async def load(self, model: dict, body: dict, session: str, _replanned: int = 0):
        (loras, absent), meta = held_loras(body), await model_meta(model)
        if loras is None: loras = list(self.loras) if self.model and self.model["path"] == model["path"] else []   # loaded again for another reason: with the adapters it had
        if absent: print(f"""[LLAMA] LoRA(s) not on this machine, loaded without them: {", ".join(absent)} (place them in {lora_dir()})""", flush=True)
        async with self.lock:
            room = budget.can_free(services.REG, self.name, alone=False)
            if not opt(body, "portal_plan") and str(settings.get("llama.parallel", "auto")).lower() == "auto" and not pools.wanted(model["name"]): print(f"""[OPT] requests at once that fit for {model["name"]}: {(await asyncio.to_thread(auto_fit, model, meta, body, True, room))[0]} - not more: {AUTO_WHY.get(model["name"], "")}""", flush=True)
            n, s, plan = self.slots_plan(model, meta, body)
            p, asked = plan["params"], _asked_ctx(body)
            self.window = _per_slot(body)
            plan["sigc"], plan["want_ctx"] = s["sigc"], asked * n if asked else s["given"]["ctx"][0]
            kv_req_log = str(opt(body, "kv_pool") or "").strip().lower()
            ctx_lbl = f"""{int(p.get("ctx") or 0)} tokens shared (unified)""" if (kv_req_log == "unified" and n > 1) else f"""{int(p.get("ctx") or 0) // n} tokens each"""
            print(f"""[OPT] {n} request(s) at once, {ctx_lbl}{f" (asked {asked})" if asked else ""}{"" if plan.get("fits") is not False else " - NOT fitting by the estimate, loaded as asked: the load decides"}""", flush=True)
            if n > 1: plan["features"] = {**plan.get("features", {}), "ring_restore": False}
            print("[OPT] plan:", json.dumps({k: plan[k] for k in ("mode", "goals", "experiments", "rules", "params", "bounds", "est", "fits", "notes") if k in plan}), flush=True)
            if (over := _too_far_over(plan, self.name)): raise HTTPException(status_code=507, detail=over)
            lora_files = [os.path.join(lora_dir(), l) for l in loras]
            o = body.get("options") if isinstance(body.get("options"), dict) else {}
            if o.get("draft_model") and not os.path.isabs(o["draft_model"]) and os.path.exists(os.path.join(local_dir(), o["draft_model"])): o["draft_model"] = os.path.join(local_dir(), o["draft_model"])
            self.port = int(self.spec.get("port") or os.getenv("INTERNAL_LLAMA_PORT") or services.free_port())
            feats = _binary_features(server_bin())
            kv_req = str(opt(body, "kv_pool") or "").strip().lower()
            use_kvu = (kv_req == "unified") and n > 1
            kvu_flags = []
            if use_kvu:
                if not feats.get("kv_unified"):
                    raise HTTPException(status_code=400, detail="Portal requested kv_pool='unified', but this node's llama-server binary does not support --kv-unified.")
                kvu_flags = ["--kv-unified", *(["--no-cache-idle-slots"] if feats.get("no_cache_idle_slots") else [])]
            lm_flags = ["--load-mode", os.getenv("LLAMA_LOAD_MODE", "none")] if feats.get("load_mode") else []
            sps_flags = ["-sps", "0.0"] if (n > 1 and feats.get("sps")) else []
            save_flags = ["--slot-save-path", cache_dir()] if feats.get("slot_save_path") else []
            if n > 1 and opt(body, "batch_size") in (None, "") and plan["params"].get("ubatch_size"): plan["params"]["batch_size"] = plan["params"]["ubatch_size"]   # with several at once every word of an answer waits for a whole batch of what is read beside it: no longer than the machine takes in one pass, which reads just as fast
            cli_a = optim.cli_args(plan)
            ckpt_n = int(settings.get("llama.ctx_checkpoints", 4) or 4)
            ckpt_flags = ["--ctx-checkpoints", str(ckpt_n)] if (feats.get("ctx_checkpoints") and "--ctx-checkpoints" not in cli_a) else []
            # Adaptive checkpoint RAM: 26B+ hybrid SSM models need ~1.5 GB across 3 slots so Slot 1's checkpoint isn't evicted (causing 50s cold re-prefills), while staying well below 8 GB OOM risk
            tot_ram_gb = float((hardware.facts() or {}).get("ram_gb") or 0.0)
            def_cram = 1536 if (model["size"] >= 10e9 and tot_ram_gb >= 24.0) else 512
            cram_mib = int(settings.get("llama.cache_ram_mib", def_cram) if settings.get("llama.cache_ram_mib") is not None else def_cram)
            cram_flags = ["--cache-ram", str(cram_mib)] if (feats.get("cache_ram") and "--cache-ram" not in cli_a) else []
            cmd = [server_bin(), "--host", "127.0.0.1", "--port", str(self.port), "-m", model["path"], "-np", str(n), *sps_flags, *kvu_flags, *lm_flags, *save_flags, *ckpt_flags, *cram_flags, *cli_a]
            for lf in lora_files: cmd += ["--lora", lf]
            if (mm := _proj_used(model)): cmd += ["--mmproj", mm]
            req_n = max(n, int(o.get("parallel") or 0), int(o.get("min_slots") or 0))
            req_per = max(int(o.get("req_num_ctx") or 0), int(o.get("num_ctx") or 0) or (int(o.get("portal_total_ctx") or 0) // max(1, int(o.get("parallel") or 1))))
            if not (self.model and self.model["path"] == model["path"]): self.stream_at = 0.0
            self.batching = for_output(model, body)
            self.model, self.loras, self.plan, self.session, self.status, self.closing, self.slots, self.mmproj, self.most, self.req_slots, self.req_per_ctx, self.kv_unified = model, list(loras), plan, session, "starting", False, n, mm, parallel(model), req_n, req_per, use_kvu
            self.slot_meta, self.slot_toks, self.file_toks, self.asked_at = {}, {}, {}, {}
            self.meta = {"model": model["name"], "ctx": p.get("ctx") or 0, "kv": p.get("kv_cache_type") or "default", "kv_pool": "unified" if use_kvu else "split", "parallel": n, "parallel_why": plan.get("at_once_why") or AUTO_WHY.get(model["name"], ""), "loras": list(loras), "loras_absent": absent, "loaded_at": round(time.time(), 1), "loaded_for": self.why_again}
            print("[LLAMA] cmd:", cmd, "env overrides:", plan["env"], flush=True)
            used_before, self.oom_before = optim.gpu_used_bytes(), _oom_kills()
            self.spawn(cmd, plan["env"])
            self._log_attempt("spawn")
            replan = False
            async with httpx.AsyncClient(base_url=self.base(), timeout=None, **self.connector()) as c:
                for _ in range(int(os.getenv("LLAMA_START_TIMEOUT_S", 600))):
                    if self.proc.poll() is not None:
                        await asyncio.sleep(0.5)
                        est_gpu = float((plan.get("est") or {}).get("gpu_gb") or 0.0)
                        kind = self.note_exit(model["name"], est_gpu)
                        if kind in ("memory", "memory_host") and _replanned < int(os.getenv("LLAMA_START_REPLANS", 3)):
                            replan = True
                            break
                        raise HTTPException(status_code=500, detail=f"""llama-server exited during startup ({kind}{": " + EXIT_HINT[kind] if kind in EXIT_HINT else ""}) - {_exit_said(self.proc, self.tail(40))} - full output at /api/optimizer/last_crash""")
                    try:
                        if (await c.get("/health", timeout=5.0)).status_code == 200:
                            smoke = await smoke_test(c)
                            print("[OPT] smoke test:", smoke, flush=True)
                            if smoke["ok"] is False: print("[OPT] WARNING degenerate output right after load - suspect flash_attn / kv type / unified memory:", p, plan["env"], flush=True)
                            if plan["mode"] != "OFF":
                                optim.measure(plan, model["name"], (optim.gpu_used_bytes() - used_before) / 1e9, hardware.rss_gb(self.proc.pid))
                                self.kv_check = optim.measure_kv(plan, model["name"], _since_start(self))
                                optim.measure_compute(plan, model["name"], _since_start(self))
                            self.status, self.last_use, self.t_up, self.why_again = "up", time.time(), time.time(), ""
                            self.measure((optim.gpu_used_bytes() - used_before) / 1e9)
                            if plan.get("features", {}).get("ring_restore", True):
                                try: LAST_RESTORE[session] = await ring_restore(self, session)
                                except Exception as e: LAST_RESTORE[session] = {"restored": False, "reason": str(e)}
                                print(f"[KV] {LAST_RESTORE[session]}", flush=True)
                            journal.event("llama.ready", model=model["name"], params=p, est=plan.get("est"), smoke=smoke, session=session)
                            return
                    except httpx.RequestError: pass
                    await asyncio.sleep(1)
            if not replan:
                await self.kill("no answer during startup")
                raise HTTPException(status_code=500, detail="llama-server timed out during startup")
        print(f"""[OPT] startup died from memory exhaustion - waiting for its memory to come back, then replanning once under the budget just learned (RAM free {await _settle():.1f} GB)""", flush=True)
        await self.load(model, body, session, _replanned=_replanned + 1)

    def on_exit(self):
        self.note_exit(self.model["name"] if self.model else "", self.plan.get("est", {}).get("gpu_gb", 0))
        budget.release(self.name)

    def slots_now(self) -> dict:
        """What is kept of each slot, set right by what really runs: a slot is reading or writing only while a request is on it, and then with that request's own figures. What a request leaves behind when it breaks off cannot pass for work."""
        on = {str(j._assigned_slot): j for j in list(jobs.JOBS.values()) if getattr(j, "service", None) is self and getattr(j, "holds_slot", False) and getattr(j, "_assigned_slot", None) is not None}
        out = {k: {**m, **({"state": "idle"} if k not in on and m.get("state") in ("reading", "writing") else {})} for k, m in self.slot_meta.items()}
        for k, j in on.items(): out[k] = {**out.get(k, {}), "state": j.phase, "job": j.id, "for_s": round(time.time() - (j.t_grant or j.t0), 1), "quiet_s": round(time.time() - j.t_moved, 1), "out_n": j.out_n, **({"n_tokens": u} if (u := int((j.record.get("ctx") or {}).get("used") or 0)) else {}), **({"asked": int(j.record["prompt_est"])} if j.record.get("prompt_est") else {})}
        return out

    def info(self) -> dict: return {**super().info(), **({"model": self.model["name"], "slot_meta": self.slots_now(), "plan": {k: self.plan.get(k) for k in ("mode", "params", "est", "experiments", "notes")}} if self.model and self.ready() else {})}

# --- KV ring ---

def _ring_file(sv: MainServer, session: str) -> str: return re.sub(r"[^A-Za-z0-9._-]", "_", f"""ring__{sv.model["name"]}__{sv.meta.get("kv")}__fa{sv.plan.get("params", {}).get("flash_attn")}__{session}""") + ".bin"

def ring_entries() -> list:
    es = [{"file": f, "size": _fsize(os.path.join(cache_dir(), f)), "mtime": os.path.getmtime(os.path.join(cache_dir(), f))} for f in os.listdir(cache_dir()) if f.startswith("ring__") and f.endswith(".bin")]
    return sorted(es, key=lambda e: e["mtime"], reverse=True)

PINNED: dict = {"fn": lambda f: False}

def _ring_prune(keep: str = ""):
    for e in ring_entries()[KV_RING_SIZE:]:
        if e["file"] != keep and not PINNED["fn"](e["file"]): Path(cache_dir(), e["file"]).unlink(missing_ok=True)

def _observed(kind: str, t0: float, session: str, res: dict) -> dict:
    journal.event(kind, session=session, seconds=round(time.time() - t0, 3), **{f: v for f, v in res.items() if v is None or isinstance(v, (str, int, float, bool))})
    return res

async def ring_save(sv: MainServer, session: str, slot: int = 0, filename: str = "", expect: int = 0) -> dict:
    """Keeps a slot's context as a file. expect: how many tokens it should hold; with another number something else was read into the slot meanwhile, and the file is not kept: restored later, it would pass for a prefix it is not."""
    t0 = time.time()
    if not (sv.model and sv.alive()): return _observed("kv.save", t0, session, {"saved": False, "reason": "no model loaded"})
    free_gb = shutil.disk_usage(cache_dir()).free / 1e9
    if free_gb < KV_MIN_FREE_GB: return _observed("kv.save", t0, session, {"saved": False, "reason": f"free disk {free_gb:.1f} GB below KV_MIN_FREE_GB={KV_MIN_FREE_GB}"})
    fn = os.path.basename(filename) if filename else _ring_file(sv, session)
    sl = max(0, min(int(slot), max(0, sv.slots - 1)))
    r = await sv.client().post(f"/slots/{sl}", params={"action": "save"}, json={"filename": f"tmp__{fn}"})
    d = r.json() if r.status_code == 200 else {}
    if not d.get("n_saved"):
        Path(cache_dir(), f"tmp__{fn}").unlink(missing_ok=True)
        return _observed("kv.save", t0, session, {"saved": False, "reason": f"HTTP {r.status_code} or empty slot {sl}", "detail": r.text})
    if expect and abs(d["n_saved"] - expect) > 2:
        Path(cache_dir(), f"tmp__{fn}").unlink(missing_ok=True)
        return _observed("kv.save", t0, session, {"saved": False, "gave_way": True, "reason": f"""slot {sl} held {d["n_saved"]} tokens where {expect} were read: an answer came in between"""})
    os.replace(os.path.join(cache_dir(), f"tmp__{fn}"), os.path.join(cache_dir(), fn))
    if not filename: _ring_prune(keep=fn)
    return _observed("kv.save", t0, session, {"saved": True, "slot": sl, "file": fn, "n_saved": d["n_saved"], "bytes": d.get("n_written")})

async def ring_restore(sv: MainServer, session: str, slot: int = 0, filename: str = "") -> dict:
    t0, fn = time.time(), os.path.basename(filename) if filename else _ring_file(sv, session)
    topo = {"slots": sv.slots, "kv_pool": "unified" if sv.kv_unified else "split"}
    if not os.path.exists(os.path.join(cache_dir(), fn)):
        return _observed("kv.restore", t0, session, {"restored": False, "missing": True, "reason": f"no saved context {fn}", **topo})
    sl = max(0, min(int(slot), max(0, sv.slots - 1)))
    r = await sv.client().post(f"/slots/{sl}", params={"action": "restore"}, json={"filename": fn})
    sv.slot_toks.pop(sl, None)
    if r.status_code == 200:
        if fn in sv.file_toks: sv.slot_toks[sl] = sv.file_toks[fn]
        os.utime(os.path.join(cache_dir(), fn))
        return _observed("kv.restore", t0, session, {"restored": True, "slot": sl, "file": fn, "n_tokens": int(r.json().get("n_restored") or 0), **topo})
    tail_txt = "\n".join(sv.tail(15)) if hasattr(sv, "tail") else ""
    mismatch = ("n_stream mismatch" in tail_txt) or ("invalid slot save file" in r.text.lower()) or ("no available space" in r.text.lower())
    reason = f"""n_stream mismatch (saved under different slot count / kv_pool; live is {sv.slots} slot(s), {topo["kv_pool"]})""" if mismatch else f"HTTP {r.status_code}: {r.text[:240]}"
    return _observed("kv.restore", t0, session, {"restored": False, "mismatch": mismatch, "reason": reason, "slot": sl, "file": fn, "detail": r.text[:400], **topo})

async def clone_slot(sv: MainServer, from_slot: int, to_slot: int) -> dict:
    """Duplicates KV state from one slot (e.g. Slot 0 primary stream) into another slot (e.g. Slot 2 branch)."""
    if not (sv.model and sv.alive()) or sv.slots <= 1: return {"cloned": False, "reason": "single-slot or not running"}
    src, dst = max(0, min(int(from_slot), sv.slots - 1)), max(0, min(int(to_slot), sv.slots - 1))
    if src == dst: return {"cloned": False, "reason": "same slot"}
    fn = f"branch_clone_{src}_to_{dst}.bin"
    s_res = await ring_save(sv, f"clone-{src}", slot=src, filename=fn)
    if not s_res.get("saved"): return {"cloned": False, "reason": s_res.get("reason", "save failed")}
    r_res = await ring_restore(sv, f"clone-{dst}", slot=dst, filename=fn)
    if r_res.get("restored"):
        src_m = {k: v for k, v in (sv.slot_meta.get(str(src)) or {}).items() if k not in ("miss", "state")}
        if src in sv.slot_toks: sv.slot_toks[dst] = sv.slot_toks[src]
        sv.slot_meta[str(dst)] = {**src_m, "valid": True, "cloned_from": src, "n_tokens": int(s_res.get("n_saved") or src_m.get("n_tokens") or 0), "updated": round(time.time(), 1)}
    return {"cloned": bool(r_res.get("restored")), "from_slot": src, "to_slot": dst, "n_saved": s_res.get("n_saved")}

async def _autosave_after_idle(sv: MainServer, session: str):
    try:
        await asyncio.sleep(KV_AUTOSAVE_IDLE_S)
        if sv.active == 0 and sv.plan.get("features", {}).get("ring_autosave", True) and sv.ready(): print(f"[KV] autosave: {await ring_save(sv, session)}", flush=True)
    except asyncio.CancelledError: pass

# --- The adapter ---

CHAT = {"options": {"num_predict": "n_predict", "temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p", "repeat_penalty": "repeat_penalty", "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty", "seed": "seed", "stop": "stop"}, "think": {"field": "chat_template_kwargs.enable_thinking", "map": {"false": False, "off": False, "none": False, "": False, "0": False}, "else": True}, "effort_field": "chat_template_kwargs.reasoning_effort", "tools": "native"}

class LlamaAdapter(Adapter):
    journal_family = "llama"
    capabilities = {c: {"streams": c in ("chat", "generate")} for c in ("chat", "generate", "embed", "decide", "kv_cache", "lora")}

    def __init__(self):
        super().__init__("llama")
        self.mains, self.roles = {}, {}
        self.main = MainServer()

    def models(self) -> list: return [_model_entry(m) for m in scan_models()] + _lora_entries()
    def status(self) -> dict:
        inf = optim.info()
        return {
            "server_bin": server_bin(), "features": _binary_features(),
            "backend": inf.get("backend"), "tags": inf.get("tags") or [],
            "vram_gb": round((inf.get("vram") or 0) / 1e9, 2),
            "gtt_gb": round((inf.get("gtt") or 0) / 1e9, 2),
            "probed_gpu_gb": round((inf.get("probed_gpu_bytes") or 0) / 1e9, 2),
            "probed_gpu_source": inf.get("probed_gpu_source") or "",
            "scanned_roots": _gguf_roots(), "scanned_models": [m["name"] for m in scan_models()],
            "main_speed": SPEED,
            "last_crash": {k: last_crash().get(k) for k in ("t", "model", "kind")} if last_crash() else None,
        }
    def _role(self, job) -> str:
        cap = job.body.get("_warm_role") if job.capability == "warm" and isinstance(job.body, dict) else job.capability
        return {"embed": "embed", "decide": "decide"}.get(cap, "main")

    def _role_server(self, role: str) -> Service:
        if role not in self.roles: self.roles[role] = Service(f"llama:{role}", {"health": "/health", "slots": 1, "idle_stop_s": settings.get(f"llama.roles.{role}.idle_stop_s", 0), "stop_timeout_s": 15}, events="engine", owner="llama")
        return self.roles[role]

    def need(self, job) -> dict:
        m = require_model(self._model_for(job))
        role = self._role(job)
        if role == "main":
            sv = self._main_for(m)
            _, _, plan = sv.slots_plan(m, model_meta_sync(m), job.body)
            est = plan.get("est") or {}
            ram_est = float(est.get("ram_gb") or m["size"] / 1e9)
            ram = min(ram_est, budget.can_free(services.REG, sv.name))
            async def load(j):
                self.main = sv
                await sv.load(m, j.body, extract_session(j.body))
            return {"service": sv, "est_gb": ram, "ram_gb": ram, "gpu_gb": float(est.get("gpu_gb") or 0), "label": m["name"], "load": load}
        sv = self._role_server(role)
        r_args, r_ctx, r_np = _role_args(role, job.body)
        sig = f"""{m["name"]}:{r_ctx}:{r_np}"""
        keep_opt = opt(job.body, "keep")
        keep_role = bool(keep_opt) if keep_opt is not None else bool(settings.get(f"llama.roles.{role}.keep", True))
        async def load(j):
            sv.meta = {"model": m["name"], "ctx": int(r_ctx or 0), "parallel": int(r_np or 1)}
            args = [server_bin(), "--host", "127.0.0.1", "--port", "{port}", "-m", m["path"], "-np", str(r_np), *_whole_input(r_args)]
            used_before = optim.gpu_used_bytes()
            if not await sv.start(args, optim.node_env(), sig=sig): raise RuntimeError(f"""llama:{role} did not start ({sv.status}): {" | ".join(sv.tail(3))}""")
            sv.measure(max(0.0, (optim.gpu_used_bytes() - used_before) / 1e9))
        return {"service": sv, "est_gb": m["size"] / 1e9 * float(settings.get("llama.role_ram_factor", 1.2)), "ram_gb": min(m["size"] / 1e9 * float(settings.get("llama.role_ram_factor", 1.2)), budget.can_free(services.REG, sv.name)), "keep": keep_role, "label": m["name"], "load": load}

    def plan(self, capability: str, model: str, want: dict) -> dict:
        if self._role(types.SimpleNamespace(capability=capability)) != "main": return super().plan(capability, model, want)
        m = require_model(self._model_for(types.SimpleNamespace(capability=capability, model=model)))
        sv = self._main_for(m)
        empty = bool(want.get("_empty"))
        room = budget.can_free(services.REG, sv.name, alone=empty)
        with _as_alone(empty):
            fit, why = auto_fit(m, model_meta_sync(m), want, keep=False, room_gb=room) if str(settings.get("llama.parallel", "auto")).lower() == "auto" and not pools.wanted(m["name"]) else (0, AUTO_WHY.get(m["name"], ""))
            n, _, pl = sv.slots_plan(m, model_meta_sync(m), want, most=fit, fresh=False)
        e, lease, why = pl.get("est") or {}, budget.LEASES.get(sv.name) or {}, pl.get("at_once_why") or why
        held = sv.running() and lease.get("measured")
        parts = {"weights": e["weights_gb"], f"""KV cache {e["kv"]} for {e["ctx"]} tokens ({"checked against a load" if e["kv_checked"] else "estimated"})""": e["kv_gb"], "compute buffers and the rest": round(max(0.0, e["gpu_gb"] + e["host_gb"] - e["weights_gb"] - e["kv_gb"]), 2)} if e.get("weights_gb") is not None else {}
        return {"service": sv.name, "ram_gb": round(lease["ram_gb"] if held else float(e.get("ram_gb") or m["size"] / 1e9), 2), "gpu_gb": round(float(e.get("gpu_gb") or 0), 2), "alone": budget.alone(sv.name, {}), "keep": False, "source": "measured" if held else "estimated", "parts": parts, "chosen": {"ctx": e.get("ctx"), "kv": e.get("kv"), "ngl": e.get("ngl"), "fits_estimate": pl.get("fits"), "at_once": n, "per_request": int(e.get("ctx") or 0) // n}, "choices": [{**c, "label": _choice_label(c)} for c in pl.get("choices", [])], "checked": _kv_said(sv.kv_check or optim.kv_last(m["name"])), "loads_as": f"""{n} request(s) at once, {int(e.get("ctx") or 0) // n} tokens of context each{"" if pl.get("fits") is not False else " - does not fit by the estimate; loaded as asked, the load decides"}{f" (not more: {why})" if why else ""}{f"; running now with {sv.slots} at once" if sv.running() else ""}""", "notes": pl.get("notes", [])}

    def _main_for(self, m: dict) -> MainServer:
        if m["path"] not in self.mains: self.mains[m["path"]] = self.main if not self.main.model and not self.mains else MainServer(f"""llama:{re.sub(r"[^A-Za-z0-9._-]", "_", m["name"])[:60]}""")
        return self.mains[m["path"]]

    def _model_for(self, job) -> str: return job.model or settings.get(f"defaults.{job.capability}_model") or settings.get(f"llama.roles.{job.capability}.model") or ""

    def fits(self, service, job) -> bool:
        m = find_model(self._model_for(job))
        if not m: return True
        if not isinstance(service, MainServer):
            _, r_ctx, r_np = _role_args(self._role(job), job.body)
            if service.ready() and (service.meta or {}).get("model") == m["name"]:
                have_ctx = int((service.meta or {}).get("ctx") or 0)
                have_np = int((service.meta or {}).get("parallel") or 1)
                if (not int(r_ctx or 0) or have_ctx >= int(r_ctx or 0)) and have_np >= int(r_np or 1):
                    return True
            return service.sig == f"""{m["name"]}:{r_ctx}:{r_np}"""
        return service.satisfied(m, job.body, is_warm=(job.capability == "warm")) and not self._more_for_background(service, m, job)

    def misfit(self, service, job) -> str:
        """Why a job has the running server loaded again."""
        return (service.misfit(find_model(self._model_for(job)), job.body, is_warm=(job.capability == "warm")) or "more slots for work in the background") if isinstance(service, MainServer) else ""

    def _more_for_background(self, sv, m: dict, job) -> bool:
        if opt(job.body, "portal_plan") or job.priority > 0 or sv.live_stream or (sv.window == _per_slot(job.body) and sv.batching == for_output(m, job.body)) or str(settings.get("llama.parallel", "auto")).lower() != "auto" or pools.wanted(m["name"]): return False
        return auto_fit(m, model_meta_sync(m), job.body, keep=False, room_gb=budget.can_free(services.REG, sv.name, alone=False))[0] > sv.slots

    def slot_admits(self, sv, job, active_jobs: dict) -> tuple:
        """Per-slot exclusivity, and Slot 0 and 1 held for a live conversation while one is kept here (sv.live_stream: something asked for one of them by number, or a stream's context is marked on one). A server without one, such as one that only reads documents, works on every slot it has.
        With a live conversation the guarantees are: (1) two branches never double-book Slot 2 inside llama-server (preventing silent 600s internal queuing & false watchdog kills),
        and (2) Slot 1 stays exclusively reserved for Stream 1 interactive turns so 2 tasks + Slot 0 can never lock out the user."""
        if not isinstance(sv, MainServer) or sv.slots <= 1 or job.capability == "warm":
            job._assigned_slot = 0 if (isinstance(sv, MainServer) and sv.slots == 1) else None
            return True, ""
        taken = {
            getattr(j, "_assigned_slot", None)
            for j in list(active_jobs.values())
            if j is not job and getattr(j, "holds_slot", False) and getattr(j, "service", None) is sv and getattr(j, "_assigned_slot", None) is not None
        }
        req_slot = opt(job.body, "id_slot")
        prio = int(getattr(job, "priority", 0) or 0)
        if req_slot in (0, 1, "0", "1") or (not sv.stream_at and any(m.get("sig") for m in sv.slot_meta.values())): sv.stream_at = time.time()
        if not sv.live_stream:
            free = [sl for sl in range(sv.slots) if sl not in taken]
            if not free: return False, f"waiting for a free slot on {sv.name}"
            job._assigned_slot = int(req_slot) if str(req_slot).isdigit() and int(req_slot) in free else free[0]
            return True, ""
        is_interactive = (req_slot in (1, "1")) or (prio >= 1 and req_slot not in (0, "0"))
        if is_interactive:
            if 1 in taken:
                return False, f"waiting for Slot 1 on {sv.name}"
            job._assigned_slot = 1
            return True, ""
        if req_slot in (0, "0"):
            if 0 in taken:
                return False, f"waiting for Slot 0 (executive) on {sv.name}"
            job._assigned_slot = 0
            return True, ""
        # Worker branch or unpinned sub-agent: pick any free worker slot (2..sv.slots-1) without stealing Slot 1!
        worker_pool = list(range(2, sv.slots)) if sv.slots >= 3 else [0]
        # Prefer requested slot if it's in worker_pool and free (keeps branch KV cache warm!)
        if req_slot not in (None, "") and int(req_slot) in worker_pool and int(req_slot) not in taken:
            job._assigned_slot = int(req_slot)
            return True, ""
        free_w = next((sl for sl in worker_pool if sl not in taken), None)
        if free_w is not None:
            job._assigned_slot = free_w
            return True, ""
        return False, f"waiting for a free worker slot (2+) on {sv.name} (Slot 1 reserved for interactive)"

    def on_job_end(self, job):
        sv = job.service
        if isinstance(sv, MainServer) and sv.active == 0 and sv.slots == 1: sv.autosave = jobs.spawn(_autosave_after_idle(sv, sv.session))

    # --- Running ---

    async def run(self, job, sv):
        if job.capability == "warm":
            if job.body.get("messages"):
                w = copy.copy(job)
                w.capability, w.body = "chat", {**job.body, "stream": True, "options": {**(job.body.get("options") or {}), "num_predict": 1}}
                try:
                    bad = [ev["message"] for ev in [e async for e in self._main_stream(w, sv)] if ev.get("type") == "error"]
                    yield {"type": "result", "data": {"read_ahead": not bad, **({"why": bad[0]} if bad else {})}}
                except HTTPException as e: yield {"type": "result", "data": {"read_ahead": False, "why": str(e.detail)}}
            yield {"type": "done", "reason": "stop"}
            return
        if job.capability == "embed":
            yield {"type": "result", "data": await self._embed(job, sv)}
        elif job.capability == "decide":
            yield {"type": "result", "data": await self._decide(job, sv)}
        else:
            async for ev in self._main_stream(job, sv): yield ev
        if job.capability in ("embed", "decide"): yield {"type": "done", "reason": "stop"}

    async def _embed(self, job, sv) -> dict:
        texts = job.body["input"] if isinstance(job.body.get("input"), list) else [job.body.get("input") or job.body.get("prompt") or ""]
        r = await sv.client().post("/v1/embeddings", json={"input": texts, "model": sv.sig})
        if r.status_code != 200: raise HTTPException(status_code=r.status_code, detail=r.text)
        d = r.json()
        return {"model": job.model, "embeddings": [e["embedding"] for e in sorted(d["data"], key=lambda e: e["index"])], "prompt_eval_count": (d.get("usage") or {}).get("prompt_tokens")}

    async def _decide(self, job, sv) -> dict:
        """System One decision call: uses native single-pass POST /v1/systemone (llama.cpp PR #29818: Kev-4B, Kev-9B, OpenJev) first, falling back to grammar-constrained /v1/chat/completions for standard chat models."""
        b, t0 = job.body, time.time()
        raw_choices = b.get("choices") or b.get("criteria") or []
        criteria = {str(k): (str(v) if v is not None else None) for k, v in raw_choices.items()} if isinstance(raw_choices, dict) else {str(c): (str((b.get("criteria") or {}).get(c)) if isinstance(b.get("criteria"), dict) and (b.get("criteria") or {}).get(c) else None) for c in raw_choices}
        choices = list(criteria.keys())
        if not choices: raise HTTPException(status_code=400, detail="decide needs choices")
        state = b.get("state") if b.get("state") is not None else (b.get("messages") or str(b.get("input") or ""))
        instructions = str(b.get("instructions") or b.get("system") or "Select the best matching option for the state.")
        if not getattr(sv, "_no_systemone", False):
            try:
                rs = await sv.client().post("/v1/systemone", json={"state": state, "questions": {"q": {"type": "choice", "instructions": instructions, "criteria": criteria}}})
                if rs.status_code == 200:
                    ans = ((rs.json().get("answers") or {}).get("q") or {})
                    if (ch := ans.get("choice")):
                        return {"choice": str(ch), "probabilities": ans.get("probabilities"), "confidence": ans.get("confidence"), "ms": round((time.time() - t0) * 1000), "model": job.model, "mode": "systemone"}
                elif rs.status_code in (404, 405, 501):
                    sv._no_systemone = True
            except Exception:
                pass
        msgs = b.get("messages") or [*([{"role": "system", "content": instructions}] if instructions else []), {"role": "user", "content": str(b.get("input") or state)}]
        r = await sv.client().post("/v1/chat/completions", json={"messages": oai.coalesce(msgs), "stream": False, "cache_prompt": True, "id_slot": 0, "temperature": 0, "n_predict": int(b.get("max_tokens", 12)), "reasoning_budget": 0, "grammar": "root ::= " + " | ".join(json.dumps(c) for c in choices)})
        if r.status_code != 200: raise HTTPException(status_code=r.status_code, detail=r.text)
        return {"choice": ((r.json().get("choices") or [{}])[0].get("message", {}).get("content") or "").strip(), "ms": round((time.time() - t0) * 1000), "model": job.model, "mode": "grammar"}

    async def _main_stream(self, job, sv):
        body, name = job.body, job.model
        session = extract_session(body)
        sv.session = session
        if sv.autosave and not sv.autosave.done(): sv.autosave.cancel()
        req_slot = opt(body, "id_slot")
        assigned = getattr(job, "_assigned_slot", None)
        if assigned is not None and 0 <= int(assigned) < max(1, sv.slots):
            pinned_slot = int(assigned)
        else:
            pinned_slot = max(0, min(int(req_slot), max(0, sv.slots - 1))) if (req_slot not in (None, "") and int(req_slot) >= 0) else None
        is_interactive = (pinned_slot == 1) or (int(getattr(job, "priority", 0) or 0) >= 1)
        turns = not is_interactive and sv.live_stream and sv.slots > 1 and pinned_slot is not None and job.capability == "chat" and settings.get("llama.read_aside", True) and not any(m.get("images") or isinstance(m.get("content"), list) for m in body.get("messages") or [])
        if not is_interactive and not turns and sv._inter_active > 0:
            # Yield briefly so a live Slot 1 interactive reply finishes without prefill starvation!
            try: await asyncio.wait_for(sv._inter_idle.wait(), timeout=12.0)
            except asyncio.TimeoutError: pass
        if is_interactive:
            sv._inter_active += 1
            sv._inter_idle.clear()
            sv._inter_busy.set()
        clone_from = opt(body, "kv_clone_from")
        sv.asked_at[pinned_slot] = time.time()
        before = sv.slot_toks.get(pinned_slot) if turns else sv.slot_toks.pop(pinned_slot, None)
        if pinned_slot is not None and clone_from not in (None, "", -1, "-1") and int(clone_from) != pinned_slot and sv.slots > 1:
            try: await clone_slot(sv, int(clone_from), pinned_slot)
            except Exception as e: print(f"[KV] branch clone {clone_from}->{pinned_slot} skipped: {e}", flush=True)
        think_off = "think" in body and (body["think"] is False or str(body["think"]).strip().lower() in ("false", "off", "none", "0", ""))
        req_rb = opt(body, "reasoning_budget")
        rb_extra = {"reasoning_budget": 0} if think_off else ({"reasoning_budget": int(req_rb), "reasoning_budget_tokens": int(req_rb)} if req_rb not in (None, "") else {})   # the second name is the one current llama-server reads
        extra, seen = {"cache_prompt": bool(opt(body, "cache_prompt", True)), "timings_per_token": True, **({"id_slot": pinned_slot} if pinned_slot is not None else {}), **rb_extra, **sv.plan.get("payload", {})}, _watch(job, sv, pinned_slot)
        gb, ram = sv.plan.get("est", {}).get("gpu_gb", 0), sv.plan.get("est", {}).get("ram_gb", 0)
        features = sv.plan.get("features", {})
        stall = features.get("stall_s") or (INFER_TIMEOUT_S if body.get("stream") is False else None)
        optim.mark(sv.plan.get("model"), "pending", gb)
        try:
            if turns:
                async for _ev_out in self._read_aside(job, sv, {**body, "reasoning_effort": effort_for(sv.model, body.get("reasoning_effort")) or (_off_effort(sv.model) if think_off else None)}, rb_extra, pinned_slot): yield _ev_out
            async for _ev_out in self._main_stream_inner(job, sv, body, name, session, pinned_slot, extra, seen, gb, ram, stall, think_off):
                yield _ev_out
        finally:
            if is_interactive:
                if sv.live_stream and sv.alive(): jobs.spawn(self._remember(job, sv, body, rb_extra, pinned_slot, before))
                sv._inter_active = max(0, sv._inter_active - 1)
                if sv._inter_active == 0:
                    sv._inter_busy.clear()
                    sv._inter_idle.set()

    async def _remember(self, job, sv, body: dict, extra: dict, slot: int, before: list):
        """Notes which tokens the live conversation's slot holds once it has answered, so a branch cloned from it knows how much of its own prompt is there already. Of a request that found much less than the slot had held (before), it keeps the reason."""
        sv.slot_meta[str(slot)].pop("miss", None)
        if any(m.get("images") or isinstance(m.get("content"), list) for m in body.get("messages") or []): return
        try:
            now = await _prompt_tokens(sv, {**body, "reasoning_effort": effort_for(sv.model, body.get("reasoning_effort")) or _off_effort(sv.model)}, extra)
            said = job.record.get("full") or {}
            sv.slot_toks[slot] = now + (await _tokens_of(sv, said["content"], start=False) if said.get("content") and not said.get("reasoning") else [])   # hidden reasoning is not part of the next prompt: what came after it has to be read again
            sv.slot_meta[str(slot)]["miss"] = await _why_missed(sv, before, now, int(sv.slot_meta[str(slot)].get("cache_n") or 0))
        except (httpx.HTTPError, KeyError, ValueError): sv.slot_toks.pop(slot, None)   # only known less: the branch then takes the slot's length as its guide

    async def _read_aside(self, job, sv, body: dict, extra: dict, slot: int):
        """Reads a branch's prompt into its slot ahead of the request, stepping aside when the live conversation (Slot 1) has something to answer: every word of an answer waits for a whole batch of whatever is read beside it. The reading goes on where it was as soon as the answer is done, and during a very long one a little every llama.read_wait_s seconds.
        Only a head start: whatever goes wrong here, the request then reads its prompt itself."""
        at, more, never = 0, 0, asyncio.Event()   # more: what the slot may hold beyond "at": the batch the server was in when a reading was dropped
        try:
            toks = await _prompt_tokens(sv, body, extra)
            job.record["prompt_est"], end = len(toks), len(toks) - 64   # the last tokens are left for the request itself
            if len(toks) >= _slot_ctx_cap(sv): return   # it cannot fit: the request is told so at once, instead of after reading a whole window
            at = _held_of(sv, slot, toks)
            sv.slot_toks[slot] = toks
            say = lambda phase: {"type": "progress", "phase": phase, "detail": f"{at} of {len(toks)} tokens read"}
            while at < end:
                waited, most = time.time(), float(settings.get("llama.read_wait_s", 60.0))
                while sv._inter_active > 0 and time.time() - waited < most:
                    yield say("waiting for the live reply")
                    try: await asyncio.wait_for(sv._inter_idle.wait(), timeout=min(5.0, most))
                    except asyncio.TimeoutError: pass
                beside, was = sv._inter_active > 0, at
                async with sv._step if beside else contextlib.nullcontext():
                    async for n in _reading(sv, slot, toks[:min(end, at + more + 512)] if beside else toks[:end], never if beside else sv._inter_busy):
                        at = max(at, n)
                        sv.slot_meta[str(slot)] = {**(sv.slot_meta.get(str(slot)) or {}), "n_tokens": at, "updated": round(time.time(), 1)}
                        yield say("prefilling")
                more = 0 if beside else int((sv.plan.get("params") or {}).get("batch_size") or 1024)   # a prompt shorter than what is held would send a hybrid model back to an earlier state
                if at == was and not sv._inter_active: return   # a server that does not say how far it is has read it all
        except (httpx.HTTPError, KeyError, ValueError) as e: print(f"[LLAMA] {job.model}: reading ahead stopped at {at} tokens ({type(e).__name__}: {e}); the request reads the rest itself", flush=True)

    async def _main_stream_inner(self, job, sv, body, name, session, pinned_slot, extra, seen, gb, ram, stall, think_off):
        for attempt in range(7):
            got = False
            try:
                if pinned_slot is not None:
                    sv.slot_meta[str(pinned_slot)] = {**(sv.slot_meta.get(str(pinned_slot)) or {}), "state": "reading", "n_ctx": _slot_ctx_cap(sv), "updated": round(time.time(), 1)}
                sent = effort_for(sv.model, body.get("reasoning_effort")) or (_off_effort(sv.model) if think_off else None)
                spec = {**CHAT, "stop_repeats": int(settings.get("llama.stop_repeats", 600) or 0), **({"think": None, "effort_field": None} if facts(name).get("kwargs") is False else {})}
                req_extra = {**extra, **({"reasoning_effort": sent} if (think_off and sent) else {}), **_reply_most(sv, body)}
                gen = oai.chat_events(sv.client(), {**body, "reasoning_effort": sent}, spec, req_extra, stall, on_raw=seen) if job.capability in ("chat", "vision") else _generate_events(sv, body, req_extra, stall, seen)
                est_prompt_tok = max(64, len(json.dumps(body.get("messages") or body.get("prompt") or "", default=str)) // 4)
                job.record["prompt_est"] = est_prompt_tok
                est_prefill_s = est_prompt_tok / 60.0   # conservative floor for active pace check
                check_after_s = max(25.0, min(2.0 * max(15.0, est_prefill_s), est_prefill_s + 60.0))
                hard_prefill_cap_s = max(360.0, est_prefill_s * 6.0)
                ait = gen.__aiter__()
                quiet_started = time.time()
                last_prefill_n, last_prefill_move = -1, time.time()
                last_slot_sig, stuck_checks, idle_checks, suppressed_think = None, 0, 0, 0
                next_task = asyncio.create_task(ait.__anext__())
                try:
                    while True:
                        wait_slice = 15.0
                        done_set, _ = await asyncio.wait({next_task}, timeout=wait_slice)
                        if not done_set:
                            # CRITICAL: asyncio.wait() does NOT cancel next_task, so the HTTP stream to llama-server stays 100% intact!
                            quiet_s = time.time() - quiet_started
                            if quiet_s < check_after_s:
                                yield {"type": "progress", "phase": "working", "quiet_s": round(quiet_s, 1)}
                                continue
                            probe = await _probe_slot_liveness(sv, pinned_slot)
                            if probe["dead"]:
                                raise asyncio.TimeoutError(f"llama-server unresponsive during active check ({probe['why']})")
                            if probe["processing"]:
                                idle_checks = 0
                                if not got:
                                    pn = int(probe.get("prefill_n") or 0)
                                    if pn > last_prefill_n:
                                        last_prefill_n, last_prefill_move = pn, time.time()
                                    prefill_stalled_s = time.time() - last_prefill_move
                                    # Only abort a prefill if BOTH hard cap exceeded AND zero prompt-token progress for >=90s!
                                    if quiet_s > hard_prefill_cap_s and prefill_stalled_s >= 90.0:
                                        raise asyncio.TimeoutError(f"slot {pinned_slot} prefill stalled ({prefill_stalled_s:.0f}s with no prompt progress after {quiet_s:.0f}s; {probe['detail']})")
                                    yield {"type": "progress", "phase": "prefilling", "quiet_s": round(quiet_s, 1), "detail": probe["detail"]}
                                    continue
                                cur_sig = probe["sig"]
                                if last_slot_sig is not None and cur_sig == last_slot_sig:
                                    stuck_checks += 1
                                else:
                                    stuck_checks = 0
                                last_slot_sig = cur_sig
                                if stuck_checks >= 3:
                                    raise asyncio.TimeoutError(f"llama-server decode froze on slot {pinned_slot if pinned_slot is not None else 'any'} (0 progress across 3 checks after {quiet_s:.0f}s)")
                                yield {"type": "progress", "phase": "decoding", "quiet_s": round(quiet_s, 1), "detail": probe["detail"]}
                                continue
                            # Server is up, stream open, yet NO slot is processing (orphaned / deadlocked request)
                            idle_checks += 1
                            if idle_checks >= 3:
                                raise asyncio.TimeoutError(f"llama-server reports all slots idle while request waited {quiet_s:.0f}s (orphaned request)")
                            yield {"type": "progress", "phase": "checking_slot", "quiet_s": round(quiet_s, 1), "detail": probe["detail"]}
                            continue
                        try:
                            ev = next_task.result()
                        except StopAsyncIteration:
                            next_task = None
                            break
                        next_task = asyncio.create_task(ait.__anext__())
                        quiet_started = time.time()
                        stuck_checks, idle_checks = 0, 0
                        check_after_s = 25.0
                        if ev["type"] in ("text", "tool_calls"):
                            if not got and pinned_slot is not None:
                                sv.slot_meta[str(pinned_slot)] = {**(sv.slot_meta.get(str(pinned_slot)) or {}), "state": "writing", "updated": round(time.time(), 1)}
                            got = True
                        if ev["type"] == "usage":
                            _log_stats(job.capability, name, ev)
                            if pinned_slot is not None:
                                sm_u = sv.slot_meta.setdefault(str(pinned_slot), {})
                                p_n, p_ms = int(ev.get("prompt_n") or 0), float(ev.get("prompt_ms") or 0.0)
                                g_n, g_ms = int(ev.get("gen_n") or 0), float(ev.get("gen_ms") or 0.0)
                                c_n = int(ev.get("cache_n") or 0)
                                per_u = _slot_ctx_cap(sv)
                                sm_u.update(
                                    cache_n=c_n, prompt_n=p_n, gen_n=g_n, n_ctx=per_u,
                                    n_tokens=(c_n + p_n + g_n) or int((job.record.get("ctx") or {}).get("used") or sm_u.get("n_tokens") or 0),
                                    **({"read_tps": round(p_n / (p_ms / 1000.0), 1)} if p_n and p_ms > 0 else {}),
                                    **({"write_tps": round(float(ev["tps"]), 1)} if ev.get("tps") else ({"write_tps": round(g_n / (g_ms / 1000.0), 1)} if g_n and g_ms > 0 else {})),
                                    updated=round(time.time(), 1),
                                )
                        if ev["type"] == "done":
                            job.record["full"], job.record["calls"] = ev.pop("_full", None), ev.pop("_calls", None)
                        if think_off and ev.get("type") == "thinking":
                            suppressed_think += 1
                            job.record["progress"] = {"stage": f"brief hidden reasoning ({suppressed_think} tok)", "suppressed_think": suppressed_think}
                            if suppressed_think == 1:
                                print(f"[LLAMA] NOTE {name}: model emitted reasoning_content at think=False (effort={sent!r}, rb={req_extra.get('reasoning_budget')}) - keeping hidden from visible text", flush=True)
                            # NEVER convert hidden thinking into visible text (leaks mid-sentence scratchpad into chat/TTS!).
                            # Emit lightweight progress heartbeats so Asio shows live activity until clean content arrives.
                            if suppressed_think == 1 or suppressed_think % 12 == 0:
                                yield {"type": "progress", "phase": "thinking_hidden", "tokens": suppressed_think}
                            continue
                        if ev["type"] == "thinking": got = True
                        yield ev
                finally:
                    if next_task is not None and not next_task.done():
                        next_task.cancel()
                        try: await next_task
                        except (asyncio.CancelledError, StopAsyncIteration, Exception): pass
                optim.mark(sv.plan.get("model"), "ok" if sv.alive() else "clear", gb, ram_gb=ram)
                if pinned_slot is not None and sv.alive():
                    sm = sv.slot_meta.setdefault(str(pinned_slot), {})
                    sm.update(valid=True, state="idle", n_ctx=_slot_ctx_cap(sv), updated=round(time.time(), 1), n_tokens=int((job.record.get("ctx") or {}).get("used") or sm.get("n_tokens") or 0))
                    if (ssig := opt(body, "stream_sig")):
                        sm["sig"] = str(ssig)
                return
            except HTTPException as e:
                if not got and e.status_code == 503 and "loading model" in str(e.detail).lower() and attempt < 6:
                    print(f"[LLAMA] {name}: llama-server returned 503 Loading model (attempt {attempt + 1}/6) - waiting 2.5s and retrying", flush=True)
                    await asyncio.sleep(2.5)
                    continue
                ok = refused_effort(e.detail)
                if not got and attempt < 3 and ok is not None:
                    learn(name, efforts=ok)
                    print(f"[LLAMA] {name}: chat template refused reasoning_effort {sent!r} -> learned {ok}, retrying", flush=True)
                    continue
                if not got and attempt < 2 and e.status_code == 400 and sent and "reasoning_effort" in str(e.detail).lower():
                    learn(name, efforts=[], kwargs=False)
                    print(f"[LLAMA] {name}: chat template rejected reasoning_effort {sent!r} without listing levels -> disabling effort kwarg and retrying", flush=True)
                    continue
                optim.mark(sv.plan.get("model"), "clear", gb, ram_gb=ram)
                if pinned_slot is not None:
                    sv.slot_meta[str(pinned_slot)] = {**(sv.slot_meta.get(str(pinned_slot)) or {}), "state": "idle", "updated": round(time.time(), 1)}
                raise
            except asyncio.TimeoutError as te:
                why_w = str(te) or f"no output in {stall}s"
                optim.mark(sv.plan.get("model"), "clear", gb, ram_gb=ram)
                # Surgical containment: if OTHER slots are actively running and llama-server still answers /health,
                # cancel ONLY this request instead of killing the entire server and wiping out Stream 1 & sibling tasks!
                server_alive = False
                if sv.alive() and sv.active > 1:
                    try:
                        rh = await sv.client().get("/health", timeout=4.0)
                        server_alive = (rh.status_code == 200)
                    except Exception:
                        server_alive = False
                if server_alive:
                    print(f"[LLAMA] watchdog cancelled slot {pinned_slot} only ({why_w}); keeping llama-server up for {sv.active - 1} other active slot(s)", flush=True)
                    raise HTTPException(status_code=504, detail=f"Request on slot {pinned_slot} timed out ({why_w}); other active slots preserved")
                await sv.kill(f"active watchdog: {why_w}")
                raise HTTPException(status_code=503, detail=f"Active pace watchdog restarted unresponsive llama-server ({why_w}); ready to retry")
            except httpx.TransportError as e:
                await asyncio.sleep(1.5)
                dead = not sv.alive()
                if dead and sv.status == "up": sv.note_exit(name, gb)
                optim.mark(sv.plan.get("model"), "clear", gb, ram_gb=ram)
                print(f"""[LLAMA] llama-server dropped a request ({type(e).__name__}){f" - exited with code {sv.proc.returncode}" if dead else ""}""", flush=True)
                if got or attempt == 2: raise HTTPException(status_code=503, detail=f"""llama-server dropped the request ({type(e).__name__}){f" - it exited with code {sv.proc.returncode}, see /api/optimizer/last_crash" if dead else ""}; retry""")
                print(f"[OPT] llama-server died before the first token (attempt {attempt + 1}) - replanning and retrying", flush=True)
                await sv.load(require_model(name), body, session)
                optim.mark(sv.plan.get("model"), "pending", gb)
            except BaseException:
                optim.mark(sv.plan.get("model"), "clear", gb, ram_gb=ram)
                if pinned_slot is not None and hasattr(sv, "slot_meta"):
                    sv.slot_meta[str(pinned_slot)] = {**(sv.slot_meta.get(str(pinned_slot)) or {}), "state": "idle", "valid": False, "reason": "interrupted/error", "updated": round(time.time(), 1)}
                raise

async def _prompt_tokens(sv, body: dict, extra: dict) -> list:
    """The tokens llama-server makes of a chat request, asked of it the way the request itself is sent. Everything that reads a prompt ahead uses this, so it cannot differ from what the request then asks for."""
    p = oai.payload(body, CHAT if facts(sv.model["name"]).get("kwargs") is not False else {**CHAT, "think": None, "effort_field": None}, extra)
    r = await sv.client().post("/apply-template", json={k: v for k, v in p.items() if k in ("messages", "tools", "tool_choice", "chat_template_kwargs", "reasoning_effort", "reasoning_budget", "response_format")})
    r.raise_for_status()
    return await _tokens_of(sv, r.json()["prompt"])

async def _prefix_tokens(sv, msgs: list, think: bool) -> list:
    """What every next message of a conversation starts with: the tokens two requests with different last messages share, each made the way a reply's request is."""
    async def ask(word: str) -> list:
        level = None if think else _off_effort(sv.model)
        try: return await _prompt_tokens(sv, {"messages": [*msgs, {"role": "user", "content": word}], "think": think, **({"reasoning_effort": level} if level else {})}, {} if think else {"reasoning_budget": 0, **({"reasoning_effort": level} if level else {})})
        except httpx.HTTPStatusError as e:
            if (known := refused_effort(e.response.text)) is None: raise
            learn(sv.model["name"], efforts=known)   # the template refuses this level: what a first reply would find out, found out before it
            if _off_effort(sv.model) == level: raise
            return await ask(word)
    one, two = await ask("ALPHA_BOUNDARY_PROBE"), await ask("OMEGA_BOUNDARY_PROBE")
    return one[:_same(one, two)]

def _same(a: list, b: list) -> int: return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

def _held_of(sv, slot: int, toks: list) -> int:
    """How much of a prompt a slot holds already. A piece read ahead must reach past it: a shorter one cuts the rest off, and a hybrid model then has to go back to its last checkpoint or start again."""
    known, held = sv.slot_toks.get(slot), int((sv.slot_meta.get(str(slot)) or {}).get("n_tokens") or 0)
    return held if known is None or _same(known, toks) == len(known) else _same(known, toks)

async def _why_missed(sv, before: list, now: list, reused: int):
    """Why a reply had to read again what its slot had held: {"reused", "held", "at", "why", "was", "is"}, or None when it did not. "was" and "is" are the words around the first token that differs."""
    if not before or reused >= min(len(before), len(now)) - 1024: return None
    n = _same(before, now)
    words = lambda t: sv.client().post("/detokenize", json={"tokens": t[max(0, n - 12):n + 20]})
    if n >= len(before) - 8: out = {"why": "the prompt was the same, but the server no longer had the slot's state at that point"}
    else: out = {"why": f"the prompt changed at token {n}", "was": (await words(before)).json().get("content", ""), "is": (await words(now)).json().get("content", "")}
    print(f"""[KV] {sv.model["name"]}: only {reused} of {len(before)} tokens reused: {json.dumps(out, ensure_ascii=False)}""", flush=True)
    return {"reused": reused, "held": len(before), "at": n, **out}

async def _tokens_of(sv, text: str, start: bool = True) -> list:
    """A prompt's tokens as the chat route makes them: special tokens parsed, and the start token once whether or not the template wrote it."""
    r = await sv.client().post("/tokenize", json={"content": text, "add_special": start, "parse_special": True})
    toks = r.json()["tokens"]
    return toks[1:] if start and len(toks) >= 2 and toks[0] == toks[1] else toks

async def _reading(sv, slot: int, toks: list, halt: asyncio.Event):
    """Has a slot read these tokens, in one request, and gives how many it holds as the server goes. When halt is set the request is dropped: the server ends the batch at hand and keeps what it has read, so asking again goes on from there.
    Never in small pieces: each request costs passes of its own (checkpoints near its end, its turn behind the other slots) whatever its length, so sizing pieces by the time they take makes them smaller and smaller until nothing moves."""
    async with sv.client().stream("POST", "/completion", json={"prompt": toks, "n_predict": 0, "stream": True, "return_progress": True, "id_slot": slot, "cache_prompt": True}) as r:
        if r.status_code != 200: raise ValueError((await r.aread()).decode(errors="replace")[:300])
        lines, stop = r.aiter_lines().__aiter__(), asyncio.ensure_future(halt.wait())
        try:
            while True:
                line = asyncio.ensure_future(lines.__anext__())
                await asyncio.wait({line, stop}, return_when=asyncio.FIRST_COMPLETED)
                if not line.done():
                    line.cancel()
                    await asyncio.wait({line})
                    return
                try: got = line.result()
                except StopAsyncIteration: return
                if not got.startswith("data: {"): continue
                d = json.loads(got[6:])
                if d.get("error"): raise ValueError(str(d["error"])[:300])
                if p := d.get("prompt_progress"): yield int(p["processed"])
                elif d.get("stop"): yield len(toks)
        finally: stop.cancel()

async def _probe_slot_liveness(sv: MainServer, pinned_slot=None) -> dict:
    """Actively probes llama-server GET /slots to distinguish legitimate slow prefill/decode from a wedged or orphaned request."""
    if not sv.alive(): return {"dead": True, "processing": False, "sig": None, "why": "process exited", "detail": "exited"}
    try:
        r = await sv.client().get("/slots", timeout=5.0)
        if r.status_code != 200:
            rh = await sv.client().get("/health", timeout=5.0)
            return {"dead": rh.status_code != 200, "processing": rh.status_code == 200, "sig": None, "why": f"/slots HTTP {r.status_code}", "detail": f"health {rh.status_code}"}
        slots = r.json() if isinstance(r.json(), list) else []
        target = next((s for s in slots if pinned_slot is not None and s.get("id") == pinned_slot), None)
        proc = [s for s in slots if s.get("is_processing") or s.get("state") in (1, 2, "processing")]
        chosen = target if (target and (target.get("is_processing") or target.get("state") in (1, 2, "processing"))) else (proc[0] if proc else target)
        if chosen and (chosen.get("is_processing") or chosen.get("state") in (1, 2, "processing")):
            nt = chosen.get("next_token") or [{}]
            nt0 = nt[0] if isinstance(nt, list) and nt else (nt if isinstance(nt, dict) else {})
            cid_s = chosen.get("id")
            prefill_n = int(chosen.get("n_past") or 0)
            try:
                for ln in reversed(sv.tail(25)):
                    if f"id  {cid_s} " in ln or f"id {cid_s} " in ln:
                        m_pn = re.search(r"prompt processing,\s*n_tokens\s*=\s*(\d+)", ln)
                        if m_pn:
                            prefill_n = max(prefill_n, int(m_pn.group(1)))
                            break
            except Exception:
                pass
            sig = (cid_s, chosen.get("id_task"), chosen.get("n_decoded"), prefill_n, nt0.get("n_decoded"), nt0.get("n_remain"))
            return {"dead": False, "processing": True, "prefill_n": prefill_n, "sig": sig, "why": "", "detail": f"slot {cid_s} active (prefill_n={prefill_n}, sig={sig})"}
        return {"dead": False, "processing": False, "sig": None, "why": "all slots idle", "detail": f"{len(slots)} slot(s), 0 processing"}
    except Exception as e:
        return {"dead": not sv.alive(), "processing": False, "sig": None, "why": f"{type(e).__name__}: {e}", "detail": str(e)}

def _watch(job, sv, slot=None):
    e = sv.plan.get("est") or {}
    per, per_tok = _slot_ctx_cap(sv), float(e.get("kv_gb") or 0) / max(1, int(e.get("ctx") or 0))
    job.record["ctx"] = {"used": 0, "cached": 0, "of": per, "gb": 0.0}
    def seen(line: str):
        if '"timings"' not in line: return
        try: t = json.loads(line[6:]).get("timings") or {}
        except json.JSONDecodeError: return
        c_n, p_n, g_n = int(t.get("cache_n") or 0), int(t.get("prompt_n") or 0), int(t.get("predicted_n") or 0)
        n = c_n + p_n + g_n
        job.record["ctx"] = {"used": n, "cached": c_n, "of": per, "gb": round(n * per_tok, 2)}
        if slot is not None:
            sm = sv.slot_meta.setdefault(str(slot), {})
            r_tps = t.get("prompt_per_second") or ((p_n / (float(t["prompt_ms"]) / 1000.0)) if p_n and float(t.get("prompt_ms") or 0) > 0 else None)
            w_tps = t.get("predicted_per_second") or ((g_n / (float(t["predicted_ms"]) / 1000.0)) if g_n and float(t.get("predicted_ms") or 0) > 0 else None)
            sm.update(
                n_tokens=n, n_ctx=per, cache_n=c_n, prompt_n=p_n, gen_n=g_n,
                state="writing" if g_n > 0 else "reading",
                **({"read_tps": round(float(r_tps), 1)} if r_tps else {}),
                **({"write_tps": round(float(w_tps), 1)} if w_tps else {}),
                updated=round(time.time(), 1),
            )
    return seen

async def _generate_events(sv, body: dict, extra: dict, stall, on_raw=None):
    t0, chunks, timings, parser = time.time(), 0, {}, oai.StreamThinkParser()
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    t = CHAT["options"]
    full = ""
    async for line in oai.lines(sv.client(), "/completion", {"prompt": body.get("prompt", ""), "stream": True, **{t[k]: v for k, v in o.items() if k in t and v is not None}, **extra}, stall):
        if on_raw: on_raw(line)
        if not line.startswith("data: "): continue
        try: d = json.loads(line[6:].strip())
        except json.JSONDecodeError: continue
        timings, full = d.get("timings") or timings, full + d.get("content", "")
        r, c = parser.process(d.get("content", ""))
        if r: yield {"type": "thinking", "text": r}
        if c:
            chunks += 1
            yield {"type": "text", "text": c}
    r, c = parser.flush()
    if r: yield {"type": "thinking", "text": r}
    if c: yield {"type": "text", "text": c}
    yield oai.usage_event(timings, {}, time.time() - t0, chunks)
    yield {"type": "done", "reason": "stop", "_full": {"content": full, "reasoning": ""}, "_calls": []}

def _log_stats(kind: str, name: str, u: dict):
    pn, pms, gn, gms = u.get("prompt_n"), u.get("prompt_ms"), u.get("gen_n"), u.get("gen_ms")
    rd = f"""read {pn} ({pn / pms * 1000:.2f} t/s) cached {u.get("cache_n", 0)}""" if pn and pms else "read n/a"
    print(f"""[STATS] {kind}: {rd} | {f"write {gn} ({gn / gms * 1000:.2f} t/s)" if gn and gms else f"write ~{gn} chunks"}""", flush=True)
    if gn and gms: SPEED.update(model=name, ms=gms / gn)
    if u.get("draft_n") is not None:
        ok = u.get("draft_ok") or 0
        try:
            with open(trajectory_log(), "a") as f: f.write(json.dumps({"t": _now(), "model": name, "draft_n": u["draft_n"], "draft_accept": ok, "accept_rate": round(ok / u["draft_n"] * 100, 2) if u["draft_n"] else 0.0, "eval_count": gn}) + "\n")
        except OSError as e: print(f"[DRAFT TELEMETRY] Write error: {e}", flush=True)

# --- Routes ---

def _main() -> MainServer: return A["adapter"].main

@router.post("/api/cache/save", scope="infer")
async def cache_save(request):
    body, sv = await json_body(request), _main()
    if body.get("filename"): return (await sv.client().post("/slots/0", params={"action": "save"}, json={"filename": os.path.basename(body["filename"])})).json()
    return await ring_save(sv, extract_session(body))

@router.post("/api/cache/restore", scope="infer")
async def cache_restore(request):
    body = await json_body(request)
    sv = _server_for_model(str(body.get("model") or ""))
    sl = int(body.get("slot") or 0)
    res = await (ring_restore(sv, extract_session(body), slot=sl, filename=body["filename"]) if body.get("filename") else ring_restore(sv, extract_session(body), slot=sl))
    if res.get("restored"):
        sv.slot_meta[str(sl)] = {"valid": True, "sig": str(body.get("stream_sig") or ""), "file": res.get("file", ""), "n_tokens": res["n_tokens"], "updated": round(time.time(), 1)}
    return res

@router.post("/api/cache/invalidate", scope="infer")
async def cache_invalidate(request):
    """Portal notifies Magpie that a slot's logical KV state is stale (message deleted/edited, settings changed)."""
    body = await json_body(request)
    sv = _server_for_model(str(body.get("model") or ""))
    sl = str(int(body.get("slot") if body.get("slot") is not None else 1))
    sv.slot_meta[sl] = {**(sv.slot_meta.get(sl) or {}), "valid": False, "sig": "", "reason": str(body.get("reason") or "invalidated"), "updated": round(time.time(), 1)}
    return {"ok": True, "slot": int(sl), "slot_meta": sv.slot_meta[sl]}

@router.post("/api/cache/mark_sig", scope="infer")
async def cache_mark_sig(request):
    """Records the canonical post-turn stream fingerprint on a slot so Magpie and Portal share exact KV truth."""
    body = await json_body(request)
    sv = _server_for_model(str(body.get("model") or ""))
    sl = str(int(body.get("slot") if body.get("slot") is not None else 1))
    if not (sv.model and sv.ready()):
        return {"ok": False, "reason": "server not ready"}
    cur = sv.slot_meta.get(sl) or {}
    sv.slot_meta[sl] = {**cur, "valid": True, "sig": str(body.get("sig") or ""), **({"n_tokens": int(body["n_tokens"])} if body.get("n_tokens") is not None else {}), "updated": round(time.time(), 1)}
    return {"ok": True, "slot": int(sl), "slot_meta": sv.slot_meta[sl]}

@router.post("/api/cache/clone", scope="infer")
async def cache_clone(request):
    body, sv = await json_body(request), _main()
    return await clone_slot(sv, int(body.get("from_slot", 0)), int(body.get("to_slot", 2)))

def _server_for_model(name: str = "") -> MainServer:
    a = A["adapter"]
    if name and a:
        m = find_model(name)
        if m and m["path"] in a.mains: return a.mains[m["path"]]
        for sv in a.mains.values():
            if sv.model and sv.ready() and _tag(sv.model["name"]) == _tag(name): return sv
    if a:
        if a.main.model and a.main.ready(): return a.main
        for sv in a.mains.values():
            if sv.model and sv.ready(): return sv
    return _main()

CORE_BUILDS: dict = {}   # file -> {"task", "t0", "read", "of"}: context files being built, or built since this node started

@router.get("/api/cache/core_state")
async def cache_core_state(request):
    """How far a context file's build is (?file=): {"state": "running" | "done" | "none", "seconds", "read", "of", "result", "error"}."""
    if not (b := CORE_BUILDS.get(request.query_params.get("file", ""))): return {"state": "none"}
    out = {"state": "done" if b["task"].done() else "running", "seconds": round((b.get("t1") or time.time()) - b["t0"], 1), "read": b["read"], "of": b["of"]}
    if not b["task"].done(): return out
    return {**out, "error": str(getattr(e, "detail", "") or f"{type(e).__name__}: {e}")} if (e := b["task"].exception()) else {**out, "result": b["task"].result()}

@router.post("/api/cache/core_finalize", scope="infer")
async def cache_core_finalize(request):
    """Reads a core or per-stream prefix into the target slot (default Slot 1) and keeps it as a context file. {"background": true} answers at once and the build goes on here (GET /api/cache/core_state?file= says how far it is): a small machine takes longer to read a long prefix than a request may stay open. A file already being built is not started twice. {"yield": true} gives way to a live answer on this server (nothing is saved then)."""
    body = await json_body(request)
    if not body.get("background"): return await _core_finalize(body, {"read": 0, "of": 0})
    sv = _server_for_model(str(body.get("model") or ""))
    fn = os.path.basename(str(body.get("filename") or f"""core__{sv.model["name"] if sv.model else ""}.bin"""))
    if not ((b := CORE_BUILDS.get(fn)) and not b["task"].done()):
        CORE_BUILDS[fn] = b = {"t0": time.time(), "read": 0, "of": 0}
        b["task"] = jobs.spawn(_core_finalize({**body, "filename": fn}, b))
        b["task"].add_done_callback(lambda t: b.update(t1=time.time()))
    return {"started": True, "file": fn}

async def _core_finalize(body: dict, seen: dict) -> dict:
    sv = _server_for_model(str(body.get("model") or ""))
    if not (sv.model and sv.ready()): raise HTTPException(status_code=409, detail=f"""no model loaded on llama to finalize core KV (requested: {body.get("model") or "default"})""")
    msgs = body.get("messages") or []
    sl = max(0, min(int(body.get("slot") if body.get("slot") is not None else 1), max(0, sv.slots - 1)))
    fn = os.path.basename(str(body.get("filename") or f"""core__{sv.model["name"]}.bin"""))
    jid = f"corekv-{int(time.time() * 1000) % 100000}"
    t_vis = time.time()
    class _CoreKVVis:
        id, capability, adapter, model, session, phase, priority = jid, "core_kv_finalize", A["adapter"], sv.model["name"], "core", "reading", 1
        t0, t_grant, t_first, t_moved, out_n, record, timings, service, task, holds_slot, cancelled = t_vis, t_vis, None, t_vis, 0, {}, {}, sv, None, False, False
        def public(self) -> dict:
            now = time.time()
            return {"id": self.id, "capability": self.capability, "kind": self.capability, "adapter": self.adapter.name, "model": self.model, "session": self.session, "phase": self.phase, "priority": self.priority, "age_s": round(now - self.t0, 1), "wait_s": 0.0, "read_s": round(now - self.t0, 1), "write_s": 0.0, "service": self.service.name if self.service else None, "timings": {}, "progress": None, "out_n": 0, "prompt_est": None, "ctx": None}
    jobs.JOBS[jid] = _CoreKVVis()
    try:
        method_used = "existing_slot"
        if msgs:
            think_flag = bool(body.get("think", False))
            off_e = _off_effort(sv.model) if not think_flag else None
            ctk = {"chat_template_kwargs": {"enable_thinking": think_flag, **({"reasoning_effort": off_e} if off_e else {})}} if facts(sv.model["name"]).get("kwargs") is not False else {}
            sys_only = all(m.get("role") == "system" for m in msgs)
            # What every next message starts with: the tokens two requests with different last messages share, each made the way a reply's request is
            try: toks = await _prefix_tokens(sv, msgs, think_flag)
            except (httpx.HTTPError, KeyError, ValueError) as e:
                toks = []
                print(f"[KV] the exact prefix could not be asked for ({type(e).__name__}: {e}); reading it as a short chat request", flush=True)
            if toks:
                seen["of"], at = len(toks), _held_of(sv, sl, toks)
                late = lambda: sv.asked_at.get(sl, 0) > t_vis or (body.get("yield") and sv._inter_active)   # going on after an answer on this slot would cut off what it read and wrote
                gave_way = {"saved": False, "gave_way": True, "slot": sl, "file": fn, "reason": "a live answer came first; it reads the conversation itself"}
                sv.slot_toks.pop(sl, None)
                while at < len(toks) or not seen["read"]:
                    was = at
                    async for n in _reading(sv, sl, toks, sv._inter_busy):
                        at = max(at, n)
                        seen["read"], sv.slot_toks[sl] = at, toks[:at]
                    if late(): return gave_way
                    if at == was: break
                if late(): return gave_way
                if at >= len(toks):
                    seen["read"], sv.slot_toks[sl] = len(toks), toks
                    saved = await ring_save(sv, "core", slot=sl, filename=fn, expect=len(toks))
                    if saved.get("gave_way"): return {**saved, "slot": sl, "file": fn}
                    if saved.get("saved"):
                        sv.file_toks[fn] = toks
                        topo = {"slots": sv.slots, "kv_pool": "unified" if sv.kv_unified else "split", "kv": sv.meta.get("kv", "")}
                        sv.slot_meta[str(sl)] = {"valid": True, "sig": str(body.get("stream_sig") or ""), "n_tokens": int(saved.get("n_saved") or 0), "file": fn, "updated": round(time.time(), 1)}
                        print(f"""[KV] core_finalize: {fn} saved ({saved.get("n_saved")} tok, method=exact_tokens, {sv.slots} slot(s), {topo["kv_pool"]})""", flush=True)
                        return {**saved, **topo, "method": "exact_tokens", "prefix_tokens": len(toks)}
                    print(f"[KV] exact_tokens n_predict=0 produced empty save ({saved}); falling back", flush=True)
            # Fallback for older builds without /apply-template or n_predict=0 caching
            prefill = list(msgs) + ([{"role": "user", "content": "."}] if sys_only else [])
            r = await sv.client().post("/v1/chat/completions", json={"messages": oai.coalesce(prefill), "max_tokens": 1, "stream": False, "id_slot": sl, "cache_prompt": True, **({"reasoning_budget": 0} if not think_flag else {}), **ctk})
            if r.status_code == 400 and (ok_e := refused_effort(r.text)) is not None:
                learn(sv.model["name"], efforts=ok_e)
                off_e2 = _off_effort(sv.model) if not think_flag else None
                ctk = {"chat_template_kwargs": {"enable_thinking": think_flag, **({"reasoning_effort": off_e2} if off_e2 else {})}} if facts(sv.model["name"]).get("kwargs") is not False else {}
                r = await sv.client().post("/v1/chat/completions", json={"messages": oai.coalesce(prefill), "max_tokens": 1, "stream": False, "id_slot": sl, "cache_prompt": True, **({"reasoning_budget": 0} if not think_flag else {}), **ctk})
            if r.status_code != 200:
                return {"saved": False, "slot": sl, "file": fn, "reason": f"prefill HTTP {r.status_code}: {r.text[:500]}"}
            method_used = "chat_fallback"
        saved = await ring_save(sv, "core", slot=sl, filename=fn)
        topo = {"slots": sv.slots, "kv_pool": "unified" if sv.kv_unified else "split", "kv": sv.meta.get("kv", "")}
        if saved.get("saved"):
            sv.slot_meta[str(sl)] = {"valid": True, "sig": str(body.get("stream_sig") or ""), "n_tokens": int(saved.get("n_saved") or 0), "file": fn, "updated": round(time.time(), 1)}
            print(f"""[KV] core_finalize: {fn} saved ({saved.get("n_saved")} tok, method={method_used}, {sv.slots} slot(s), {topo["kv_pool"]})""", flush=True)
        return {**saved, **topo, "method": method_used}
    finally:
        jobs.JOBS.pop(jid, None)

@router.get("/api/llama/slots")
async def llama_slots_live(request):
    """Live informant endpoint: returns actual llama-server /slots state + service status + GPU used GB so Portal watchdogs never confuse legitimate prefill/loading with a stall."""
    sv = _server_for_model(request.query_params.get("model", ""))
    gpu_gb = round(optim.gpu_used_bytes() / 1e9, 2)
    base = {"service": sv.name, "model": (sv.model or {}).get("name") if sv.model else "", "status": sv.status, "alive": sv.alive(), "ready": sv.ready(), "rss_gb": sv.rss_gb(), "gpu_used_gb": gpu_gb, "slot_meta": sv.slots_now(), "slots": [], "processing": 0}
    if sv.ready():
        try:
            r = await sv.client().get("/slots", timeout=4.0)
            if r.status_code == 200 and isinstance(r.json(), list):
                out_s = []
                for s in r.json():
                    proc = bool(s.get("is_processing") or s.get("state") in (1, 2, "processing"))
                    nt = s.get("next_token") or [{}]
                    nt0 = nt[0] if isinstance(nt, list) and nt else (nt if isinstance(nt, dict) else {})
                    out_s.append({"id": s.get("id"), "processing": proc, "id_task": s.get("id_task"), "n_decoded": s.get("n_decoded") or nt0.get("n_decoded") or 0, "n_past": s.get("n_past") or 0, "n_remain": nt0.get("n_remain")})
                base["slots"] = out_s
                base["processing"] = sum(1 for x in out_s if x["processing"])
        except Exception as e:
            base["slots_error"] = f"{type(e).__name__}: {e}"
    return base

@router.post("/api/cache/check", scope="infer")
async def cache_check(request):
    """Would a request start at once? body: the request itself ({"model", "messages", "think", "options"}) with its last message left out. Asks nothing of the model. {"ok", "why", "held" (tokens the slot holds of it), "of" (tokens it begins with)}: ok only when the running server has the layout the request asks for and its slot holds what it begins with (up to the few tokens that open the next message, which are read with it)."""
    body = await json_body(request)
    m = find_model(str(body.get("model") or ""))
    sv = A["adapter"].mains.get(m["path"]) if m else None
    if not (sv and sv.model and sv.ready()): return {"ok": False, "why": "its model is not loaded", "held": 0, "of": 0}
    if why := sv.misfit(m, body): return {"ok": False, "why": f"its server would be loaded again ({why})", "held": 0, "of": 0}
    slot = int(opt(body, "id_slot") or 0)
    toks = await _prefix_tokens(sv, body.get("messages") or [], bool(body.get("think")))
    if (known := sv.slot_toks.get(slot)) is None: return {"ok": False, "why": f"it is not known what slot {slot} holds", "held": 0, "of": len(toks)}
    n = _same(known, toks)
    return {"ok": len(toks) - n <= 64, "why": "" if len(toks) - n <= 64 else f"{len(toks) - n} of the {len(toks)} tokens a message begins with are not in slot {slot}", "held": n, "of": len(toks)}

@router.get("/api/cache/list")
async def cache_list(request): return {"ring_size": KV_RING_SIZE, "free_gb": round(shutil.disk_usage(cache_dir()).free / 1e9, 1), "entries": ring_entries()}

@router.get("/api/cache/last_restore")
async def last_restore(request): return LAST_RESTORE.pop(request.query_params.get("session", "default"), {"restored": None, "reason": "no restore attempted since the last report"})

@router.delete("/api/cache", scope="infer")
async def cache_purge(request):
    fn = os.path.basename((await json_body(request)).get("file", ""))
    if not (fn.startswith("ring__") and fn.endswith(".bin")): raise HTTPException(status_code=400, detail="not a ring file")
    Path(cache_dir(), fn).unlink(missing_ok=True)
    return {"status": "success"}

@router.get("/api/lora/available")
async def lora_available(request): return {"loras": sorted(f for f in os.listdir(lora_dir()) if f.endswith(".gguf"))}

@router.get("/api/lora/list")
async def lora_list(request):
    sv = _main()
    return (await sv.client().get("/lora-adapters")).json() if sv.ready() else {"adapters": [], "note": "no model loaded"}

@router.post("/api/lora/set", scope="infer")
async def lora_set(request):
    return (await _main().client().post("/lora-adapters", json=(await json_body(request)).get("adapters", []))).json()

@router.get("/api/model/facts")
async def model_facts(request):
    m = require_model(request.query_params.get("model", ""))
    return {"name": m["name"], "size": m["size"], "source": m["source"], "files": [{**settings.where(f), "size": _fsize(f)} for f in m["files"]], **await model_meta(m), "capabilities": _caps(m), "vision": await asyncio.to_thread(vision_facts, m)}

@router.get("/api/model/projector_search")
async def projector_search(request):
    from modules.downloads import module as D
    m, token = require_model(request.query_params.get("model", "")), request.query_params.get("token", "")
    D._allowed(D.hf() + "/")
    me, fields = ident(m["path"]), await asyncio.to_thread(lambda: Reader(m["path"]).fields)
    rec = next(((n, r) for n, r in D._known().items() if str(D._at(r, n)) == m["path"] and D.file_m(r["url"])), None)
    repos, errors, base = [D.file_m(rec[1]["url"]).group(1)] if rec else [], [], _PREC.sub("", Path(re.sub(r"-\d+-of-\d+\.gguf$", ".gguf", m["path"])).stem)
    queries = list(dict.fromkeys([*(r.split("/")[-1] for r in source_repos(fields)), base]))
    async with D._client() as c:
        for q in queries:
            try: repos += [x["id"] for x in (await c.get(D.hf() + "/api/models", params={"search": q, "filter": "gguf", "sort": "downloads", "direction": -1, "limit": 20})).json()]
            except (httpx.HTTPError, ValueError) as e: errors.append(f"search {q}: {type(e).__name__}: {e}")
    repos = list(dict.fromkeys(repos))[:int(settings.get("downloads.search_repos", 6)) + (1 if rec else 0)]
    async def one(r):
        try: return await D.projectors_of(r, "main", token, me)
        except (RuntimeError, httpx.HTTPError) as e: errors.append(f"{r}: {type(e).__name__}: {e}")
        return []
    found = [x for xs in await asyncio.gather(*(one(r) for r in repos)) for x in xs]
    def same(repo: str) -> bool: return re.sub(r"[^a-z0-9]", "", re.sub(r"(?i)[-_]gguf$", "", repo.split("/")[-1]).lower()) != re.sub(r"[^a-z0-9]", "", base.lower())
    folder, loc = os.path.relpath(os.path.dirname(m["path"]), str(settings.location("text_models"))), "text_models"
    for x in found: x["save_as"] = D.save_as("" if folder == "." else folder, loc, m["path"], x["url"], x["size"])
    return {"model": m["name"], "width": me["width"], "searched": queries, "repos": repos, "candidates": sorted(found, key=lambda x: (x["fits"] is not True, x["fits"] is False, same(x["repo"]), repos.index(x["repo"]))), "errors": errors}

@router.get("/api/optimizer/sysinfo")
async def optimizer_sysinfo(request): return optim.info(bool(request.query_params.get("refresh")))

@router.post("/api/optimizer/plan", scope="read")
async def optimizer_plan(request):
    body = await json_body(request)
    m = require_model(body.get("model", ""))
    return _main().budget_plan(m, await model_meta(m), body)[1]

@router.get("/api/optimizer/experiments")
async def optimizer_experiments(request): return optim.experiments_status()

@router.post("/api/optimizer/refresh")
async def optimizer_refresh(request):
    await asyncio.to_thread(optim.info, True)
    probe = await asyncio.to_thread(optim.probe_gpu_heap, server_bin())
    return {**optim.info(), "gpu_probe": probe}

@router.route("/api/optimizer/forget", ("GET", "POST"))
async def optimizer_forget(request):
    optim.forget(request.query_params.get("model", ""))
    return {"status": "success", "cleared": request.query_params.get("model") or "all"}

@router.post("/api/optimizer/reset")
async def optimizer_reset(request):
    """Forgets everything this machine worked out about its models and starts their programs afresh: planner limits, chat template facts, the last crash, fits kept in memory and saved context files. Models, settings, keys, knowledge and the launch log stay. {"confirm": true}; running requests on the model servers are ended."""
    if not (await json_body(request)).get("confirm"): raise HTTPException(status_code=400, detail="forgets what was learned here and restarts the model programs - send confirm=true")
    stopped = []
    for sv in [x for x in services.running() if x.owner == "llama"]:
        await sv.stop("cleared by a manager")
        budget.release(sv.name)
        sv.stream_at = 0.0
        stopped.append(sv.name)
    optim.forget("")
    for d in (_FACTS, LAST_CRASH, LAST_RESTORE, SPEED, FIT_SEEN, AUTO, AUTO_WHY, CORE_BUILDS): d.clear()
    for f in (_facts_file(), _crash_file()): f.unlink(missing_ok=True)
    kept = [f for f in Path(cache_dir()).glob("*.bin") if f.name.startswith(("ring__", "core__", "stream__", "branch_clone_", "tmp__"))]
    for f in kept: f.unlink()
    journal.event("llama.reset", stopped=stopped, files=len(kept))
    jobs.kick()
    return {"reset": True, "stopped": stopped, "context_files_removed": len(kept)}

@router.route("/api/optimizer/clear_ring", ("GET", "POST"))
async def optimizer_clear_ring(request):
    n = 0
    for e in ring_entries(): Path(cache_dir(), e["file"]).unlink(missing_ok=True); n += 1
    return {"status": "success", "removed": n}

@router.get("/api/optimizer/last_crash")
async def optimizer_last_crash(request): return last_crash() or {"note": "no crash recorded on this node"}

@router.get("/api/optimizer/log")
async def optimizer_log(request): return {"tail": _main().tail(int(request.query_params.get("n", 80)))}

@router.get("/api/optimizer/learned")
async def optimizer_learned(request):
    log = crash_log()
    return {"learned": {k: v for k, v in optim._db().items() if k != "_sig"}, "rules": str(optim.RULES_PATH), "rules_from": "OPTIMIZER_RULES" if os.getenv("OPTIMIZER_RULES") else "shipped with the module", "launch_log": log, "launches": sum(1 for _ in open(log)) if os.path.exists(log) else 0, "last_crash": last_crash()}

@router.post("/api/optimizer/clear_log")
async def optimizer_clear_log(request):
    if not (await json_body(request)).get("confirm"): raise HTTPException(status_code=400, detail="empties the launch log - send confirm=true")
    n = sum(1 for _ in open(crash_log())) if os.path.exists(crash_log()) else 0
    open(crash_log(), "w").close()
    return {"cleared": n}

@router.get("/api/hang_log")
async def hang_log(request): return {"entries": [json.loads(l) for l in open(crash_log()).readlines()[-30:]]} if os.path.exists(crash_log()) else {"entries": []}

# --- Setup ---

def setup(ctx):
    os.environ.update(drivers.state("llama").get("env") or {})
    for d in (local_dir(), lora_dir(), cache_dir()): os.makedirs(d, exist_ok=True)
    A["adapter"] = LlamaAdapter()
    ctx.add_adapter(A["adapter"])
    ctx.add_router(router)
    async def startup():
        await asyncio.to_thread(_binary_features, server_bin())
        await optim.startup([{"name": m["name"], "size": m["size"], "meta": await model_meta(m)} for m in scan_models()], server_bin=server_bin())
    A["adapter"].starting = jobs.spawn(startup())

