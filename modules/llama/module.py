"""modules/llama/module.py - llama.cpp as one adapter: chat (vision through a projector file), completion, embeddings and decision models, each on a llama-server of its own that the node's scheduler starts, stops and accounts for.
The main server is planned per request from the machine and the model (planner.py, optimizer_rules.json) and learns from failures. Its KV state is saved to a ring on disk, its LoRA scales change live. All of its paths under /api/cache, /api/lora and /api/optimizer are kept as they were."""
import os, re, copy, contextlib, glob, json, time, types, shutil, signal, asyncio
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
def server_bin() -> str: return drivers.state("llama")["provides"]["server"]
KV_RING_SIZE, KV_AUTOSAVE_IDLE_S, KV_MIN_FREE_GB = int(os.getenv("KV_RING_SIZE", 3)), int(os.getenv("KV_AUTOSAVE_IDLE_S", 45)), float(os.getenv("KV_MIN_FREE_GB", 20))
INFER_TIMEOUT_S = float(os.getenv("LLAMA_INFER_TIMEOUT_S", 1200))   # a client that does not stream: this long with no output from llama-server means it is wedged
CRASH_LOG_MAX_LINES = 2000
def crash_log() -> str: return str(settings.location("logs") / "llama_launches.jsonl")
def trajectory_log() -> str: return str(settings.location("logs") / "draft_trajectories.jsonl")
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4"}   # llama.h LLAMA_FTYPE ids as recalled; unknown ids show as the number, and bpw (measured) is authoritative either way
LAST_CRASH, LAST_RESTORE, SPEED = {}, {}, {}   # SPEED: {"model", "ms"}: the main model's last milliseconds per generated token
def _crash_file() -> Path: return settings.STATE / "llama_last_crash.json"   # the last crash, kept across restarts of the node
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
def extract_loras(body): return [os.path.basename(str(p)) for p in _names(opt(body, "lora_paths")) if str(p).strip()]   # adapter file names; a list, or one given as text (a JSON list, or one name), empty entries left out
def _lora_file(name: str) -> str: return next((f for f in (name, f"{name}.gguf") if os.path.isfile(os.path.join(lora_dir(), f))), "")   # an adapter named with or without .gguf, as it is on this machine; "" when it is not here
def held_loras(body) -> tuple:
    """(file names this machine holds, names it does not) of the adapters a request asks for: a missing adapter is left out of the load and said, not a failed answer."""
    asked = extract_loras(body)
    return [f for f in map(_lora_file, asked) if f], [n for n in asked if not _lora_file(n)]

def _names(v) -> list:
    """A list of names from what a request carries: a list as is, text as a JSON list when it reads as one, else that one name; nothing or "[]" is none."""
    if isinstance(v, str): return (json.loads(v) if v.strip().startswith("[") else [v]) if v.strip() else []
    return list(v or [])

# --- Models (Ollama store and local GGUF files, one list; reads files only) ---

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
    for f in sorted(glob.glob(os.path.join(local_dir(), "**", "*.gguf"), recursive=True)):
        if _is_projector(f): continue   # a projector is part of a model, not a model of its own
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
    """Real architecture and quantization from the GGUF header - authoritative, unlike a tag name. kv_layers counts only attention layers (hybrid recurrent+attention models have far fewer); params and bpw come from the tensor table, so they are right even when file_type is unknown."""
    r = Reader(path)
    arch = r.fields.get("general.architecture")
    g = lambda k: r.fields.get(f"{arch}.{k}")
    layers, heads, kvh, emb, hd = g("block_count"), g("attention.head_count"), g("attention.head_count_kv"), g("embedding_length"), g("attention.key_length")
    hd = hd or ((emb // (max(heads) if isinstance(heads, list) else heads)) if emb and heads else None)
    ival = g("full_attention_interval")
    kv_layers = sum(1 for x in kvh if x) if isinstance(kvh, list) else (layers // ival if ival and layers else layers)
    kv_sum = (sum(kvh) if isinstance(kvh, list) else kvh * kv_layers) if kvh and layers else None
    n_params = sum(t["n_elements"] for t in r.tensors)
    size = sum(_fsize(f) for f in glob.glob(re.sub(r"-\d+-of-(\d+)\.gguf$", r"-*-of-\1.gguf", path))) or _fsize(path)
    return {"general.architecture": arch, "file_type": FILE_TYPES.get(r.fields.get("general.file_type"), r.fields.get("general.file_type")), "block_count": layers, "kv_layers": kv_layers, "mtp": any(".nextn." in t["name"] for t in r.tensors), "nextn_layers": g("nextn_predict_layers"), "head_count": heads, "head_count_kv": kvh, "embedding_length": emb, "context_length": g("context_length"), "pooling_type": g("pooling_type"), "kv_bytes_per_token_f16": 2 * kv_sum * hd * 2 if kv_sum and hd else None, "params_b": round(n_params / 1e9, 2), "experts": g("expert_count"), "experts_used": g("expert_used_count"), "bpw": round(size * 8 / n_params, 2) if n_params else None}

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")   # the portal's reasoning levels, least to most: every model is sent its own word for the nearest one
_EFFORT_WORDS = (re.compile(r"""reasoning_effort\s*(?:==|!=)\s*["']([\w-]+)["']"""), re.compile(r"""["']([\w-]+)["']\s*(?:==|!=)\s*reasoning_effort"""), re.compile(r"""reasoning_effort\s*\|\s*default\(\s*["']([\w-]+)["']"""), re.compile(r"""set\s+reasoning_effort\s*=\s*["']([\w-]+)["']"""), re.compile(r"""reasoning_effort\s+(?:not\s+)?in\s*[\[(]([^\])]*)"""))

@lru_cache(maxsize=64)
def _template_efforts(path: str, mtime: float) -> tuple:
    """The reasoning levels a model's chat template names (compared with reasoning_effort, or its default), lower-cased, in the order written; () when the template takes no level."""
    t = str(Reader(path).fields.get("tokenizer.chat_template") or "")
    return tuple(dict.fromkeys(w.lower() for rx in _EFFORT_WORDS for m in rx.finditer(t) for w in (re.findall(r"""["']([\w-]+)["']""", m.group(1)) if rx is _EFFORT_WORDS[-1] else [m.group(1)])))

# --- What a model's template really takes (learned from its answers) ---
_FACTS: dict = {}   # model name -> {"efforts": [words its template accepted, as it said when refusing], "kwargs": False when it refuses any chat template value}: real answers correct what was read from the template
_REFUSED = re.compile(r"""Unexpected reasoning effort ([\w-]*)\.?\s*Supported (?:types|values) are ([^"\\\n]*)""")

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
    """The levels a template said it accepts when it refused one (a list, empty when it named none), or None when the error is about something else."""
    if not (m := _REFUSED.search(str(detail))): return None
    return [w for w in (x.strip().lower().replace("(default)", "").strip() for x in re.split(r",|/|\band\b|\bor\b", m.group(2).rstrip(". "))) if re.fullmatch(r"[\w-]+", w)]

def effort_levels(m: dict) -> tuple:
    """The reasoning levels a model takes: as its own answers said (learned), else as read from its chat template."""
    if isinstance(facts(m["name"]).get("efforts"), list): return tuple(facts(m["name"])["efforts"])
    return _template_efforts(m["path"], os.path.getmtime(m["path"])) if str(m.get("path", "")).endswith(".gguf") else ()

def effort_for(m: dict, asked: str):
    """The model's own word for a portal reasoning level: this model's setting first (llama.models.[name].effort: {level: its word}), then the level itself when its template names it, else the template's level nearest on the portal's ladder; None (not sent) when the template takes no level or none of its words can be placed on the ladder."""
    if not asked: return None
    if own := (_own(m).get("effort") or {}).get(asked): return own
    words = effort_levels(m)
    if facts(m["name"]).get("kwargs") is False: return None   # its template refuses chat template values: nothing is sent
    if asked in words or not words or asked == "none": return asked if asked in words else None   # "none" the template does not name: nothing sent (Thinking off stops reasoning)
    ranked = [w for w in words if w in EFFORTS]
    return min(ranked, key=lambda w: abs(EFFORTS.index(w) - EFFORTS.index(asked))) if ranked and asked in EFFORTS else None

def model_meta_sync(m: dict) -> dict:
    try: return gguf_info(m["path"])
    except Exception as e: return {"error": str(e)}

async def model_meta(m: dict) -> dict: return await asyncio.to_thread(model_meta_sync, m)

def _base(name: str) -> str: return _PREC.sub("", re.sub(r"(?i)mmproj[-_.]?|[-_.]?mmproj", "", Path(name).stem)).lower()   # a model or projector file's name without "mmproj" and its precision: what a model and its projector share

@lru_cache(maxsize=512)
def _ident(path: str, mtime: float) -> dict:
    """What a GGUF file's header says about pairing (gguf_lite.pairing), read once per file version (mtime keys the cache)."""
    try: return pairing(Reader(path).fields)
    except (OSError, ValueError, KeyError) as e: return {"arch": None, "named": "", "width": None, "ptype": "", "mrope": False, "deep": False, "vision": False, "audio": False, "inside": False, "error": str(e)}

VISION_ARCHS = ("vl", "gemma3", "llama4", "mistral3", "pixtral", "idefics", "smolvlm", "internvl", "minicpmv", "llava", "glm4v", "moondream")   # text architectures (part of general.architecture) of model families that usually come with a vision projector: a hint only, never a capability

def ident(path: str) -> dict: return _ident(path, os.path.getmtime(path))

def projectors() -> list:
    """Every projector file this node has in its text models folder (gguf_local, any depth), as paths."""
    return sorted(f for f in glob.glob(os.path.join(local_dir(), "**", "*.gguf"), recursive=True) if _is_projector(f))

def _is_projector(f: str) -> bool: return "mmproj" in os.path.basename(f).lower() or ident(f)["arch"] == "clip"   # by name, or by header when a projector's file name does not say so (read once per file version)

def _own(m: dict) -> dict: return settings.get(settings.path("llama", "models", m["name"]), {}) or {}   # this model's own settings (llama.models.[<model>]: mmproj, capabilities)

def _fit(m: dict, p: str): return fits(ident(m["path"]), ident(p))   # gguf_lite.fits: width, deepstack, multi-axis positions
def _why_not(m: dict, p: str) -> str: return why_not(ident(m["path"]), ident(p))

def _family(m: dict, p: str) -> bool:
    """Whether a projector's type names the model's family (qwen3vl_merger for qwen3vl, gemma3 for gemma3); a general type (mlp, ldp, resampler) names none. Orders candidates only: InternVL and others pair with text models of another name."""
    a, f = re.sub(r"[^a-z]", "", str(ident(m["path"])["arch"] or "").lower()), re.sub(r"[^a-z]", "", ident(p)["ptype"].split("_")[0].lower())
    return bool(a and f) and (f in a or a in f)

def _rank(m: dict, p: str) -> tuple:
    """How close a fitting projector is to the model, best first: the model's own folder (a folder of its own, not gguf_local itself), the same name in both headers, the same file name without mmproj and precision, a type naming the model's family, the longest shared start of the file names. Names only order projectors that already fit."""
    me, it, a, b = ident(m["path"]), ident(p), _base(re.sub(r"-\d+-of-\d+\.gguf$", ".gguf", m["path"])), _base(p)
    return (os.path.dirname(p) != os.path.dirname(m["path"]) or os.path.dirname(m["path"]) == local_dir().rstrip("/"), not (me["named"] and me["named"] == it["named"]), not (a and a == b), not _family(m, p), -len(os.path.commonprefix([a, b])), p)

def projector(m: dict) -> tuple:
    """(the vision projector of a model or None, how it was found). Its own setting llama.models.[<model>].mmproj first (a file under gguf_local or a full path; "none": never one), then an Ollama store model's projector layer.
    Otherwise every projector under gguf_local whose width fits the model's (the projector's projection_dim equals the model's embedding_length: the check llama-server makes) is a candidate, whatever the files are called;
    the closest is used (_rank). When the headers do not say a width, projectors that do not say are candidates too, ranked after those that fit. When several fit and nothing but the file names tells them apart, the answer says so."""
    own = str(_own(m).get("mmproj") or "").strip()
    if own.lower() == "none": return None, "its setting says it has none"
    if own: return (p, "its setting") if os.path.exists(p := own if os.path.isabs(own) else os.path.join(local_dir(), own)) else (None, f"its setting names {own}, which is not on this node")
    if m.get("manifest"): return ((p, "the Ollama store's projector layer") if (p := _layer(m["manifest"], "application/vnd.ollama.image.projector")) else (None, "the Ollama store holds no projector for it"))
    w, here = ident(m["path"])["width"], [p for p in projectors() if ident(p)["vision"] or ident(p)["audio"]]
    fits, maybe = sorted((p for p in here if _fit(m, p)), key=lambda p: _rank(m, p)), sorted((p for p in here if _fit(m, p) is None and not all(_rank(m, p)[:3])), key=lambda p: _rank(m, p))   # a projector that does not say its width is only taken with other evidence (its folder, its header's name, its file name), or every model would seem to see
    if not (fits or maybe): return None, f"""no projector here fits it (it takes width {w}): {"; ".join(f"{os.path.relpath(p, local_dir())} {_why_not(m, p)}" for p in here)}""" if here else "there is no projector file on this node (gguf_local)"
    best = (fits or maybe)[0]
    r = _rank(m, best)
    why = "in its own folder" if not r[0] else "the same model in both headers" if not r[1] else "the same file name" if not r[2] else f"""its type ({ident(best)["ptype"]}) is this model's family""" if not r[3] else f"""the closest file name (its type {ident(best)["ptype"] or "is not said"})"""
    sure = f"its width fits ({w})" if fits else "neither header says a width, so it is a guess"
    many = [p for p in (fits or maybe) if _rank(m, p)[:4] == r[:4]]
    return best, f"""{sure}; {why}{f" - one of {len(many)} that fit equally: pick one in Projector to be sure" if len(many) > 1 and r[:3] == (True, True, True) else ""}"""

def _mmproj(m: dict) -> list: return [p] if (p := projector(m)[0]) else []
def _proj_used(m: dict): return (_mmproj(m) or [None])[0] if os.getenv("LLAMA_MMPROJ", "auto") != "off" else None   # the projector llama-server is started with (LLAMA_MMPROJ=off: never one)

def _caps(m: dict) -> list:
    """What a model file can be asked to do: its own setting llama.models.[<model>].capabilities when given; else from its header (an embedding architecture embeds, everything else chats) and a vision projector found for it (sees pictures)."""
    if own := _own(m).get("capabilities"): return list(own)
    meta, embed = model_meta_sync(m), settings.get("llama.embed_archs", [])
    if meta.get("general.architecture") in embed or meta.get("pooling_type"): return ["embed"]
    return ["chat", "generate", "decide", *(["vision"] if _proj_used(m) else [])]

def vision_facts(m: dict) -> dict:
    """Why a model does or does not see pictures, for its info window: the projector used and how it was found, or why none was, with the projectors this node has."""
    p, how, me = *projector(m), ident(m["path"])
    hint = "" if p else "Its file carries its own vision part (the way Ollama's own engine keeps it): llama-server needs a separate projector - Look for its projector (below) finds one that fits, or let an Ollama serve it." if me.get("inside") else f"""Its architecture ({me["arch"]}) usually comes with a vision projector: Look for its projector (below) finds the ones that fit on Hugging Face and fetches one beside it; or put its mmproj GGUF anywhere in gguf_local yourself: it is found by its width, whatever its name.""" if any(x in str(me.get("arch") or "").lower() for x in VISION_ARCHS) else ""
    return {"hint": hint, "projector": settings.where(p) if p else None, "file": os.path.relpath(p, local_dir()) if p and p.startswith(local_dir()) else p, "how": how, "audio": bool(p and ident(p)["audio"]), "width": me["width"], "projectors_here": [{"file": os.path.relpath(x, local_dir()), "who": ident(x)["named"], "width": ident(x)["width"], "fits": _fit(m, x), "vision": ident(x)["vision"], "audio": ident(x)["audio"]} for x in projectors()], "set": {k: v for k, v in _own(m).items() if k in ("mmproj", "capabilities")}, "settings_at": settings.path("llama", "models", m["name"]), "can": ["chat", "generate", "decide", "vision", "embed"]}   # settings_at + ".mmproj" / ".capabilities": what a manager sets (PATCH /settings)

def _held(m: dict) -> dict:
    """Where a model's files are and how they are moved, removed and renamed (core/api.py): "paths" its files; "copy_as" where each goes on another machine (an Ollama store's blob becomes a file of its own in gguf_local, its vision projector beside it: the store's other parts are Ollama's); "unstore" the same moves made on this machine, to leave the store; "remove" what removing it deletes (a store's manifest, and its blobs no other manifest uses); "rename" what is renamed and how (a file, or a store's manifest as an Ollama tag)."""
    paths = [settings.where(f) for f in m["files"]]
    if m["source"] != "ollama_store": return {"paths": [*paths, *(settings.where(p) for p in _mmproj(m))], "remove": paths, "rename": {**settings.where(m["files"][0]), "style": "file"} if len(m["files"]) == 1 else {}}   # a copy takes its vision projector along; removing it leaves the projector (other quantizations of the same model may use it)
    used = {d for mp in glob.glob(os.path.join(models_dir(), "manifests", "**", "*"), recursive=True) if os.path.isfile(mp) and mp != m["manifest"] for d in _digests(mp)}   # blobs other manifests still use stay
    mine = [os.path.join(models_dir(), "blobs", d.replace(":", "-")) for d in _digests(m["manifest"]) if d not in used]
    name, proj = m["name"].replace(":latest", "").replace(":", "_").replace("/", "_"), _layer(m["manifest"], "application/vnd.ollama.image.projector")
    srcs, dsts = [m["path"], *([proj] if proj else [])], [os.path.join(local_dir(), name, f"{name}.gguf"), os.path.join(local_dir(), name, f"mmproj-{name}.gguf")] if proj else [os.path.join(local_dir(), f"{name}.gguf")]   # a projector goes beside its model in a folder of their own: that is where this module looks for one
    return {"paths": [settings.where(f) for f in srcs], "copy_as": [settings.where(d) for d in dsts], "unstore": [{"from": settings.where(f), "to": settings.where(d)} for f, d in zip(srcs, dsts)], "remove": [settings.where(m["manifest"]), *[settings.where(b) for b in mine if os.path.exists(b)]], "rename": {**settings.where(m["manifest"]), "style": "ollama_tag"}}

def _layer(manifest: str, kind: str):
    """The blob of a store manifest's layer of one media type (the model, its vision projector), or None."""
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
    return {"name": m["name"], "model": m["name"], "modified_at": datetime.fromtimestamp(m["mtime"], tz=timezone.utc).isoformat(), "size": m["size"], "source": m["source"], "loaded": bool(a and any(s.model and s.model["name"] == m["name"] and s.ready() for s in a.mains.values())), "slots": parallel(m), **({"slots_why": AUTO_WHY[m["name"]]} if AUTO_WHY.get(m["name"]) else {}), **({"running": {"slots": sv.slots, "ctx_each": int(sv.plan["params"].get("ctx") or 0) // max(sv.slots, 1), "window": sv.window, "why": sv.meta.get("parallel_why", "")}} if a and (sv := next((s for s in a.mains.values() if s.model and s.model["name"] == m["name"] and s.ready()), None)) and sv.plan else {}), **_held(m), "details": {"format": "gguf", "quantization_level": ql.group(1) if ql else "", "parameter_size": f"{ps.group(1)}B" if ps else "", "bpw_est": round(m["size"] * 8 / (float(ps.group(1)) * 1e9), 2) if ps else None}}

# --- Crash classification ---

def standby() -> list: return [{**tags_entry(m), "capabilities": _caps(m), "vision": vision_facts(m), "reasoning_levels": list(effort_levels(m)), "format": "gguf", "mtime": m["mtime"]} for m in scan_models()]   # what this module serves, listed while it is off (reads files only)

def _oom_kills() -> int:
    """This container's OOM-kill counter (cgroup v2), by any OOM killer. -1 where unavailable."""
    ev = Path("/sys/fs/cgroup/memory.events")
    return int(next((l.split()[1] for l in ev.read_text().splitlines() if l.startswith("oom_kill ")), 0)) if ev.exists() else -1

def classify_exit(tail: list, returncode: int = 0, oom_killed: bool = False) -> str:
    """tail must be the current launch only. An OOM kill is system-RAM exhaustion (memory_host); a SIGKILL with no OOM record is reported as killed, cause unknown."""
    if oom_killed: return "memory_host"
    t = "\n".join(tail).lower()
    if any(k in t for k in ("out of memory", "failed to allocate", "unable to allocate", "std::bad_alloc", "alloc_buffer", "outofdevicememory", "out_of_device_memory", "erroroutofhostmemory")): return "memory"   # the last three: Vulkan's own names for it (vk::OutOfDeviceMemoryError, VK_ERROR_OUT_OF_DEVICE_MEMORY)
    if any(k in t for k in ("rocm error", "invalid device function", "hiperror", "illegal memory access", "hsa_status", "gpu hang", "hw exception", "devicelost", "device_lost", "device lost")): return "gpu_fault"   # devicelost: Vulkan's name for a GPU reset (vk::DeviceLostError, VK_ERROR_DEVICE_LOST)
    if "unknown model architecture" in t or "unknown architecture" in t: return "unsupported"   # this build of llama.cpp does not know the model yet: a newer build may
    return {-9: "killed", 137: "killed", -15: "stopped", 143: "stopped", -11: "crashed", 139: "crashed", -6: "aborted", 134: "aborted", -4: "illegal_instruction", 132: "illegal_instruction"}.get(returncode, "unknown")   # 128 + signal: the code a shell wrapper (a contained program) reports for a signal   # by how the process ended, when its output names no reason
EXIT_HINT = {"node_stopping": "the node was shutting down (a restart or an update) and stopped it while it loaded - not a fault of the model; it loads again when next asked", "killed": "killed from outside (SIGKILL) without an out-of-memory record: the node stopping it, a person, or a supervisor", "unsupported": "this llama.cpp build does not know the model's architecture: Update its programs (Settings > Machines) brings llama.cpp to its newest; some new models need a build that is not merged yet", "crashed": "llama-server crashed (segmentation fault) without saying why: often a model this build reads wrongly, or the GPU driver", "aborted": "llama-server stopped itself (an assertion): the lines before it usually name the check", "illegal_instruction": "the build uses processor instructions this machine lacks: install again on this machine", "gpu_fault": "the GPU reset or refused the work (Vulkan device lost, a ROCm fault): on an APU usually GPU-side memory over what the kernel lets it map (GTT / TTM limit), one GPU job running past the driver's timeout, or an old Mesa or kernel. This plan is marked as faulting and the next load plans around it. Asio > Resources > What is available, measured shows the machine's GPU memory set aside and shared"}

async def _settle(most_s: float = 30.0) -> float:
    """Waits until the system's free RAM stops rising (a killed process gives its memory back over seconds), at most most_s; answers the free RAM then."""
    a, t0 = hardware.mem_avail_gb(), time.time()
    while time.time() - t0 < most_s:
        await asyncio.sleep(1.0)
        if abs((b := hardware.mem_avail_gb()) - a) < 0.2: return b
        a = b
    return a

def _held_now(own: str = "") -> str:
    """Who holds this machine's memory now: each program this node runs (its lease), and the rest of the machine (the operating system, other programs, a process still freeing its memory)."""
    run = [(s.name, (budget.LEASES.get(s.name) or {}).get("ram_gb", 0.0)) for s in services.running()]
    rest = hardware.facts()["ram_gb"] - hardware.mem_avail_gb() - sum(g for _, g in run)
    coming = [(n, l["ram_gb"]) for n, l in budget.LEASES.items() if not l["measured"] and n != own and n not in {s.name for s in services.running()}]   # reserved by programs being started, not yet using it
    return ", ".join([*(f"{n} {g:.1f} GB" for n, g in run if g), *(f"{n} {g:.1f} GB reserved while it starts" for n, g in coming if g), f"outside this node's programs {max(0.0, rest):.1f} GB", f"kept for the system {budget.reserve_gb():.1f} GB (resources.reserve_gb)"])

def _too_far_over(plan: dict, own: str = "") -> str:
    """A start the estimate puts far beyond what the machine has (more than llama.overcommit_gb, default 1, over its system-RAM budget) is not made: on a machine whose GPU memory is system RAM such a load stalls the whole machine instead of failing. Within that margin the estimate only warns and the load decides. Answers the reason with what holds the memory, or ""."""
    e, margin = plan.get("est") or {}, float(settings.get("llama.overcommit_gb", 1))
    if plan.get("fits") is not False or not e.get("ram_gb") or e["ram_gb"] - e.get("host_budget_gb", 0) <= margin: return ""
    return f"""not started: {plan.get("model")} at context {e.get("ctx")} needs about {e["ram_gb"]} GB of system RAM ({e.get("gpu_gb")} GB on the GPU) and this machine can give it {e.get("host_budget_gb")} GB now (GPU {e.get("gpu_budget_gb")} GB). Holding memory: {_held_now(own)}. A load this far over can stall the whole machine. Free memory (stop what holds it), lower the context window, or raise llama.overcommit_gb in node.json to try anyway."""

def _exit_said(proc, tail: list) -> str: return f"""exit {proc.returncode}{" (" + signal.Signals(-proc.returncode).name + ")" if proc.returncode is not None and proc.returncode < 0 and -proc.returncode in signal.valid_signals() else ""}; its last lines: {" | ".join(l.strip() for l in tail[-3:] if l.strip()) or "none"}"""   # how it ended and what it said last, so the reason is shown where the failure is

async def smoke_test(c: httpx.AsyncClient) -> dict:
    """Generates a few tokens right after load; a degenerate answer (almost no distinct characters) flags a bad flag combination before a real request hits it."""
    try:
        r = await c.post("/completion", json={"prompt": "The capital of France is", "n_predict": 12, "temperature": 0, "cache_prompt": False})
        text = (r.json().get("content") or "").strip()
    except Exception as e: return {"ok": None, "detail": str(e)}
    return {"ok": not (len(text) < 2 or (len(text) >= 6 and len(set(text.replace(" ", ""))) <= 2)), "text": text[:60]}

# --- The main server ---

AUTO_WHY = {}   # model name -> why one more at once does not fit, in numbers (auto_fit)
FIT_SEEN = {}   # (model, window, planner values) -> (time, n, why): what auto_fit found; estimates reuse it for llama.fit_keep_s, a load works it out afresh
AUTO = {}   # model name -> requests at once that fit (llama.parallel "auto"), found when the model was last planned; until then the listing says llama.parallel_guess

def parallel(model: dict) -> int:
    """How many requests one server of this model serves at once (llama-server's -np): what a pool asks of this model here (core/pools.py wanted), else llama.parallel - "auto": as many as fit in memory (auto_fit), whatever the file's size; a number: that many, for a model file of at most llama.parallel_max_gb (else 1). Each request gets its own share of the context, so the plan is made for that many."""
    if n := pools.wanted(model["name"]): return n
    v = settings.get("llama.parallel", "auto")
    if model["size"] / 1e9 > float(settings.get("llama.parallel_max_gb", 10)) and str(v).lower() != "auto": return 1   # "auto" plans the memory itself (auto_fit), so a large file is no reason for one at a time: hybrid-attention models (Inkling 2, Qwen3.5 / 3.8) keep a small context per request
    return AUTO.get(model["name"]) or int(settings.get("llama.parallel_guess", 4)) if str(v).lower() == "auto" else max(1, int(v))

def _per_slot(body: dict) -> int: return _asked_ctx(body) or int(settings.get("llama.parallel_ctx", 8192))

def auto_fit(model: dict, meta: dict, body: dict, keep: bool = True) -> tuple:
    """llama.parallel "auto": (n, why not n+1) - the most requests at once (up to llama.parallel_most) for which each still gets the context it asks for (else llama.parallel_ctx), planned within llama.parallel_memory of this node's memory (the rest left for other programs). keep (a load): worked out afresh and kept in AUTO for the listing (a pool's slots) and the running server. An estimate (keep False) changes nothing that runs - a different answer in AUTO would make the running server start again - and reuses an answer for the same window and planner values for llama.fit_keep_s (each answer is several plans)."""
    per, most, frac = _per_slot(body), int(settings.get("llama.parallel_most", 32)), float(settings.get("llama.parallel_memory", 0.7))
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    key = (model["name"], per, most, frac, o.get("kv_cache_type"), json.dumps(optim.fit_set(), sort_keys=True), bool(body.get("_empty")))
    if not keep and (seen := FIT_SEEN.get(key)) and time.time() - seen[0] < float(settings.get("llama.fit_keep_s", 600)): return seen[1], seen[2]
    def planned(n, kv=None):
        req = {**body, **o, "num_ctx": per * n, "_slots": n, "budget_gb": round(hardware.facts()["ram_gb"] * frac, 1), **({"kv_cache_type": kv} if kv else {})}
        return optim.plan(model["size"], meta, optim.setup(meta, req, model["name"]), model["name"])
    kv = o.get("kv_cache_type") or planned(1)["params"].get("kv_cache_type")   # the context precision one request alone gets: more at once never lowers it
    ok = lambda n: bool((p := planned(n, kv)).get("fits")) and int(p["params"].get("ctx") or 0) >= per * n and p["params"].get("kv_cache_type") == kv
    def search(ok) -> int:
        lo, hi = 1, max(1, most)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid - 1)
        return lo
    lo, floor = search(ok), str(settings.get("llama.parallel_kv_floor", "q8_0") or "")
    if floor and kv in ("f16", "bf16", "f32") and floor != kv and not o.get("kv_cache_type") and lo < most:   # more at once with the context stored at the floor's precision, when that fits more (llama.parallel_kv_floor; empty: never lowered)
        ok2 = lambda n: bool((p := planned(n, floor)).get("fits")) and int(p["params"].get("ctx") or 0) >= per * n
        if (lo2 := search(ok2)) > lo:
            why = (_why_more(planned(lo2 + 1, floor), lo2 + 1, per, floor) if lo2 < most else f"""{most} is llama.parallel_most""") + f""" (context stored as {floor} so that {lo2} fit; {kv} gave {lo}: llama.parallel_kv_floor)"""
            FIT_SEEN[key] = (time.time(), lo2, why)
            if keep: AUTO[model["name"]], AUTO_WHY[model["name"]] = lo2, why
            return lo2, why
    why = _why_more(planned(lo + 1, kv), lo + 1, per, kv) if lo < most else f"""{most} is llama.parallel_most"""
    FIT_SEEN[key] = (time.time(), lo, why)
    if keep: AUTO[model["name"]], AUTO_WHY[model["name"]] = lo, why
    return lo, why

@contextlib.contextmanager
def _as_alone(on: bool):
    """Within: the planner's budgets ignore what other services hold and what the GPU has free now (an estimate of what the machine can do). The budgets as they were come back after, so a load is never planned on them."""
    if not on:
        yield
        return
    ext, room = dict(optim.EXTERNAL), optim.GPU_ROOM["gb"]
    optim.reserve_external(0.0, 0.0, "nothing (planned as if alone)")
    optim.gpu_room(None)
    try: yield
    finally: optim.EXTERNAL.update(ext); optim.gpu_room(room)

def _whole_input(args: list) -> list:
    """An embedding server's batch (-b) and physical batch (-ub) raised to its context (-c): an embedding model reads each input whole in one physical batch, so an input longer than -ub fails ("input (2063 tokens) is too large to process") however large -c is."""
    a = [str(x) for x in args]
    if "--embedding" not in a and "--embeddings" not in a or "-c" not in a: return a
    c = int(a[a.index("-c") + 1])
    for f in ("-b", "-ub"):
        if f in a: a[a.index(f) + 1] = str(max(c, int(a[a.index(f) + 1])))
        else: a += [f, str(c)]
    return a

def _why_more(p: dict, n: int, per: int, kv) -> str:
    """Why n requests at once do not fit, from the plan for n: the side whose estimate is over its budget, the context it could give, or the context precision it would have to lower."""
    e = p.get("est") or {}
    if not p.get("fits"): return f"""{n} at once would need GPU {e.get("gpu_gb")} of {e.get("gpu_budget_gb")} GB and RAM {e.get("ram_gb")} of {e.get("host_budget_gb")} GB (weights {e.get("weights_gb")} GB, KV {e.get("kv_gb")} GB)"""
    if p["params"].get("kv_cache_type") != kv: return f"""{n} at once only with context stored as {p["params"].get("kv_cache_type")} instead of {kv}"""
    return f"""{n} at once would get {int(p["params"].get("ctx") or 0) // n} tokens each of the {per} asked: GPU {e.get("gpu_gb")} of {e.get("gpu_budget_gb")} GB budget, {e.get("ngl")} layers on the GPU"""

def _asked_ctx(body: dict) -> int:
    """The context a request asked for (options.num_ctx or num_ctx), 0 when it names none."""
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    return int(o.get("num_ctx") or body.get("num_ctx") or 0)

def _scaled(body: dict, n: int) -> dict:
    """A request's options with the context it asks for multiplied by the parallel requests, so the plan (and the memory it holds) covers all of them."""
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    return {**body, "options": {**o, "num_ctx": int(o["num_ctx"]) * n}} if n > 1 and o.get("num_ctx") else body

def _choice_label(c: dict) -> str: return f"""KV {c["kv"]}: {c["ctx"]} tokens, {min(c["ngl"], c["of_layers"])}/{c["of_layers"]} layers on the GPU - {c["gpu_gb"]} GB GPU, {c["ram_gb"]} GB RAM (KV {c["kv_gb"]} GB){" - chosen" if c["chosen"] else ""}"""   # one way the planner could load a model: the best that fits for this KV type
def _kv_said(k: dict) -> str: return f"""KV cache checked at the last load: {k["measured_gb"]} GB reported by llama-server against {k["estimated_gb"]} GB estimated ({k["kv"]}, {k["ctx"]} tokens, {k["at"]}) - estimates now corrected by {k["correction"]}""" if k else "KV cache not yet checked against a load of this model: its size is the formula's"

def _since_start(sv: Service, most: int = 4_000_000) -> str:
    """The service log from its latest start (the "===" line spawn writes) - what llama-server printed while loading."""
    with open(sv.log, "rb") as f:
        f.seek(max(0, f.seek(0, 2) - most))
        t = f.read().decode(errors="replace")
    return t[t.rfind("\n=== "):]

class MainServer(Service):
    """llama-server for one model with the planner, the KV ring and crash learning around it; one per model, so several models can be up at once as memory allows (the scheduler decides when; this knows how). With llama.parallel it serves several requests at once, each with its share of the context; the KV ring (one saved conversation state) is used only when it serves one at a time."""
    def __init__(self, name: str = "llama:main"):
        super().__init__(name, {"health": "/health", "slots": 1, "stop_timeout_s": 15}, events="llama", owner="llama")
        self.model, self.plan, self.loras, self.session, self.oom_before, self.killed, self.autosave, self.kv_check, self.mmproj, self.most, self.window = None, {}, [], "default", -1, set(), None, {}, None, 1, 0
        self.spec["idle_stop_s"] = 0

    def _log_attempt(self, event: str, **extra):
        """Append-only spawn and crash journal (gpu_hang_log.jsonl), trimmed to the newest lines."""
        name = self.model["name"] if self.model else None
        journal.event(f"llama.{event}", model=name, params=self.plan.get("params", {}), est=self.plan.get("est"), experiments=self.plan.get("experiments"), **extra)
        try:
            with open(crash_log(), "a") as f: f.write(json.dumps({"t": _now(), "event": event, "model": name, "params": self.plan.get("params", {}), "experiments": self.plan.get("experiments"), "env": self.plan.get("env"), **extra}) + "\n")
            if _fsize(crash_log()) > 2_000_000:
                keep = open(crash_log()).readlines()[-CRASH_LOG_MAX_LINES:]
                open(crash_log(), "w").writelines(keep)
        except OSError as e: print(f"[LLAMA] crash log write failed: {e}", flush=True)

    def note_exit(self, name: str, gb: float, kind: str = "") -> str:
        """Records why llama-server died. memory lowers the planner's GPU budget, memory_host its system-RAM budget; a kernel fault is counted per config and per boot; killed and unknown are only logged."""
        tail, proc = self.tail(120), self.proc
        kind = kind or ("node_stopping" if services.STOPPING["now"] else classify_exit(tail, proc.returncode, self.oom_before >= 0 and _oom_kills() > self.oom_before))
        LAST_CRASH.clear()
        LAST_CRASH.update({"t": _now(), "model": name, "returncode": proc.returncode, "kind": kind, "hint": EXIT_HINT.get(kind, ""), "mode": self.plan.get("mode"), "params": self.plan.get("params"), "est": self.plan.get("est"), "notes": self.plan.get("notes"), "experiments": self.plan.get("experiments"), "env": self.plan.get("env"), "tail": tail})
        print(f"[OPT] llama-server exited rc={proc.returncode} classified={kind} - details at /api/optimizer/last_crash", flush=True)
        self._log_attempt("crash", kind_=kind, returncode=proc.returncode)
        if kind == "memory" and (learned := optim.measure_compute(self.plan, name, _since_start(self))): LAST_CRASH["learned"] = {"compute": learned}
        elif kind == "memory": optim.mark(name, "bad", gb)   # a compute buffer refused is learned at its real size; only an unexplained memory death lowers the GPU budget
        elif kind == "memory_host": optim.mark(name, "bad_host", gb, ram_gb=self.plan.get("est", {}).get("ram_gb", 0))
        elif kind in ("gpu_fault", "stall"): optim.mark(name, "fault", gb, optim.fault_key(self.plan))
        _crash_file().write_text(json.dumps(LAST_CRASH, indent=1))   # after what was learned from it is added
        self.status = f"failed ({kind})"
        return kind

    def budget_plan(self, model: dict, meta: dict, body: dict, n: int = 0) -> tuple:
        """(setup, plan) for this request, planned around what the other services on this node hold, for n requests at once (default: as many as this model is served with, parallel)."""
        empty = bool(body.get("_empty"))   # an estimate for the machine with nothing else running (what it can do, not what is free now)
        ram, gpu = (0.0, 0.0) if empty else budget.held_by_others(self.name)
        optim.reserve_external(gpu, ram, "nothing (planned as if alone)" if empty else "other services on this node")
        n = n or parallel(model)
        body = _scaled(body, n)
        room = budget.can_free(services.REG, self.name, alone=empty)   # system RAM this server could be given now (others stoppable stopped): bounds the RAM side of the plan only - the GPU's own memory is the planner's
        optim.gpu_room(None if empty or (free := optim.gpu_free_gb(room)) is None else free + ((budget.LEASES.get(self.name) or {}).get("gpu_gb", 0.0) if self.alive() else 0.0))   # the GPU side bounded by what the GPU has free now, plus what this server holds itself (freed when it reloads)
        s = optim.setup(meta, {**body, **(body.get("options") if isinstance(body.get("options"), dict) else {}), "_slots": n, "_ram_room_gb": room}, model["name"])
        return s, optim.plan(model["size"], meta, s, model["name"])

    def slots_plan(self, model: dict, meta: dict, body: dict, most: int = 0, fresh: bool = True) -> tuple:
        """(requests at once, setup, plan) this server starts with for this request - the one answer for loading and for the plan shown before (fresh False: an estimate, which may reuse an answer for llama.fit_keep_s). As many at once as parallel allows of which each still gets the window asked for, at least parallel_min_ctx. A firm context (body "firm" naming num_ctx: the portal's decision) is that window for each request, never less: as many at once as the request's "parallel" says, else as many as fit with that window each (at least 1, loaded as asked even when the estimate says it does not fit: the load decides)."""
        o = {**body, **(body.get("options") if isinstance(body.get("options"), dict) else {})}
        asked, most = _asked_ctx(body), most or parallel(model)   # most: an estimate's own fit (plan), else what the server is planned with
        if asked and "ctx" in optim.firm_params(optim.load_rules(), o):
            if (n := int(o.get("parallel") or 0)): return n, *self.budget_plan(model, meta, body, n)
        if asked: return self._most_at_once(model, meta, body, most, asked if "ctx" in optim.firm_params(optim.load_rules(), o) else max(asked, int(settings.get("llama.parallel_min_ctx", 4096))), fresh)
        s, plan = self.budget_plan(model, meta, body, most)
        p = plan["params"]
        return (min(most, max(1, int(p.get("ctx") or 0) // max(asked, int(settings.get("llama.parallel_min_ctx", 4096))))) if p.get("ctx") else most), s, plan

    def _most_at_once(self, model: dict, meta: dict, body: dict, most: int, asked: int, fresh: bool = True) -> tuple:
        """(n, setup, plan) for a request that names its window (firm or not): the most requests at once, up to most, that each still get the whole window asked (at least 1, loaded as asked even when the estimate says it does not fit: the load decides). The plan carries "at_once_why": why not one more, in numbers. Searched down from most, so a number that does not fit (a pool's 4 on a 16 GB node) gives as many as do fit, never falls to 1."""
        o = body.get("options") if isinstance(body.get("options"), dict) else {}
        key = ("at_once", model["name"], asked, most, o.get("kv_cache_type"), json.dumps(optim.fit_set(), sort_keys=True), bool(body.get("_empty")))
        if not fresh and (seen := FIT_SEEN.get(key)) and time.time() - seen[0] < float(settings.get("llama.fit_keep_s", 600)): lo, why = seen[1], seen[2]
        else:
            ok = lambda k: bool((p := self.budget_plan(model, meta, body, k)[1]).get("fits")) and int(p["params"].get("ctx") or 0) >= asked * k
            lo, hi = 1, max(1, most)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if ok(mid) else (lo, mid - 1)
            why = "" if lo >= most else _why_more(nxt := self.budget_plan(model, meta, body, lo + 1)[1], lo + 1, asked, nxt["params"].get("kv_cache_type"))
            FIT_SEEN[key] = (time.time(), lo, why)
        s, plan = self.budget_plan(model, meta, body, lo)
        return lo, s, {**plan, "at_once_why": why or (f"""{most} is the most wanted here ({"the pool's number" if pools.wanted(model["name"]) else "llama.parallel"})""" if lo > 1 else "")}

    def satisfied(self, model: dict, body: dict) -> bool:
        """A running server is reused whenever its configuration sits inside this request's bounds; only a real conflict reloads."""
        if not (self.model and self.model["path"] == model["path"] and set(self.loras) == set(held_loras(body)[0]) and self.mmproj == _proj_used(model)): return False   # a projector chosen or taken away since it started: started again with it
        if parallel(model) > self.most: return False   # more requests at once wanted than it was started for (llama.parallel, a pool's number, a new fit): started again once its running work ends, or a one-at-a-time server would take every later request one by one
        body = _scaled(body, self.slots)
        return optim.satisfies(self.plan, optim.setup(model_meta_sync(model), {**body, **(body.get("options") if isinstance(body.get("options"), dict) else {}), "_slots": self.slots}, model["name"]))

    async def before_stop(self):
        if self.slots > 1: return   # several conversations at once: no single state to keep
        try: print(f"[KV] {await ring_save(self, self.session)}", flush=True)
        except Exception as e: print(f"[KV] save before stopping failed: {e}", flush=True)

    async def load(self, model: dict, body: dict, session: str, _replanned: int = 0):
        (loras, absent), meta = held_loras(body), await model_meta(model)
        if absent: print(f"""[LLAMA] LoRA(s) not on this machine, loaded without them: {", ".join(absent)} (place them in {lora_dir()})""", flush=True)
        async with self.lock:
            if str(settings.get("llama.parallel", "auto")).lower() == "auto" and not pools.wanted(model["name"]): print(f"""[OPT] requests at once that fit for {model["name"]}: {(await asyncio.to_thread(auto_fit, model, meta, body))[0]} - not more: {AUTO_WHY.get(model["name"], "")}""", flush=True)
            n, s, plan = self.slots_plan(model, meta, body)
            p, asked = plan["params"], _asked_ctx(body)
            self.window = _per_slot(body)   # the context each request asked for when it started: fits() starts it again for background work only for a different window
            plan["sigc"], plan["want_ctx"] = s["sigc"], asked * n if asked else s["given"]["ctx"][0]   # what satisfied() compares: the request's window times the requests at once this server was started with
            print(f"""[OPT] {n} request(s) at once, {int(p.get("ctx") or 0) // n} tokens each{f" (asked {asked})" if asked else ""}{"" if plan.get("fits") is not False else " - NOT fitting by the estimate, loaded as asked: the load decides"}""", flush=True)
            if n > 1: plan["features"] = {**plan.get("features", {}), "ring_restore": False}
            print("[OPT] plan:", json.dumps({k: plan[k] for k in ("mode", "goals", "experiments", "rules", "params", "bounds", "est", "fits", "notes") if k in plan}), flush=True)
            if (over := _too_far_over(plan, self.name)): raise HTTPException(status_code=507, detail=over)
            lora_files = [os.path.join(lora_dir(), l) for l in loras]
            o = body.get("options") if isinstance(body.get("options"), dict) else {}
            if o.get("draft_model") and not os.path.isabs(o["draft_model"]) and os.path.exists(os.path.join(local_dir(), o["draft_model"])): o["draft_model"] = os.path.join(local_dir(), o["draft_model"])
            self.port = int(self.spec.get("port") or os.getenv("INTERNAL_LLAMA_PORT") or services.free_port())
            cmd = [server_bin(), "--host", "127.0.0.1", "--port", str(self.port), "-m", model["path"], "-np", str(n), "--load-mode", os.getenv("LLAMA_LOAD_MODE", "none"), "--slot-save-path", cache_dir(), *optim.cli_args(plan)]
            for lf in lora_files: cmd += ["--lora", lf]
            if (mm := _proj_used(model)): cmd += ["--mmproj", mm]
            self.model, self.loras, self.plan, self.session, self.status, self.closing, self.slots, self.mmproj, self.most = model, list(loras), plan, session, "starting", False, n, mm, parallel(model)
            self.meta = {"model": model["name"], "ctx": p.get("ctx") or 0, "kv": p.get("kv_cache_type") or "default", "parallel": n, "parallel_why": plan.get("at_once_why") or AUTO_WHY.get(model["name"], ""), "loras": list(loras), "loras_absent": absent}
            print("[LLAMA] cmd:", cmd, "env overrides:", plan["env"], flush=True)
            used_before, self.oom_before = optim.gpu_used_bytes(), _oom_kills()
            self.spawn(cmd, plan["env"])
            self._log_attempt("spawn")
            replan = False
            async with httpx.AsyncClient(base_url=self.base(), timeout=None, **self.connector()) as c:
                for _ in range(int(os.getenv("LLAMA_START_TIMEOUT_S", 600))):
                    if self.proc.poll() is not None:
                        await asyncio.sleep(0.5)
                        kind = self.note_exit(model["name"], plan.get("est", {}).get("gpu_gb", 0))
                        if kind in ("memory", "memory_host") and _replanned < int(os.getenv("LLAMA_START_REPLANS", 3)): replan = True; break   # each memory death lowers the learned budget, so the next plan is smaller: retried up to LLAMA_START_REPLANS times
                        raise HTTPException(status_code=500, detail=f"""llama-server exited during startup ({kind}{": " + EXIT_HINT[kind] if kind in EXIT_HINT else ""}) - {_exit_said(self.proc, self.tail(40))} - full output at /api/optimizer/last_crash""")
                    try:
                        if (await c.get("/health")).status_code == 200:
                            smoke = await smoke_test(c)
                            print("[OPT] smoke test:", smoke, flush=True)
                            if smoke["ok"] is False: print("[OPT] WARNING degenerate output right after load - suspect flash_attn / kv type / unified memory:", p, plan["env"], flush=True)
                            if plan["mode"] != "OFF":
                                optim.measure(plan, model["name"], (optim.gpu_used_bytes() - used_before) / 1e9, hardware.rss_gb(self.proc.pid))
                                self.kv_check = optim.measure_kv(plan, model["name"], _since_start(self))
                                optim.measure_compute(plan, model["name"], _since_start(self))
                            self.status, self.last_use, self.t_up = "up", time.time(), time.time()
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
        """Died by itself: classified and learned from, as a death during a request is."""
        self.note_exit(self.model["name"] if self.model else "", self.plan.get("est", {}).get("gpu_gb", 0))
        budget.release(self.name)

    def info(self) -> dict: return {**super().info(), **({"model": self.model["name"], "plan": {k: self.plan.get(k) for k in ("mode", "params", "est", "experiments", "notes")}} if self.model and self.ready() else {})}

# --- KV ring (the slot's attention state saved to disk, newest N kept) ---

def _ring_file(sv: MainServer, session: str) -> str: return re.sub(r"[^A-Za-z0-9._-]", "_", f"""ring__{sv.model["name"]}__{sv.meta.get("kv")}__fa{sv.plan.get("params", {}).get("flash_attn")}__{session}""") + ".bin"

def ring_entries() -> list:
    es = [{"file": f, "size": _fsize(os.path.join(cache_dir(), f)), "mtime": os.path.getmtime(os.path.join(cache_dir(), f))} for f in os.listdir(cache_dir()) if f.startswith("ring__") and f.endswith(".bin")]
    return sorted(es, key=lambda e: e["mtime"], reverse=True)

PINNED: dict = {"fn": lambda f: False}   # modules/fleet replaces this: a pinned context survives pruning

def _ring_prune(keep: str = ""):
    for e in ring_entries()[KV_RING_SIZE:]:
        if e["file"] != keep and not PINNED["fn"](e["file"]): Path(cache_dir(), e["file"]).unlink(missing_ok=True)

def _observed(kind: str, t0: float, session: str, res: dict) -> dict:
    journal.event(kind, session=session, seconds=round(time.time() - t0, 3), **{f: v for f, v in res.items() if v is None or isinstance(v, (str, int, float, bool))})
    return res

async def ring_save(sv: MainServer, session: str) -> dict:
    t0 = time.time()
    if not (sv.model and sv.alive()): return _observed("kv.save", t0, session, {"saved": False, "reason": "no model loaded"})
    free_gb = shutil.disk_usage(cache_dir()).free / 1e9
    if free_gb < KV_MIN_FREE_GB: return _observed("kv.save", t0, session, {"saved": False, "reason": f"free disk {free_gb:.1f} GB below KV_MIN_FREE_GB={KV_MIN_FREE_GB}"})
    fn = _ring_file(sv, session)
    r = await sv.client().post("/slots/0", params={"action": "save"}, json={"filename": f"tmp__{fn}"})   # written beside the good copy, swapped only if the slot actually had content
    d = r.json() if r.status_code == 200 else {}
    if not d.get("n_saved"):
        Path(cache_dir(), f"tmp__{fn}").unlink(missing_ok=True)
        return _observed("kv.save", t0, session, {"saved": False, "reason": f"HTTP {r.status_code} or empty slot", "detail": r.text})
    os.replace(os.path.join(cache_dir(), f"tmp__{fn}"), os.path.join(cache_dir(), fn))
    _ring_prune(keep=fn)
    return _observed("kv.save", t0, session, {"saved": True, "file": fn, "n_saved": d["n_saved"], "bytes": d.get("n_written")})

async def ring_restore(sv: MainServer, session: str) -> dict:
    t0, fn = time.time(), _ring_file(sv, session)
    if not os.path.exists(os.path.join(cache_dir(), fn)): return _observed("kv.restore", t0, session, {"restored": False, "reason": "no saved context for this model/kv/fa/session"})
    r = await sv.client().post("/slots/0", params={"action": "restore"}, json={"filename": fn})
    if r.status_code == 200: os.utime(os.path.join(cache_dir(), fn))
    return _observed("kv.restore", t0, session, {"restored": r.status_code == 200, "file": fn, "detail": r.text if r.status_code != 200 else ""})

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
        self.mains, self.roles = {}, {}   # mains: model path -> its server
        self.main = MainServer()   # the one used last (the cache routes act on it)

    def models(self) -> list: return [{**tags_entry(m), "capabilities": _caps(m), "vision": vision_facts(m), "format": "gguf", "mtime": m["mtime"]} for m in scan_models()]

    def status(self) -> dict: return {"server_bin": server_bin(), "main_speed": SPEED, "last_crash": {k: last_crash().get(k) for k in ("t", "model", "kind")} if last_crash() else None}

    # --- Which server a job needs ---

    def _role(self, job) -> str: return {"embed": "embed", "decide": "decide"}.get(job.capability, "main")

    def _role_server(self, role: str) -> Service:
        """A small server beside the main one (embeddings, decisions), with the arguments node settings give that role. Kept once started: the main model plans around it, instead of the two evicting each other during an ingest that alternates between them."""
        if role not in self.roles: self.roles[role] = Service(f"llama:{role}", {"health": "/health", "slots": 1, "idle_stop_s": settings.get(f"llama.roles.{role}.idle_stop_s", 0), "stop_timeout_s": 15}, events="engine", owner="llama")
        return self.roles[role]

    def need(self, job) -> dict:
        m = require_model(self._model_for(job))
        role = self._role(job)
        if role == "main":
            sv = self._main_for(m)
            s, plan = sv.budget_plan(m, model_meta_sync(m), job.body)
            est = plan.get("est") or {}
            ram = min(float(est.get("ram_gb") or m["size"] / 1e9), budget.can_free(services.REG, sv.name))
            async def load(j):
                self.main = sv
                await sv.load(m, j.body, extract_session(j.body))
            return {"service": sv, "est_gb": float(est.get("ram_gb") or m["size"] / 1e9), "ram_gb": ram, "gpu_gb": float(est.get("gpu_gb") or 0), "label": m["name"], "load": load}
        sv = self._role_server(role)
        async def load(j):
            sv.meta = {"model": m["name"]}
            args = [server_bin(), "--host", "127.0.0.1", "--port", "{port}", "-m", m["path"], "-np", "1", *_whole_input(settings.get(f"llama.roles.{role}.args", []))]
            if not await sv.start(args, optim.node_env(), sig=m["name"]): raise RuntimeError(f"""llama:{role} did not start ({sv.status}): {" | ".join(sv.tail(3))}""")
            sv.measure()
        return {"service": sv, "est_gb": m["size"] / 1e9 * float(settings.get("llama.role_ram_factor", 1.2)), "ram_gb": min(m["size"] / 1e9 * float(settings.get("llama.role_ram_factor", 1.2)), budget.can_free(services.REG, sv.name)), "keep": bool(settings.get(f"llama.roles.{role}.keep", True)), "label": m["name"], "load": load}

    def plan(self, capability: str, model: str, want: dict) -> dict:
        """What the llama planner would load for this request, without loading: its parts (weights, the KV cache for the context it chose, the rest), where they go (GPU / RAM), the best that fits for each KV type (choices), the last KV size checked against a real load, and the planner's notes. Roles beside the main server keep the default plan."""
        if self._role(types.SimpleNamespace(capability=capability)) != "main": return super().plan(capability, model, want)
        m = require_model(self._model_for(types.SimpleNamespace(capability=capability, model=model)))
        sv = self._main_for(m)
        with _as_alone(bool(want.get("_empty"))):   # the budgets an estimate for the empty machine sets are put back after it
            fit, why = auto_fit(m, model_meta_sync(m), want, keep=False) if str(settings.get("llama.parallel", "auto")).lower() == "auto" and not pools.wanted(m["name"]) else (0, AUTO_WHY.get(m["name"], ""))   # the estimate finds how many fit as a load would, without touching what runs
            n, _, pl = sv.slots_plan(m, model_meta_sync(m), want, most=fit, fresh=False)
        e, lease, why = pl.get("est") or {}, budget.LEASES.get(sv.name) or {}, pl.get("at_once_why") or why
        held = sv.running() and lease.get("measured")
        parts = {"weights": e["weights_gb"], f"""KV cache {e["kv"]} for {e["ctx"]} tokens ({"checked against a load" if e["kv_checked"] else "estimated"})""": e["kv_gb"], "compute buffers and the rest": round(max(0.0, e["gpu_gb"] + e["host_gb"] - e["weights_gb"] - e["kv_gb"]), 2)} if e.get("weights_gb") is not None else {}
        return {"service": sv.name, "ram_gb": round(lease["ram_gb"] if held else float(e.get("ram_gb") or m["size"] / 1e9), 2), "gpu_gb": round(float(e.get("gpu_gb") or 0), 2), "alone": budget.alone(sv.name, {}), "keep": False, "source": "measured" if held else "estimated", "parts": parts, "chosen": {"ctx": e.get("ctx"), "kv": e.get("kv"), "ngl": e.get("ngl"), "fits_estimate": pl.get("fits"), "at_once": n, "per_request": int(e.get("ctx") or 0) // n}, "choices": [{**c, "label": _choice_label(c)} for c in pl.get("choices", [])], "checked": _kv_said(sv.kv_check or optim.kv_last(m["name"])), "loads_as": f"""{n} request(s) at once, {int(e.get("ctx") or 0) // n} tokens of context each{"" if pl.get("fits") is not False else " - does not fit by the estimate; loaded as asked, the load decides"}{f" (not more: {why})" if why else ""}{f"; running now with {sv.slots} at once" if sv.running() else ""}""", "notes": pl.get("notes", [])}

    def _main_for(self, m: dict) -> MainServer:
        """The server of this model: the first model has the name llama:main (as before), each other its own (llama:<model>), so different models can be up side by side; the scheduler stops one to make room when memory is short."""
        if m["path"] not in self.mains: self.mains[m["path"]] = self.main if not self.main.model and not self.mains else MainServer(f"""llama:{re.sub(r"[^A-Za-z0-9._-]", "_", m["name"])[:60]}""")
        return self.mains[m["path"]]

    def _model_for(self, job) -> str: return job.model or settings.get(f"defaults.{job.capability}_model") or settings.get(f"llama.roles.{job.capability}.model") or ""

    def fits(self, service, job) -> bool:
        m = find_model(self._model_for(job))
        if not m: return True   # the job fails with its own message when it runs
        if not isinstance(service, MainServer): return service.sig == m["name"]
        return service.satisfied(m, job.body) and not self._more_for_background(service, m, job)

    def _more_for_background(self, sv, m: dict, job) -> bool:
        """Work that is not interactive (an ingest: background or normal class) that would get more requests at once from a server started for its own context size than from the one running: the running one was started for another size (a long-context run) and gives this work fewer at once. It is started again once its running work ends, for this size - once: a server already started for this size is kept, whatever it holds. Interactive work keeps the running server."""
        if job.priority > 0 or sv.window == _per_slot(job.body) or str(settings.get("llama.parallel", "auto")).lower() != "auto" or pools.wanted(m["name"]): return False
        return auto_fit(m, model_meta_sync(m), job.body, keep=False)[0] > sv.slots

    def on_job_end(self, job):
        sv = job.service
        if isinstance(sv, MainServer) and sv.active == 0 and sv.slots == 1: sv.autosave = jobs.spawn(_autosave_after_idle(sv, sv.session))

    # --- Running ---

    async def run(self, job, sv):
        if job.capability == "warm":
            if job.body.get("messages"):   # the start every request will share (standing instructions), read once now: the server keeps it as its prompt cache, so the first real turn reads only what is new
                w = copy.copy(job)
                w.capability, w.body = "chat", {**job.body, "stream": True, "options": {**(job.body.get("options") or {}), "num_predict": 1}}
                try:
                    bad = [ev["message"] for ev in [e async for e in self._main_stream(w, sv)] if ev.get("type") == "error"]
                    yield {"type": "result", "data": {"read_ahead": not bad, **({"why": bad[0]} if bad else {})}}
                except HTTPException as e: yield {"type": "result", "data": {"read_ahead": False, "why": str(e.detail)}}   # loaded all the same; a chat template that wants more than the standing start (a user turn) refuses it alone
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
        """A short choice from a small model kept up for this: {input or messages, choices, system?}. A grammar holds the answer to exactly one of the choices, so a small model cannot wander and no JSON has to be generated or parsed; ms is the whole call."""
        b, t0 = job.body, time.time()
        if not b.get("choices"): raise HTTPException(status_code=400, detail="decide needs choices")
        msgs = b.get("messages") or [*([{"role": "system", "content": b["system"]}] if b.get("system") else []), {"role": "user", "content": str(b.get("input") or "")}]
        r = await sv.client().post("/v1/chat/completions", json={"messages": oai.coalesce(msgs), "stream": False, "temperature": 0, "n_predict": int(b.get("max_tokens", 32)), "grammar": "root ::= " + " | ".join(json.dumps(str(c)) for c in b["choices"]), "chat_template_kwargs": {"enable_thinking": False}})
        if r.status_code != 200: raise HTTPException(status_code=r.status_code, detail=r.text)
        return {"choice": ((r.json().get("choices") or [{}])[0].get("message", {}).get("content") or "").strip(), "ms": round((time.time() - t0) * 1000), "model": job.model}

    async def _main_stream(self, job, sv):
        """chat or generate on the main server. If it dies before the first token, the failure is recorded, the plan recomputed under what was learned, and the request replayed - up to 3 launches."""
        body, name = job.body, job.model
        session = extract_session(body)
        sv.session = session
        if sv.autosave and not sv.autosave.done(): sv.autosave.cancel()
        extra, seen = {"cache_prompt": bool(opt(body, "cache_prompt", True)), "timings_per_token": True, **sv.plan.get("payload", {})}, _watch(job, sv)
        gb, ram = sv.plan.get("est", {}).get("gpu_gb", 0), sv.plan.get("est", {}).get("ram_gb", 0)
        features = sv.plan.get("features", {})
        stall = features.get("stall_s") or (INFER_TIMEOUT_S if body.get("stream") is False else None)
        optim.mark(sv.plan.get("model"), "pending", gb)
        for attempt in range(3):
            got = False
            try:
                sent = effort_for(sv.model, body.get("reasoning_effort"))
                spec = {**CHAT, "think": None, "effort_field": None} if facts(name).get("kwargs") is False else CHAT   # a template that refuses chat template values gets none (learned)
                gen = oai.chat_events(sv.client(), {**body, "reasoning_effort": sent}, spec, extra, stall, on_raw=seen) if job.capability in ("chat", "vision") else _generate_events(sv, body, extra, stall, seen)   # a portal level in the model's own word
                async for ev in gen:
                    if ev["type"] in ("text", "thinking", "tool_calls"): got = True
                    if ev["type"] == "usage": _log_stats(job.capability, name, ev)
                    if ev["type"] == "done":
                        job.record["full"], job.record["calls"] = ev.pop("_full", None), ev.pop("_calls", None)
                    yield ev
                optim.mark(sv.plan.get("model"), "ok" if sv.alive() else "clear", gb, ram_gb=ram)
                return
            except HTTPException as e:
                if got or attempt == 2 or (ok := refused_effort(e.detail)) is None:
                    optim.mark(sv.plan.get("model"), "clear", gb, ram_gb=ram)
                    raise
                if sent: learn(name, efforts=ok)   # it refused the level sent: the levels it named are what it takes, the request goes again with the nearest of them (or none)
                else: learn(name, kwargs=False)   # it refused with no level sent: its template refuses chat template values here; sent none from now on
                print(f"[LLAMA] {name}: the chat template refused reasoning effort {sent!r} - retrying as learned", flush=True)
            except asyncio.TimeoutError:
                optim.mark(sv.plan.get("model"), "clear", gb, ram_gb=ram)
                await sv.kill("no output: wedged")
                sv.note_exit(name, gb, kind="stall")
                raise HTTPException(status_code=503, detail=f"llama-server gave no output in {stall}s - killed as wedged; retry")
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
                raise

def _watch(job, sv):
    """A reader of llama-server's per-token timings as a request streams (timings_per_token): the request's context in tokens - reused from the cache, read, written - against its share of the server's window, and the KV memory that context takes (the plan's KV estimate per token, corrected by measure_kv). Kept on the job, shown with each request."""
    e = sv.plan.get("est") or {}
    per, per_tok = int((sv.plan.get("params") or {}).get("ctx") or 0) // max(1, sv.slots), float(e.get("kv_gb") or 0) / max(1, int(e.get("ctx") or 0))
    job.record["ctx"] = {"used": 0, "cached": 0, "of": per, "gb": 0.0}
    def seen(line: str):
        if '"timings"' not in line: return
        try: t = json.loads(line[6:]).get("timings") or {}
        except json.JSONDecodeError: return
        n = int(t.get("cache_n") or 0) + int(t.get("prompt_n") or 0) + int(t.get("predicted_n") or 0)
        job.record["ctx"] = {"used": n, "cached": int(t.get("cache_n") or 0), "of": per, "gb": round(n * per_tok, 2)}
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
    if gn and gms: SPEED.update(model=name, ms=gms / gn)   # the main model's ms per token, for the drafts' measured cost ratio
    if u.get("draft_n") is not None:
        ok = u.get("draft_ok") or 0
        try:
            with open(trajectory_log(), "a") as f: f.write(json.dumps({"t": _now(), "model": name, "draft_n": u["draft_n"], "draft_accept": ok, "accept_rate": round(ok / u["draft_n"] * 100, 2) if u["draft_n"] else 0.0, "eval_count": gn}) + "\n")
        except OSError as e: print(f"[DRAFT TELEMETRY] Write error: {e}", flush=True)

# --- Routes kept from the llama supervisor (their paths are part of what the portal's profile and bench tools know) ---

def _main() -> MainServer: return A["adapter"].main

@router.post("/api/cache/save", scope="infer")
async def cache_save(request):
    body, sv = await json_body(request), _main()
    if body.get("filename"): return (await sv.client().post("/slots/0", params={"action": "save"}, json={"filename": os.path.basename(body["filename"])})).json()   # explicit named save, outside the ring
    return await ring_save(sv, extract_session(body))

@router.post("/api/cache/restore", scope="infer")
async def cache_restore(request):
    body, sv = await json_body(request), _main()
    if body.get("filename"): return (await sv.client().post("/slots/0", params={"action": "restore"}, json={"filename": os.path.basename(body["filename"])})).json()
    return await ring_restore(sv, extract_session(body))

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
    """Adjusts scale (0 = off) on adapters passed at launch through options.lora_paths; a new adapter file needs a reload, same as a model swap. body: {"adapters": [{"id": 0, "scale": 0.7}]}"""
    return (await _main().client().post("/lora-adapters", json=(await json_body(request)).get("adapters", []))).json()

@router.get("/api/model/facts")
async def model_facts(request):
    """What one model file's header says (architecture, layers, attention and KV heads, experts, trained context, parameters, bits per weight, KV bytes per token): the stated side of the model's figures. Reads the header only."""
    m = require_model(request.query_params.get("model", ""))
    return {"name": m["name"], "size": m["size"], "source": m["source"], "files": [{**settings.where(f), "size": _fsize(f)} for f in m["files"]], **await model_meta(m), "capabilities": _caps(m), "vision": await asyncio.to_thread(vision_facts, m)}   # vision: the projector and how it was found (or why none was), the projectors here, and where its own settings go; files: where its file(s) are, named by the most particular place (core/api.py /api/model/where has the rest: where a copy goes, what removing takes)

@router.get("/api/model/projector_search")
async def projector_search(request):
    """Projectors on Hugging Face for a model here that has none: the repository it was downloaded from (this node's downloads record), then GGUF repositories found by its header's source / base model and by its file name (the search, most downloaded first, downloads.search_repos of them).
    Each repository's projector files are read by their headers (a few MB each) and checked against this model's (gguf_lite.fits). Asks Hugging Face (downloads.hf_endpoint / HF_ENDPOINT: a mirror instead) only when a manager asks for it. Answers {"model", "width", "searched", "candidates": [... fits first, each with "save_as"], "errors"}."""
    from modules.downloads import module as D   # its repository helpers and its allow_hosts check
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
    def same(repo: str) -> bool: return re.sub(r"[^a-z0-9]", "", re.sub(r"(?i)[-_]gguf$", "", repo.split("/")[-1]).lower()) != re.sub(r"[^a-z0-9]", "", base.lower())   # a repository named exactly as the model comes before finetunes of it (sorted False first)
    folder, loc = os.path.relpath(os.path.dirname(m["path"]), str(settings.location("text_models"))), "text_models"
    for x in found: x["save_as"] = D.save_as("" if folder == "." else folder, loc, m["path"], x["url"], x["size"])
    return {"model": m["name"], "width": me["width"], "searched": queries, "repos": repos, "candidates": sorted(found, key=lambda x: (x["fits"] is not True, x["fits"] is False, same(x["repo"]), repos.index(x["repo"]))), "errors": errors}

@router.get("/api/optimizer/sysinfo")
async def optimizer_sysinfo(request): return optim.info(bool(request.query_params.get("refresh")))

@router.post("/api/optimizer/plan", scope="read")
async def optimizer_plan(request):
    """Dry run: plans a launch for body.model with body.options and body.constraints and starts nothing."""
    body = await json_body(request)
    m = require_model(body.get("model", ""))
    return _main().budget_plan(m, await model_meta(m), body)[1]

@router.get("/api/optimizer/experiments")
async def optimizer_experiments(request): return optim.experiments_status()

@router.post("/api/optimizer/refresh")
async def optimizer_refresh(request):
    await optim.manager_hello()
    return optim.MANAGER

@router.route("/api/optimizer/forget", ("GET", "POST"))
async def optimizer_forget(request):
    optim.forget(request.query_params.get("model", ""))
    return {"status": "success", "cleared": request.query_params.get("model") or "all"}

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
    """What the planner learned from failures, per model (GPU and RAM budgets capped by earlier deaths, faults counted per boot, measured corrections), where its rules are, and how many launches the launch log holds. Learned state resets by itself when the machine or the rules change; /api/optimizer/forget resets it by hand."""
    log = crash_log()
    return {"learned": {k: v for k, v in optim._db().items() if k != "_sig"}, "rules": str(optim.RULES_PATH), "rules_from": "OPTIMIZER_RULES" if os.getenv("OPTIMIZER_RULES") else "shipped with the module", "launch_log": log, "launches": sum(1 for _ in open(log)) if os.path.exists(log) else 0, "last_crash": last_crash()}

@router.post("/api/optimizer/clear_log")
async def optimizer_clear_log(request):
    """{"confirm": true}: the launch and crash log (llama_launches.jsonl) emptied - for entries from before changes that made them misleading. What was learned is kept (forget clears that)."""
    if not (await json_body(request)).get("confirm"): raise HTTPException(status_code=400, detail="empties the launch log - send confirm=true")
    n = sum(1 for _ in open(crash_log())) if os.path.exists(crash_log()) else 0
    open(crash_log(), "w").close()
    return {"cleared": n}

@router.get("/api/hang_log")
async def hang_log(request): return {"entries": [json.loads(l) for l in open(crash_log()).readlines()[-30:]]} if os.path.exists(crash_log()) else {"entries": []}

# --- Setup ---

def setup(ctx):
    os.environ.update(drivers.state("llama").get("env") or {})   # which backend the driver built: the planner's rules read it
    for d in (local_dir(), lora_dir(), cache_dir()): os.makedirs(d, exist_ok=True)
    A["adapter"] = LlamaAdapter()
    ctx.add_adapter(A["adapter"])
    ctx.add_router(router)
    async def startup(): await optim.startup([{"name": m["name"], "size": m["size"], "meta": await model_meta(m)} for m in scan_models()])
    return startup()
