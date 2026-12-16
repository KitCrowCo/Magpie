# planner.py - launch planner for llama-server (modules/llama/module.py).
# Implements I-264 (PLANNING_GOALS.md): hard Floors satisfied first (never traded), then remaining memory budget spent minimizing an Athene-compatible weighted CostFunction over diminishing-returns goals (ctx, quality, speed).
# Reports exact shortfalls and concrete suggestions when no candidate clears every floor.
# All hardware/APU physics, measured KV/compute corrections, and crash learning are preserved verbatim.
import os, re, json, glob, math, time, shutil, hashlib, platform, subprocess
from pathlib import Path

from core import settings
MODELS_DIR = settings.location("text_models")
RULES_PATH = Path(os.getenv("OPTIMIZER_RULES", Path(__file__).parent / "optimizer_rules.json"))
LEARNED_PATH, PROFILE_PATH = settings.STATE / "optimizer_learned.json", settings.STATE / "node_profile.json"
GB, MODES = 1e9, ("ON", "SET", "UPPER", "LOWER", "OFF")
_INFO: dict = {}
_MODELS: list = []
EXTERNAL: dict = {"gpu_gb": 0.0, "ram_gb": 0.0, "why": ""}
GPU_ROOM: dict = {"gb": None}

def reserve_external(gpu_gb: float, ram_gb: float, why: str): EXTERNAL.update(gpu_gb=gpu_gb, ram_gb=ram_gb, why=why)

# --- File Helpers ---

def _read(p, default=""):
    try: return Path(p).read_text().strip()
    except OSError: return default

def _json(p): return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def load_rules() -> dict: return json.loads(RULES_PATH.read_text())

def _sysctl(k, default=""):
    try: return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=5).stdout.strip() or default
    except (OSError, subprocess.SubprocessError): return default

def _boot() -> str:
    if os.name == "nt":
        try:
            import ctypes
            up_s = ctypes.windll.kernel32.GetTickCount64() / 1000.0
            return f"win-{int((time.time() - up_s) // 120)}"
        except Exception:
            return "win"
    return _read("/proc/sys/kernel/random/boot_id") or _sysctl("kern.boottime")

def _ram_speed():
    try: out = subprocess.run(["dmidecode", "-t", "memory"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError): return None
    v = re.findall(r"Configured (?:Memory|Clock) Speed: (\d+)", out)
    return int(v[0]) if v else None

def _extra_tags() -> set: return {t for t in os.getenv("LLAMA_EXTRA_TAGS", "").lower().split(",") if t}

# --- System Facts (probed once, cached) ---

def _probe_darwin(rules: dict) -> dict:
    total, wired = int(_sysctl("hw.memsize", "0")), int(_sysctl("iogpu.wired_limit_mb", "0") or 0) * 1024 * 1024
    tags = {rules["arch_tags"].get(platform.machine(), platform.machine()), "darwin", "metal", "apple_silicon"}
    if os.getenv("LLAMA_NODE_TAGS"): tags = {t for t in os.getenv("LLAMA_NODE_TAGS").lower().split(",") if t}
    return {"tags": sorted(tags | _extra_tags()), "backend": "metal", "vendor": "apple", "device": _sysctl("machdep.cpu.brand_string"), "apu": False, "gfx": [], "vram": wired or int(total * (0.75 if total >= 36 * GB else 0.667)), "gtt": 0, "ttm_limit": 0, "mem_total": total, "mem_avail": total, "ram_mts": None, "cpu": _sysctl("machdep.cpu.brand_string"), "cores": int(_sysctl("hw.perflevel0.physicalcpu") or _sysctl("hw.physicalcpu") or os.cpu_count()), "threads": os.cpu_count(), "avx2": False, "avx512": False, "kernel_cmdline": "", "disk_free": shutil.disk_usage(settings.DATA).free}

def _probe_windows(rules: dict) -> dict:
    from core import hardware
    f = hardware.facts()
    gpu = next((g for g in f["gpus"] if g["vendor"] in ("amd", "nvidia", "intel", "qualcomm")), None)
    gn = str((gpu or {}).get("name") or (gpu or {}).get("device") or "").lower()
    cn = str(f.get("cpu") or "").lower()
    apu = bool(gpu) and (
        bool(gpu.get("integrated"))
        or (gpu["vendor"] == "amd" and (any(k in gn for k in ("780m", "760m", "740m", "890m", "880m", "680m", "660m", "vega", "radeon(tm) graphics", "radeon graphics")) or ("radeon" in cn and gpu["vram_gb"] <= 4.3)))
        or (gpu["vendor"] == "intel" and any(k in gn for k in ("uhd", "iris", "hd graphics")) and gpu["vram_gb"] <= 4.3)
    )
    backend = os.getenv("LLAMA_BACKEND") or ("vulkan" if gpu else "cpu")
    tags = {rules["arch_tags"].get(platform.machine().lower().replace("amd64", "x86_64"), platform.machine()), backend, "windows"} | ({gpu["vendor"], "apu" if apu else "discrete_gpu"} if gpu else {"no_gpu"}) | ({"cpu_only"} if backend == "cpu" else set())
    total, flags = int(f["ram_gb"] * GB), set(f.get("cpu_features") or [])
    if gpu:
        metrics = {"vram_gb": float(gpu.get("vram_gb") or 0), "ram_gb": total / GB}
        tags |= {d["tag"] for d in rules.get("derived_tags", []) if metrics[d["metric"]] >= d.get("ge", -1) and metrics[d["metric"]] < d.get("lt", 1e12)}
    if os.getenv("LLAMA_NODE_TAGS"): tags = {t for t in os.getenv("LLAMA_NODE_TAGS").lower().split(",") if t}
    gtt_b = int(float(gpu.get("gtt_gb") or 0) * GB) if (gpu and gpu.get("gtt_gb")) else (total // 2 if apu else 0)
    return {"tags": sorted(tags | _extra_tags()), "backend": backend, "vendor": gpu["vendor"] if gpu else None, "device": gpu.get("device") if gpu else None, "apu": apu, "gfx": [], "vram": int(gpu["vram_gb"] * GB) if gpu else 0, "gtt": gtt_b, "ttm_limit": 0, "mem_total": total, "mem_avail": int(hardware.mem_avail_gb() * GB), "ram_mts": None, "cpu": f.get("cpu") or "", "cores": f.get("cores") or os.cpu_count(), "threads": os.cpu_count(), "avx2": "avx2" in flags, "avx512": "avx512f" in flags, "kernel_cmdline": "", "disk_free": shutil.disk_usage(settings.DATA).free}

def _probe(rules: dict) -> dict:
    if platform.system() == "Darwin": return _probe_darwin(rules)
    if os.name == "nt": return _probe_windows(rules)
    mem = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in _read("/proc/meminfo").splitlines() if l.startswith(("MemTotal", "MemAvailable"))}
    cpu = {}
    for l in _read("/proc/cpuinfo").splitlines():
        k, _, v = l.partition(":")
        cpu.setdefault(k.strip(), v.strip())
    flags = cpu.get("flags") or cpu.get("Features", "")
    cards = [{"vendor": _read(f"{d}/vendor"), "device": _read(f"{d}/device"), "vram": int(_read(f"{d}/mem_info_vram_total", "0")), "gtt": int(_read(f"{d}/mem_info_gtt_total", "0"))} for d in sorted(glob.glob("/sys/class/drm/card[0-9]/device"))]
    gpu = next((c for c in cards if c["vendor"] in rules["vendors"]), None)
    vend = rules["vendors"][gpu["vendor"]] if gpu else None
    apu = bool(gpu) and (gpu["device"] in rules["apu_device_ids"] or (vend == "amd" and "radeon" in (cpu.get("model name") or "").lower()) or (gpu["gtt"] > max(gpu["vram"] * 2, 4 * GB) and gpu["gtt"] >= mem["MemTotal"] * 0.4))
    backend = os.getenv("LLAMA_BACKEND") or ("hip" if vend == "amd" and os.path.exists("/opt/rocm") else "vulkan" if vend == "amd" and glob.glob("/usr/share/vulkan/icd.d/*") else "cuda" if vend == "nvidia" else "cpu")
    gfx = sorted({f"gfx{v // 10000}{(v // 100) % 100:x}{v % 100:x}" for p in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties") for l in _read(p).splitlines() if l.startswith("gfx_target_version") and (v := int(l.split()[1]))})
    ids = {(_read(f"{c}/physical_package_id"), _read(f"{c}/core_id")) for c in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology")}
    tags = {rules["arch_tags"].get(platform.machine(), platform.machine()), backend, *gfx} | ({vend, "apu" if apu else "discrete_gpu", f"""dev:{gpu["device"]}"""} if gpu else {"no_gpu"}) | ({"cpu_only"} if backend == "cpu" else set())
    metrics = {"vram_gb": (gpu["vram"] if gpu else 0) / GB, "ram_gb": mem["MemTotal"] / GB}
    if gpu: tags |= {d["tag"] for d in rules.get("derived_tags", []) if metrics[d["metric"]] >= d.get("ge", -1) and metrics[d["metric"]] < d.get("lt", 1e12)}
    if os.getenv("LLAMA_NODE_TAGS"): tags = {t for t in os.getenv("LLAMA_NODE_TAGS").lower().split(",") if t}
    return {"tags": sorted(tags | _extra_tags()), "backend": backend, "vendor": vend, "device": gpu["device"] if gpu else None, "apu": apu, "gfx": gfx, "vram": gpu["vram"] if gpu else 0, "gtt": gpu["gtt"] if gpu else 0, "ttm_limit": int(_read("/sys/module/ttm/parameters/pages_limit") or _read("/sys/module/amdttm/parameters/pages_limit") or "0") * 4096, "mem_total": mem["MemTotal"], "mem_avail": mem["MemAvailable"], "ram_mts": _ram_speed(), "cpu": cpu.get("model name") or cpu.get("Model", ""), "cores": len(ids) if ids != {("", "")} else os.cpu_count(), "threads": os.cpu_count(), "avx2": "avx2" in flags, "avx512": "avx512f" in flags, "kernel_cmdline": _read("/proc/cmdline"), "disk_free": shutil.disk_usage(settings.DATA).free}

def info(refresh: bool = False) -> dict:
    global _INFO
    if refresh or not _INFO: _INFO = _probe(load_rules())
    return _INFO

def gpu_free_gb(ram_avail_gb: float = None):
    cards = [d for d in glob.glob("/sys/class/drm/card[0-9]/device") if _read(f"{d}/vendor") == "0x1002" and os.path.exists(f"{d}/mem_info_gtt_total")]
    if not cards: return None
    ttm = int(_read("/sys/module/ttm/parameters/pages_limit") or _read("/sys/module/amdttm/parameters/pages_limit") or "0") * 4096
    return round(sum(int(_read(f"{d}/mem_info_vram_total", "0")) - int(_read(f"{d}/mem_info_vram_used", "0")) + min(max(0, min(int(_read(f"{d}/mem_info_gtt_total", "0")), ttm or 1 << 62) - int(_read(f"{d}/mem_info_gtt_used", "0"))), 1 << 62 if ram_avail_gb is None else max(0.0, ram_avail_gb) * GB) for d in cards) / GB, 2)

def gpu_room(gb): GPU_ROOM.update(gb=gb)

def gpu_used_bytes() -> int:
    return sum(int(_read(f"{d}/mem_info_vram_used", "0")) + int(_read(f"{d}/mem_info_gtt_used", "0")) for d in glob.glob("/sys/class/drm/card[0-9]/device") if _read(f"{d}/vendor") == "0x1002")

def node_env() -> dict:
    rules = load_rules()
    cfg = _merge(rules["rules"], set(info()["tags"]), set(enabled_experiments(rules, resolve_constraints(rules, {}).get("experiments", []))))
    return {k: os.environ.get(k, v) for k, v in cfg["env"].items() if v is not None}

# --- Real GPU Allocatable Ceiling Probe (replaces static gtt_ram_cap guessing) ---

_DEV_LINE = re.compile(r"\b(?:Vulkan|ROCm|HIP|CUDA|Metal|SYCL)\d+\s*:.*\((\d+)\s*MiB(?:,\s*(\d+)\s*MiB\s*free)?\)", re.I)

def probe_gpu_heap(server_bin: str = "") -> dict:
    """Probes the actual GPU-allocatable memory ceiling reported by llama-server --list-devices (and sysfs VRAM/GTT/TTM).
    Caches result in _INFO and optimizer_learned.json (keyed by boot/hardware sig) so the planner uses measured driver limits instead of static guesses."""
    inf = info()
    res = {"total_bytes": 0, "free_bytes": 0, "source": "sysfs", "raw": ""}
    resolved_bin = server_bin if (server_bin and Path(server_bin).exists()) else (shutil.which(server_bin) if server_bin else "")
    if resolved_bin:
        try:
            env = {**os.environ, **node_env()}
            out = subprocess.run([resolved_bin, "--list-devices"], capture_output=True, text=True, timeout=15, env=env)
            text = (out.stdout or "") + "\n" + (out.stderr or "")
            matches = _DEV_LINE.findall(text)
            if matches:
                totals = [int(t) * 1048576 for t, _ in matches]
                frees = [int(fr) * 1048576 for _, fr in matches if fr]
                res.update(total_bytes=max(totals), free_bytes=max(frees) if frees else max(totals), source="llama-server --list-devices", raw=text.strip()[:400])
        except (OSError, subprocess.SubprocessError) as e:
            res["error"] = str(e)
    inf["_gpu_probed"] = True
    if res["total_bytes"]:
        inf["probed_gpu_bytes"] = res["total_bytes"]
        inf["probed_gpu_source"] = res["source"]
        d = _db()
        d["_gpu_probe"] = {**res, "boot": _boot(), "at": time.strftime("%Y-%m-%d %H:%M")}
        _save(d)
    else:
        saved = _db().get("_gpu_probe") or {}
        if saved.get("boot") == _boot() and saved.get("total_bytes"):
            inf["probed_gpu_bytes"] = int(saved["total_bytes"])
            inf["probed_gpu_source"] = saved.get("source", "cached")
            res = saved
    return res


# --- GPU Kernels ---

TARGETS_PATH = Path(os.getenv("LLAMA_BUILD_TARGETS", settings.STATE / "src" / "llama.cpp" / "AMDGPU_TARGETS.txt"))

def _override_gfx(v: str) -> str:
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\.(\d+)\s*", v)
    return f"gfx{m.group(1)}{int(m.group(2)):x}{int(m.group(3)):x}" if m else f"unreadable override {v!r}"

def gpu_check(env: dict) -> str:
    inf = info()
    if inf["backend"] != "hip" or not inf["gfx"]: return ""
    ov = env.get("HSA_OVERRIDE_GFX_VERSION")
    runs_as = {_override_gfx(ov)} if ov else set(inf["gfx"])
    if not TARGETS_PATH.exists(): return f"""build targets unknown ({TARGETS_PATH} is missing); GPU {inf["gfx"]} runs as {sorted(runs_as)} (HSA_OVERRIDE_GFX_VERSION={ov or "unset"})"""
    targets = {t for t in re.split(r"[;,\s]+", TARGETS_PATH.read_text()) if t}
    if runs_as <= targets: return ""
    return f"""NO KERNELS for {sorted(runs_as - targets)} in this build (targets {sorted(targets)}; GPU {inf["gfx"]}, HSA_OVERRIDE_GFX_VERSION={ov or "unset"})"""

# --- Rule Matching + Experiments ---

def enabled_experiments(rules: dict, listed: list) -> list:
    known, on = rules.get("experiments", {}), {k for k, v in rules.get("experiments", {}).items() if v.get("default")}
    for x in listed:
        name = x.lstrip("-+")
        if name not in known: raise ValueError(f"unknown experiment {name!r} - known: {sorted(known)}")
        (on.discard if x.startswith("-") else on.add)(name)
    return sorted(on)

def _matches(r: dict, tags: set, exps: set) -> bool:
    if r.get("experiment") and r["experiment"] not in exps: return False
    if not set(r.get("when_all", [])) <= tags: return False
    if r.get("when_any") and not set(r["when_any"]) & tags: return False
    if set(r.get("unless_any", [])) & tags: return False
    return not any(set(e) <= tags for e in r.get("exceptions", []))

def _merge(rs: list, tags: set, exps: set = frozenset()) -> dict:
    out = {"set": {}, "env": {}, "fit": {}, "allow": {}, "deny": {}, "payload": {}, "features": {}, "args": [], "drop": [], "ids": []}
    for r in (r for r in rs if _matches(r, tags, exps)):
        out["ids"].append(r["id"]); out["args"] += r.get("args", []); out["drop"] += r.get("drop", [])
        for k in ("set", "env", "fit", "allow", "payload", "features"): out[k].update(r.get(k, {}))
        for n, v in r.get("deny", {}).items(): out["deny"][n] = sorted({*out["deny"].get(n, []), *v})
    if (own := fit_set()): out["fit"].update(own); out["ids"].append("machine settings: " + ", ".join(f"{k} {v}" for k, v in own.items()))
    return out

FIT_SETTINGS = {"gpu_share": "gtt_frac", "gpu_ram_share": "gtt_ram_cap", "vram_share": "gpu_frac"}

def fit_set() -> dict:
    more = settings.get("llama.fit") or {}
    out = {**(json.loads(more) if isinstance(more, str) and more.strip() else more if isinstance(more, dict) else {})}
    out.update({k: float(v) for n, k in FIT_SETTINGS.items() if (v := settings.get(f"llama.{n}")) not in (None, "")})
    return out

# --- Constraints + Given Values + Goal Weights ---

def _cast(v, t): return {"int": lambda x: int(float(x)), "float": float, "str": lambda x: str(x).strip().lower(), "list": lambda x: x if isinstance(x, list) else [i.strip() for i in str(x).split(",") if i.strip()], "dict": lambda x: x if isinstance(x, dict) else json.loads(x)}[t](v)

def resolve_constraints(rules: dict, request: dict) -> dict:
    req_c, out = request.get("constraints") or {}, {}
    for n, sp in rules["constraints"].items():
        for v in [req_c.get(n), *[request.get(k) for k in sp["request_keys"]], os.getenv(sp["env"]), sp["default"]]:
            if v not in (None, ""): out[n] = _cast(v, sp["type"]); break
    return out

def goal_weights(C: dict) -> dict:
    """Weighted cost-function weights (I-264). Explicit goal_weights win; otherwise derived smoothly from goals order (e.g. ['ctx','quality','speed'] -> {ctx: 4.0, quality: 2.0, speed: 1.0})."""
    if isinstance(C.get("goal_weights"), dict) and C["goal_weights"]:
        return {k: max(0.0, float(v)) for k, v in C["goal_weights"].items()}
    order = C.get("goals") or ["ctx", "quality", "speed"]
    ladder = (4.0, 2.0, 1.0, 0.5)
    return {g: ladder[i] if i < len(ladder) else 0.25 for i, g in enumerate(order)}

def firm_params(rules: dict, request: dict) -> set:
    named = set(_cast(request.get("firm") or [], "list"))
    return {n for n, sp in rules["params"].items() if n in named or named & set(sp["request_keys"])}

def _given(sp: dict, request: dict):
    for src, v in (("request", next((request[k] for k in sp["request_keys"] if request.get(k) not in (None, "")), None)), ("env", os.getenv(sp["env"])), ("default", sp["default"])):
        if v not in (None, ""): return _cast(v, sp["type"]), src
    return None, "none"

def _cands(n, dom, given, src, mode, explicit, key):
    lo, hi = key(n, dom[0]), key(n, dom[-1])
    g = None if given is None else key(n, given)
    if explicit: lo, hi = max(lo, key(n, explicit[0])), min(hi, key(n, explicit[1]))
    if n == "ctx" and src == "request" and g is not None:
        if mode == "UPPER": hi = min(hi, min((key(n, d) for d in dom if key(n, d) >= g), default=hi))
        else: lo = max(lo, g)
    elif explicit: pass
    elif g is not None and mode == "SET" and src != "default": return [given]
    elif g is not None and mode == "UPPER": hi = min(hi, g)
    elif g is not None and mode == "LOWER": lo = max(lo, g)
    return [d for d in dom if lo <= key(n, d) <= hi] or [min(dom, key=lambda d: abs(key(n, d) - (lo if g is None else g)))]

def _sigc(C: dict, fixed) -> str: return json.dumps([{k: v for k, v in C.items() if k != "mode"}, fixed], sort_keys=True, default=str)

def model_tags(meta: dict) -> set:
    return ({"mtp"} if meta.get("mtp") else set()) | ({"hybrid"} if meta.get("kv_layers") and meta["kv_layers"] < (meta.get("block_count") or 0) else set())

# --- Learned GPU Budget, Faults, Measured Corrections ---

def _sig() -> str:
    i = info()
    return hashlib.sha1(json.dumps([i["vram"], i["gtt"], i["mem_total"], i["tags"], i["kernel_cmdline"], RULES_PATH.read_text(), os.getenv("LLAMA_RESET_LEARNED")]).encode()).hexdigest()[:12]

KV_LINE = re.compile(r"KV buffer size\s*=\s*([\d.]+)\s*MiB")
KV_TOTAL = re.compile(r"(?:KV self size|llama_kv_cache\w*: size)\s*=\s*([\d.]+)\s*MiB")

def measure_kv(plan: dict, name: str, log: str) -> dict:
    est, p = plan.get("est", {}), plan.get("params", {})
    got = sum(float(x) for x in KV_LINE.findall(log)) or sum(float(x) for x in KV_TOTAL.findall(log)[-1:])
    if not (got and est.get("kv_gb")): print("[OPT] KV cache: no size in the load log - estimate not checked", flush=True); return {}
    kv, got = p.get("kv_cache_type") or "f16", got * 1048576 / GB
    d = _db(); e = d.setdefault(name, {})
    e["kv_ratio"] = round(max(0.2, min(float(e.get("kv_ratio") or 1.0) * got / est["kv_gb"], 2.0)), 3)
    e["kv_last"] = {"kv": kv, "ctx": p.get("ctx"), "measured_gb": round(got, 2), "estimated_gb": est["kv_gb"], "correction": e["kv_ratio"], "at": time.strftime("%Y-%m-%d %H:%M")}
    _save(d)
    print(f"""[OPT] KV cache measured {got:.2f} GB vs estimated {est["kv_gb"]} GB ({kv}, ctx {p.get("ctx")}) -> KV correction {e["kv_ratio"]}""", flush=True)
    return d[name]["kv_last"]

COMPUTE_FAIL = re.compile(r"failed to allocate (\w+) buffer of size (\d+)")
COMPUTE_LINE = re.compile(r"(\w+) compute buffer size\s*=\s*([\d.]+)\s*MiB")
FIT_BASE_GB, FIT_PER_256_GB = 1.0, 0.5

def measure_compute(plan: dict, name: str, log: str) -> dict:
    p, said = plan.get("params", {}), {k: int(v[-1]) for k in ("n_ctx", "n_ubatch") if (v := re.findall(rf"\b{k}\s*=\s*(\d+)", log))}
    ctx, ub = said.get("n_ctx") or int(p.get("ctx") or 0), said.get("n_ubatch") or int(p.get("ubatch_size") or 0)
    fail = [int(b) for dev, b in COMPUTE_FAIL.findall(log) if "cpu" not in dev.lower() and "host" not in dev.lower()]
    got = fail[-1] if fail else sum(float(x) * 1048576 for dev, x in COMPUTE_LINE.findall(log) if "cpu" not in dev.lower() and "host" not in dev.lower())
    if not (got and ctx and ub): return {}
    d = _db(); e = d.setdefault(name, {})
    e["compute_k"] = round(max(0.0, got - (FIT_BASE_GB + FIT_PER_256_GB * ub / 256) * GB) / (ctx * ub), 4)
    e["compute_last"] = {"measured_gb": round(got / GB, 2), "per_token_pair": e["compute_k"], "ctx": ctx, "ubatch": ub, "failed": bool(fail), "at": time.strftime("%Y-%m-%d %H:%M")}
    _save(d)
    print(f"""[OPT] compute buffer {"asked for (and refused)" if fail else "measured"}: {got / GB:.2f} GB at ctx {ctx}, ubatch {ub}""", flush=True)
    return e["compute_last"]

def kv_last(name: str) -> dict: return _learned(name).get("kv_last") or {}

def _db() -> dict:
    d = _json(LEARNED_PATH)
    if d.get("_sig") != _sig():
        d = {"_sig": _sig(), **({"_before": {"at": time.strftime("%Y-%m-%d %H:%M"), "learned": {k: v for k, v in d.items() if not k.startswith("_")}}} if len(d) > 1 else {})}
        LEARNED_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEARNED_PATH.write_text(json.dumps(d, indent=2))
    return d

def _save(d: dict):
    LEARNED_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEARNED_PATH.write_text(json.dumps(d, indent=2))

def _learned(name: str) -> dict:
    d = _db(); e = d.get(name, {})
    dirty = False
    if "pending" in e:
        # Cleanly drop stale pending markers across reboots without falsely poisoning bad_gpu_gb!
        p = e.pop("pending")
        if isinstance(p, list) and p[1] != _boot():
            dirty = True
    # Expire old-boot memory caps automatically so past OOM/config crashes never permanently break Core KV builds after a restart/update
    if e.get("bad_boot") and e.get("bad_boot") != _boot():
        e.pop("bad_gpu_gb", None)
        e.pop("bad_ram_gb", None)
        e.pop("bad_boot", None)
        dirty = True
    elif (e.get("bad_gpu_gb") or e.get("bad_ram_gb")) and not e.get("bad_boot"):
        e.pop("bad_gpu_gb", None)
        e.pop("bad_ram_gb", None)
        dirty = True
    if dirty:
        d[name] = e; _save(d)
    return e

def mark(name: str, event: str, gpu_gb: float = 0, key: str = "", ram_gb: float = 0):
    if not (gpu_gb or ram_gb): return
    d = _db(); e = d.setdefault(name, {})
    if event == "pending" and gpu_gb: e["pending"] = [gpu_gb, _boot()]
    else: e.pop("pending", None)
    if event == "ok":
        e["ok_gpu_gb"] = max(e.get("ok_gpu_gb", 0), gpu_gb)
        if gpu_gb >= e.get("bad_gpu_gb", 1e9): e.pop("bad_gpu_gb")
        if ram_gb >= e.get("bad_ram_gb", 1e9): e.pop("bad_ram_gb")
    if event == "bad": e["bad_gpu_gb"] = min(e.get("bad_gpu_gb", 1e9), gpu_gb); e["bad_boot"] = _boot()
    if event == "bad_host": e["bad_ram_gb"] = min(e.get("bad_ram_gb", 1e9), ram_gb); e["bad_boot"] = _boot()
    if event == "fault":
        e.setdefault("faults", {})[key] = e.get("faults", {}).get(key, 0) + 1
        bf = e.get("boot_faults", [None, 0])
        e["boot_faults"] = [_boot(), (bf[1] if bf[0] == _boot() else 0) + 1]
    _save(d)

def fault_steps(name: str) -> int:
    bf = _learned(name).get("boot_faults", [None, 0])
    return bf[1] if bf[0] == _boot() else 0

def forget(name: str = ""):
    d = _db()
    if name: d.pop(name, None)
    else: d = {"_sig": d["_sig"]}
    _save(d)

def _ratio_key(kv: str, fa: str, draft: bool) -> str: return f"""{kv}|{"off" if fa == "off" else "on"}{"|draft" if draft else ""}"""

def measure(plan: dict, name: str, gpu_delta_gb: float, rss_gb: float = 0):
    est, p = plan.get("est", {}), plan.get("params", {})
    got, want, field, what = (rss_gb, est.get("ram_gb"), "ram_ratio", "llama-server resident memory") if plan.get("unified") else (gpu_delta_gb, est.get("gpu_gb"), "gpu_ratio", "GPU-side load (sysfs VRAM+GTT delta)")
    if not (got > 0.2 and want): return
    key = _ratio_key(p.get("kv_cache_type"), p.get("flash_attn"), plan.get("draft"))
    d = _db(); r = d.setdefault(name, {}).setdefault(field, {})
    r[key] = round(max(0.7, min(r.get(key, 1.0) * got / want, 1.6)), 3)
    _save(d)

def fault_key(plan: dict) -> str:
    p = plan.get("params", {})
    return f"""{p.get("kv_cache_type")}|fa:{p.get("flash_attn")}|exp:{"+".join(plan.get("experiments", []))}"""

# --- Setup ---

def setup(meta: dict, request: dict, name: str = "") -> dict:
    rules = load_rules(); C = resolve_constraints(rules, request); mode = C["mode"].upper(); C["mode"] = mode
    if mode not in MODES: raise ValueError(f"mode must be one of {MODES}, got {mode}")
    fallback = rules.get("fault_ladder", [])[:fault_steps(name)] if name else []
    given = {n: _given(sp, request) for n, sp in rules["params"].items()}
    exps = enabled_experiments(rules, C.get("experiments", []) + (["spec_draft"] if (given.get("draft_model") or [None])[0] and "spec_draft" in rules.get("experiments", {}) else []) + fallback)
    if mode == "OFF": return {"mode": mode, "C": C, "rules": rules, "given": given, "exps": exps, "sigc": _sigc(C, None), "sig": json.dumps([C, {n: g[0] for n, g in given.items() if n != "ctx"}], sort_keys=True)}
    inf = info(); cfg = _merge(rules["rules"], set(inf["tags"]) | model_tags(meta), set(exps)); f = cfg["fit"]
    L, kvt, ko = meta.get("block_count"), meta.get("kv_bytes_per_token_f16"), rules["kv_order"]
    if given["kv_cache_type"][0] not in (None, *ko): raise ValueError(f"""kv_cache_type got {given["kv_cache_type"][0]!r}, must be one of {ko}""")
    fixed = {}
    for n, sp in rules["params"].items():
        if sp.get("tuned", True): continue
        v = given[n][0] if given[n][0] is not None else cfg["set"].get(n)
        fixed[n] = (max(1, int(inf["cores"] or 1) - 1) if ("cpu_only" in (inf.get("tags") or []) and int(inf["cores"] or 1) >= 4) else inf["cores"]) if v == "physical" else v
    s = {"mode": mode, "C": C, "rules": rules, "given": given, "info": inf, "cfg": cfg, "L": L, "kvt": kvt, "fixed": fixed, "exps": exps, "fallback": fallback}
    s["sigc"], s["room_gb"] = _sigc(C, fixed), float(request.get("_ram_room_gb") or 0)
    hc = meta.get("head_count"); s["heads"] = max(hc) if isinstance(hc, list) else (hc or 0)
    if not (L and kvt): return {**s, "cands": None, "sig": json.dumps([C, fixed, {n: g[0] for n, g in given.items()}], sort_keys=True, default=str)}
    slots = max(1, int(request.get("_slots") or 1))
    s["slots"], s["kv_pool"] = slots, str(request.get("kv_pool") or "").strip().lower()
    trained = (meta.get("context_length") or f["ctx_unknown_cap"]) * slots
    s["floors"] = dict(C.get("floors") or {})
    floor_ctx = int(s["floors"].get("ctx") or 0)
    dom = {"ctx": sorted({*range(f["ctx_min"], trained + 1, f["ctx_step"]), trained, *([given["ctx"][0]] if given["ctx"][0] and given["ctx"][0] <= trained else []), *([floor_ctx] if 0 < floor_ctx <= trained else [])}), "ngl": list(range(L + 2)) if (f["gpu_frac"] or f["gtt_frac"] or int(inf.get("probed_gpu_bytes") or 0) > 0) else [0], "kv_cache_type": ko,
           "ubatch_size": [u for u in rules["ubatch_candidates"] if u <= f["max_ubatch"]] or [min(rules["ubatch_candidates"])]}
    for n in dom:
        if n in cfg["allow"]: dom[n] = [d for d in dom[n] if d in cfg["allow"][n]] or dom[n]
        dom[n] = [d for d in dom[n] if d not in cfg["deny"].get(n, [])] or dom[n]
    key, explicit = (lambda n, x: ko.index(x) if n == "kv_cache_type" else x), C.get("bounds") or {}
    s["firm"] = firm_params(rules, request)
    if given["ctx"][0] and given["ctx"][1] == "request" and mode != "UPPER": s["floors"].setdefault("ctx", given["ctx"][0])
    s["cands"] = {n: [given[n][0]] if n in s["firm"] and given[n][1] == "request" else _cands(n, dom[n], *given[n], mode, explicit.get(n), key) for n in dom}
    if "ctx" in s["firm"] and given["ctx"][1] == "request" and given["ctx"][0] > trained: s["firm_note"] = f"""context {given["ctx"][0]} is beyond the model's trained {trained // slots} per request: used as asked"""
    s["sig"] = json.dumps([C, fixed, {n: [c[0], c[-1]] for n, c in s["cands"].items() if n != "ctx"}], sort_keys=True)
    return s

def satisfies(cur: dict, s: dict) -> bool:
    c = s.get("cands")
    if cur.get("mode") == "OFF" or s["mode"] == "OFF" or c is None: return cur.get("sig") == s["sig"]
    p, g = cur["params"], s["given"]["ctx"][0]
    ngl_ok = p.get("ngl") is None or p.get("ngl") in c["ngl"] or (p.get("ngl") == 99 and s["L"] + 1 in c["ngl"])
    ctx_ok = g is None or (p.get("ctx") or 0) >= g if "ctx" in s.get("firm", ()) else g is None or s["mode"] == "ON" or (p.get("ctx") or 0) >= g or cur.get("want_ctx") == g
    return cur.get("sigc") == s["sigc"] and ngl_ok and ctx_ok and p.get("kv_cache_type") in c["kv_cache_type"] and p.get("ubatch_size") in c["ubatch_size"]

# --- Plan: Hard Floors first, then Athene-compatible Weighted Cost Function (I-264) ---

def _score_candidate(ctx: int, kv: str, ub: int, L: int, b: int, log_lo: float, log_span: float, slow: float, ubatch_bonus: float, best_ub_mult: float, pen: dict, max_pen: float, weights: dict) -> float:
    """Lower cost wins (same convention as Athene's CostFunction). Context uses log2 diminishing returns; KV quality loss stays on its true fractional scale (so q8_0's 0.01 loss never outweighs kicking transformer layers onto CPU)."""
    ctx_cost = (1.0 - (math.log2(max(ctx, 1)) - log_lo) / log_span) if log_span > 0 else 0.0
    qual_cost = pen.get(kv, 0.0) * 4.0
    speed_ratio = (L / max(b + (L - b) * slow, 1e-12)) * ((1.0 + ubatch_bonus * math.log2(max(ub, 128) / 128.0)) / best_ub_mult)
    speed_cost = max(0.0, 1.0 - min(1.0, speed_ratio))
    return weights.get("ctx", 0.0) * ctx_cost + weights.get("quality", 0.0) * qual_cost + weights.get("speed", 0.0) * speed_cost

def plan(model_bytes: int, meta: dict, s: dict, name: str) -> dict:
    C, rules, given = s["C"], s["rules"], s["given"]
    if s["mode"] == "OFF": return {"mode": "OFF", "model": name, "goals": C["goals"], "experiments": s["exps"], "params": {n: g[0] for n, g in given.items()}, "est": {}, "fits": None, "rules": [], "env": {}, "args": [], "drop": [], "payload": {}, "features": {}, "sig": s["sig"], "notes": ["optimizer OFF - given values used as-is"]}
    f, inf, L, kvt, c, cfg = s["cfg"]["fit"], s["info"], s["L"], s["kvt"], s["cands"], s["cfg"]
    weights, floors = goal_weights(C), s.get("floors") or {}
    out = {"mode": s["mode"], "model": name, "goals": C["goals"], "goal_weights": weights, "floors": floors, "experiments": s["exps"], "rules": cfg["ids"], "env": {k: (None if v is None else os.environ.get(k, v)) for k, v in cfg["env"].items()}, "args": cfg["args"], "drop": cfg["drop"], "payload": cfg["payload"], "features": cfg["features"], "sig": s["sig"], "notes": [*([f"""set by the request, not tuned: {", ".join(sorted(s["firm"]))}"""] if s.get("firm") else []), *([s["firm_note"]] if s.get("firm_note") else [])], "fits": None, "est": {}, "shortfall": None}
    if c is None: return {**out, "params": {**{n: g[0] for n, g in given.items()}, **s["fixed"]}, "notes": ["no gguf metadata - nothing optimized, given values used"]}

    share = 1 / max(C["models_expected"], 1)
    eff_gpu_frac = float(f["gpu_frac"] or (0.92 if int(inf.get("probed_gpu_bytes") or 0) > 0 else 0.0))
    vram_b = inf["vram"] * eff_gpu_frac * share
    host_b = (inf["mem_total"] - C["reserve_gb"] * GB) * share
    probed = int(inf.get("probed_gpu_bytes") or 0)
    if probed and (not inf.get("apu") or probed > inf["vram"] * 1.1 or not f["gtt_frac"]):
        # Derive GPU ceiling directly from empirical driver probe (llama-server --list-devices) even if static rules did not set gpu_frac
        gpu_b = min(probed * eff_gpu_frac, host_b + vram_b) * share
        out["notes"].append(f"""GPU ceiling probed ({probed / GB:.1f} GB via {inf.get("probed_gpu_source", "probe")})""")
    else:
        gtt_cap = f.get("gtt_ram_cap")
        gtt_eff = min(inf["gtt"], inf.get("ttm_limit") or inf["gtt"], (gtt_cap * inf["mem_total"]) if gtt_cap else inf["mem_total"])
        gpu_b = min(vram_b + gtt_eff * f["gtt_frac"] * share, host_b + vram_b)
    if EXTERNAL["gpu_gb"] or EXTERNAL["ram_gb"]:
        gpu_b, host_b, vram_b = max(0.0, gpu_b - EXTERNAL["gpu_gb"] * GB), max(0.0, host_b - EXTERNAL["ram_gb"] * GB), min(vram_b, max(0.0, gpu_b - EXTERNAL["gpu_gb"] * GB))
        out["notes"].append(f"""budgets reduced by {EXTERNAL["gpu_gb"]} GB GPU and {EXTERNAL["ram_gb"]} GB RAM held by {EXTERNAL["why"]}""")
    if C.get("budget_gb"):
        # Cap total host RAM without double-taxing gpu_b below what still fits in host_b + vram_b
        host_b = min(host_b, C["budget_gb"] * GB)
        gpu_b = min(gpu_b, host_b + vram_b)
    if not f.get("unified") and GPU_ROOM["gb"] is not None and GPU_ROOM["gb"] * GB < gpu_b:
        gpu_b = max(0.0, GPU_ROOM["gb"] * GB); vram_b = min(vram_b, gpu_b)
        out["notes"].append(f"""GPU budget {GPU_ROOM["gb"]:.1f} GB: what the GPU has free now""")
    if s.get("room_gb") and s["room_gb"] * GB < host_b:
        # On Windows APUs, GlobalMemoryStatusEx.ullAvailPhys excludes reclaimable working sets & WSL2/WDDM standby;
        # when Windows has virtual commit headroom + probed WDDM GPU heap, do not strangle GPU offload down to ngl=0!
        win_floor_b = 0.0
        if os.name == "nt" and inf.get("apu") and gpu_b > 0:
            # Windows auto-expands system-managed pagefiles and trims idle working sets on demand (just like Ollama);
            # trust the empirically probed WDDM shared GPU heap (`gpu_b`) rather than clamping to pre-trim ullAvailPhys / ullAvailPageFile!
            win_floor_b = min(gpu_b + 0.8 * GB, max(0.0, inf["mem_total"] - 2.0 * GB))
        if win_floor_b > s["room_gb"] * GB:
            host_b = min(host_b, win_floor_b)
            out["notes"].append(f"""Windows WDDM budget {host_b / GB:.1f} GB (phys free {s["room_gb"]:.1f} GB; Windows trims idle working sets into WDDM shared heap)""")
        else:
            host_b = s["room_gb"] * GB
            out["notes"].append(f"""system-RAM budget {s["room_gb"]:.1f} GB: what this server could be given now""")
    learned = _learned(name)
    if bad := learned.get("bad_gpu_gb"):
        gpu_b = min(gpu_b, (bad - f["bad_margin_gb"]) * GB); vram_b = min(vram_b, gpu_b)
        out["notes"].append(f"GPU budget capped at {gpu_b / GB:.1f} GB by an earlier memory failure")
    if bad_ram := learned.get("bad_ram_gb"):
        host_b = min(host_b, (bad_ram - f["bad_margin_gb"]) * GB)
        out["notes"].append(f"system-RAM budget capped at {host_b / GB:.1f} GB by an earlier OOM kill")
    if s.get("fallback"): out["notes"].append(f"""{fault_steps(name)} GPU fault(s) this boot - fault_ladder applied: {", ".join(s["fallback"])}""")

    wl, kf, pen, slow, ko = model_bytes / (L + 1), rules["kv_factor"], rules["kv_penalty"], f["cpu_layer_slowdown"], rules["kv_order"]
    fa_set, ratios, ram_ratios, kv_r, draft = s["fixed"].get("flash_attn") or "auto", learned.get("gpu_ratio", {}), learned.get("ram_ratio", {}), float(learned.get("kv_ratio") or 1.0), "exp_mtp_spec" in cfg["ids"]
    comp_k = float(learned.get("compute_k") or 0.0)
    out.update(unified=bool(f.get("unified")), draft=draft)
    fa = lambda kv: "off" if fa_set == "off" and kv in rules["full_precision_kv"] else "on"
    def ram(gpu, host, kv): return (host + gpu) * ram_ratios.get(_ratio_key(kv, fa(kv), draft), 1.0) if f.get("unified") else host + max(0, gpu - vram_b)
    sw, full_l, swa_l = int(meta.get("sliding_window") or 0), meta.get("full_kv_layers"), meta.get("swa_layers")
    eff_ctx = (lambda ctx: (full_l * ctx + swa_l * min(ctx, sw * s.get("slots", 1))) / (full_l + swa_l)) if (sw > 0 and full_l is not None and swa_l is not None and (full_l + swa_l) > 0) else (lambda ctx: ctx)
    kv_gb = lambda ctx, kv: kvt * kf[kv] * eff_ctx(ctx) * (1 + f.get("draft_kv_frac", 0)) * kv_r
    def cost(ctx, kv, ub, ng):
        lay, b = wl + kv_gb(ctx, kv) / L, min(ng, L)
        base_c = (f["compute_base_gb"] + f["compute_per_256_gb"] * ub / 256 + f.get("gpu_extra_gb", 0)) * GB
        comp = max(base_c + (s["heads"] * ub * ctx * 4 * f.get("fa_off_factor", 2.0) if fa(kv) == "off" else 0), base_c + comp_k * ub * ctx)
        gpu = ((comp if ng else 0) + b * lay + (wl if ng > L else 0)) * ratios.get(_ratio_key(kv, fa(kv), draft), 1.0)
        return gpu, f["host_overhead_gb"] * GB + (L - b) * lay + (0 if ng > L else wl), lay, b

    # Hard floors: never traded. Binary-search ctx per (kv, ub, ng) because memory is monotonically increasing in ctx while cost is monotonically decreasing (100x+ faster on 262K multi-slot grids, mathematically identical).
    ctx_floor = int(floors.get("ctx") or 0)
    kv_floor_idx = ko.index(floors["kv"]) if floors.get("kv") in ko else 0
    ngl_floor = int(floors.get("ngl") or 0)
    ctx_lo, ctx_hi = min(c["ctx"]), max(c["ctx"])
    log_lo = math.log2(max(ctx_lo, 1))
    log_span = math.log2(max(ctx_hi, 1)) - log_lo if ctx_hi > ctx_lo else 0.0
    max_pen = max(pen.values()) or 0.08
    best_ub_mult = 1.0 + f["ubatch_bonus"] * math.log2(1024.0 / 128.0)
    ctx_ok = [x for x in c["ctx"] if x >= ctx_floor]
    kv_ok = [kv for kv in c["kv_cache_type"] if ko.index(kv) >= kv_floor_idx]
    ng_ok = [ng for ng in c["ngl"] if ng >= ngl_floor]

    best, per = None, {}   # lower score wins
    if ctx_ok:
        n_ctx = len(ctx_ok)
        for kv in kv_ok:
            for ub in c["ubatch_size"]:
                for ng in ng_ok:
                    g0, h0, _, b0 = cost(ctx_ok[0], kv, ub, ng)
                    if g0 > gpu_b or ram(g0, h0, kv) > host_b: continue
                    lo, hi, best_g, best_h, best_b = 0, n_ctx - 1, g0, h0, b0
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        gm, hm, _, bm = cost(ctx_ok[mid], kv, ub, ng)
                        if gm <= gpu_b and ram(gm, hm, kv) <= host_b: lo, best_g, best_h, best_b = mid, gm, hm, bm
                        else: hi = mid - 1
                    ctx = ctx_ok[lo]
                    sc = _score_candidate(ctx, kv, ub, L, best_b, log_lo, log_span, slow, f["ubatch_bonus"], best_ub_mult, pen, max_pen, weights)
                    cand = (sc, -ctx, -ng, ctx, kv, ub, ng, best_g, best_h)
                    if best is None or cand < best: best = cand
                    if kv not in per or cand < per[kv]: per[kv] = cand

    out["fits"] = best is not None
    out["choices"] = [{"kv": kv, "ctx": x[3], "ngl": x[6], "of_layers": L, "gpu_gb": round(x[7] / GB, 2), "ram_gb": round(ram(x[7], x[8], kv) / GB, 2), "kv_gb": round(kv_gb(x[3], kv) / GB, 2), "quality_loss": pen[kv], "cost": round(x[0], 4), "chosen": best is not None and x[3:7] == best[3:7]} for kv, x in sorted(per.items(), key=lambda i: -ko.index(i[0]))]

    if best is None:
        over = lambda t: max(0.0, t[4] - gpu_b) + max(0.0, ram(t[4], t[5], t[1]) - host_b)
        ctx_pool = [x for x in c["ctx"] if x >= ctx_floor][:1] or c["ctx"][:1]
        kv_pool = [x for x in c["kv_cache_type"] if ko.index(x) >= kv_floor_idx] or c["kv_cache_type"]
        ng_pool = [x for x in c["ngl"] if x >= ngl_floor] or c["ngl"]
        ctx, kv, ub, ng, gpu, host = min(((ctx, kv, ub, ng, *cost(ctx, kv, ub, ng)[:2]) for ctx in ctx_pool for kv in kv_pool for ub in c["ubatch_size"][:1] for ng in ng_pool), key=lambda t: (0 if (t[3] > 0 and t[4] <= gpu_b) else 1, over(t), -t[3]))
        best = (float("inf"), -ctx, -ng, ctx, kv, ub, ng, gpu, host)
        ram_need = ram(gpu, host, kv)
        gpu_over, ram_over = round(max(0.0, gpu - gpu_b) / GB, 2), round(max(0.0, ram_need - host_b) / GB, 2)
        suggestions = []
        if kv in rules["full_precision_kv"] and kv_floor_idx < ko.index(kv): suggestions.append("lower KV precision to q8_0")
        if EXTERNAL["ram_gb"] or EXTERNAL["gpu_gb"]: suggestions.append(f"""free memory held by {EXTERNAL["why"]}""")
        suggestions.append("fewer requests at once or a smaller context floor")
        out["shortfall"] = {"gpu_over_gb": gpu_over, "ram_over_gb": ram_over, "floors": floors, "suggestions": suggestions}
        out["notes"].append(f"""WARNING: floors do not fit estimated budgets (GPU +{gpu_over} GB, RAM +{ram_over} GB) - try: {"; ".join(suggestions)}""")

    sc, _, _, ctx, kv, ub, ng, gpu, host = best
    p = {**{n: g[0] for n, g in given.items()}, **s["fixed"], "ctx": ctx, "ngl": 99 if ng > L else ng, "kv_cache_type": kv, "ubatch_size": ub}
    p["batch_size"] = max(p.get("batch_size") or 0, ub)
    if kv not in rules["full_precision_kv"] and p.get("flash_attn") == "off": p["flash_attn"] = "on"; out["notes"].append("quantized KV needs flash attention - forced flash_attn=on")
    if "ngl" in cfg["drop"]: out["notes"].append(f"""experiment llama_fit: -ngl not passed (planner would have used {p["ngl"]})""")
    faults = learned.get("faults", {}).get(fault_key({"params": p, "experiments": s["exps"]}))
    if faults: out["notes"].append(f"{faults} GPU fault(s) recorded earlier with this kv/fa/experiment combination")
    return {**out, "params": p, "bounds": {n: [x[0], x[-1]] for n, x in c.items()}, "est": {"ctx": ctx, "kv": kv, "ngl": ng, "cost": round(sc, 4) if math.isfinite(sc) else None, "gpu_gb": round(gpu / GB, 2), "host_gb": round(host / GB, 2), "ram_gb": round(ram(gpu, host, kv) / GB, 2), "gpu_budget_gb": round(gpu_b / GB, 2), "host_budget_gb": round(host_b / GB, 2), "weights_gb": round(model_bytes / GB, 2), "kv_gb": round(kv_gb(ctx, kv) / GB, 2), "kv_checked": "kv_ratio" in learned, "kv_correction": kv_r}}

def cli_args(plan: dict) -> list:
    out, drop = [], set(plan.get("drop", []))
    for n, sp in load_rules()["params"].items():
        v = plan["params"].get(n)
        if n not in drop and v not in (None, ""): out += [x for fl in sp["flags"] for x in (fl, str(v))]
    return out + list(plan.get("args", []))

def experiments_status(listed: list = None) -> dict:
    rules = load_rules()
    on = enabled_experiments(rules, listed if listed is not None else resolve_constraints(rules, {}).get("experiments", []))
    return {"enabled": on, "how": "env LLAMA_EXPERIMENTS=name,-name (or request constraints.experiments)", "registry": rules.get("experiments", {})}

async def startup(models: list, server_bin: str = ""):
    """Probes node hardware (including real GPU allocatable ceiling via llama-server --list-devices), indexes models, writes node_profile.json, and checks GPU kernel targets."""
    global _MODELS
    rules = load_rules()
    if str(os.getenv("LLAMA_OPTIMIZE") or rules["constraints"]["mode"]["default"]).upper() == "OFF":
        print("[OPT] startup: LLAMA_OPTIMIZE=OFF - optimizer disabled"); return
    inf = info(True); exps = enabled_experiments(rules, resolve_constraints(rules, {}).get("experiments", []))
    probe = probe_gpu_heap(server_bin)
    if probe.get("total_bytes"):
        print(f"""[OPT] GPU allocatable heap probed: {probe["total_bytes"] / GB:.1f} GB ({probe["source"]})""", flush=True)
    cfg = _merge(rules["rules"], set(inf["tags"]), set(exps))
    _MODELS = [{"name": m["name"], "size_gb": round(m["size"] / GB, 1), "arch": m["meta"].get("general.architecture"), "layers": m["meta"].get("block_count"), "kv_layers": m["meta"].get("kv_layers"), "ctx_train": m["meta"].get("context_length"), "params_b": m["meta"].get("params_b"), "bpw": m["meta"].get("bpw"), "file_type": m["meta"].get("file_type"), "tags": sorted(model_tags(m["meta"]))} for m in models]
    env = {k: os.environ.get(k) for k in rules["report_env"]}
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps({"info": inf, "rules": cfg["ids"], "experiments": exps, "env": env, "models": _MODELS}, indent=2))
    print("[OPT] node:", inf["cpu"], "| cores", inf["cores"], "| RAM", round(inf["mem_total"] / GB, 1), "GB | VRAM", round(inf["vram"] / GB, 1), "GB | GTT", round(inf["gtt"] / GB, 1), "GB | backend", inf["backend"])
    print("[OPT] rules matched:", cfg["ids"], "| experiments:", exps)
    print("[OPT] GPU kernels:", gpu_check({**os.environ, **node_env()}) or "ok", flush=True)
