"""core/modules.py - what this node can do is whatever modules are active. A module is a folder: module.json (what it provides, its drivers, its settings and which of them must be decided before install, data-only adapters) and optionally module.py (setup(ctx), for anything data cannot say). None is required: with nothing active the node still reports what it is and can install anything that fits.
Each module is in one state, and a manager can see all of them before deciding anything:
  blocked      no driver fits this machine (why, and what would solve it)
  installable  a driver fits; "decide" lists what must be chosen first; POST /modules/<name>/install starts it from afar
  installed    ready, not active
  active       its capabilities are on offer
modules/ ships with the code; node.json "module_dirs" adds more. "always": true marks modules with nothing to install (the node's own tools).
The capability registry answers "who can do this, for this model" - the only question the portal needs answered."""
import sys, json, time, types, inspect, importlib
from pathlib import Path
from core import settings, hardware, journal, jobs, drivers, services, contract
from core.adapters import WorkerAdapter

ALL: dict = {}        # name -> {"dir", "spec", "active", "error"}
ADAPTERS: dict = {}   # adapter name -> Adapter
ASSET_KINDS: dict = {}   # kind -> what its module registered (Ctx.add_asset_kind)
WATCHERS: list = []   # fn() after each activation
_CACHE = {"t": 0.0, "models": []}
_APP: dict = {"app": None}

def _active_path() -> Path: return settings.STATE / "active_modules.json"

class Ctx:
    """What a module's setup() gets."""
    settings, hardware, journal = settings, hardware, journal
    def __init__(self, name: str, folder: Path): self.name, self.dir = name, folder
    def cfg(self, path: str = "", default=None): return settings.get(f"{self.name}.{path}" if path else self.name, default)
    def add_adapter(self, a): ADAPTERS[a.name] = a
    def add_asset_kind(self, kind: str, spec: dict): ASSET_KINDS[kind] = {**spec, "module": self.name}   # a kind of thing this module lets a manager make, change and remove here (core/api.py /assets): {"label", "about", "fields": [what one is made of], "list", "set", "remove": async fn(request, name)}
    def add_router(self, r):
        if _APP["app"]: _APP["app"].router.routes[0:0] = r.routes
    def bin(self, name: str) -> str: return drivers.state(self.name).get("provides", {}).get(name, "")

def discover():
    for root in [settings.HOME / "modules", *[Path(p) for p in settings.owner("module_dirs", [])]]:
        for f in sorted(root.glob("*/module.json")):
            spec = json.loads(f.read_text())
            ALL[spec.get("name", f.parent.name)] = {"dir": f.parent, "spec": spec, "active": False, "error": ""}
    for name, m in ALL.items():
        settings.add_defaults(name, m["spec"].get("defaults", {}))
        if isinstance(m["spec"].get("contract"), dict):
            for cap, entry in m["spec"]["contract"].items(): contract.add(cap, entry)

def wanted() -> list: return list(dict.fromkeys([*(n for n, m in ALL.items() if m["spec"].get("always")), *settings.owner("modules", []), *(json.loads(_active_path().read_text()) if _active_path().exists() else [])])) # What should be active: what needs nothing, what the owner lists, and what was activated here before.

def _ready(name: str) -> bool: return not ALL[name]["spec"].get("drivers") or bool(drivers.state(name)) or drivers.adopt(name, ALL[name]["spec"])

def state_of(name: str) -> str:
    m = ALL[name]
    if m["active"]: return "active"
    if _ready(name): return "installed"
    return "installable" if drivers.choose(m["spec"]) else "blocked"

def describe(name: str) -> dict:
    m, st = ALL[name], drivers.state(name)
    d = {"name": name, "label": m["spec"].get("label", name), "state": state_of(name), "provides": m["spec"].get("provides", []), "needs": m["spec"].get("needs", []), "settings": {k: {**v, "value": settings.get(f"{name}.{k}")} for k, v in m["spec"].get("settings", {}).items()}, "error": m["error"], "credits": st.get("credits") or m["spec"].get("credits")}
    if st: d["installed"] = {k: st.get(k) for k in ("driver", "options", "t", "sources")}
    if m["spec"].get("drivers"): d["plan"] = drivers.plan(name, m["spec"])
    return d

def view() -> list: return [describe(n) for n in ALL]

def activate(name: str) -> dict:
    """Loads one module and what it needs first. A module not yet installed answers why, and what installing it would take: nothing half-loaded."""
    if name not in ALL: raise ValueError(f"no module {name!r} - known: {sorted(ALL)}")
    m = ALL[name]
    if m["active"]: return describe(name)
    if not _ready(name): raise ValueError(f"{name} is {state_of(name)}: POST /modules/{name}/install first")
    for dep in m["spec"].get("needs", []): activate(dep)
    for key, a in (settings.get(f"{name}.adapters", {}) or {}).items():
        if isinstance(a, dict) and a.get("enabled", True): ADAPTERS[key] = WorkerAdapter(key, name)
    if (m["dir"] / "module.py").exists():
        if str(settings.HOME) not in sys.path: sys.path.insert(0, str(settings.HOME))
        r = importlib.import_module(f"""modules.{m["dir"].name}.module""").setup(Ctx(name, m["dir"]))
        if inspect.isawaitable(r): jobs.spawn(r)   # a module's slower startup work runs beside the node's own
    m["active"], m["error"] = True, ""
    journal.event("module.active", module=name)
    for fn in WATCHERS: fn()
    print(f"[MODULE] {name} active", flush=True)
    return describe(name)

def remember_active(name: str, on: bool = True):
    cur = set(json.loads(_active_path().read_text()) if _active_path().exists() else [])
    _active_path().write_text(json.dumps(sorted(cur | {name} if on else cur - {name})))

async def deactivate(name: str) -> dict:
    """Its capabilities stop being offered and its services stop, now. Its files stay."""
    for a in [a for a in ADAPTERS.values() if getattr(a, "owner", None) == name]: ADAPTERS.pop(a.name)
    for k in [k for k, v in ASSET_KINDS.items() if v["module"] == name]: ASSET_KINDS.pop(k)   # what it let a manager make is no longer offered either
    for s in [s for s in services.REG.values() if s.owner == name and s.running()]: await s.stop(f"module {name} deactivated")
    ALL[name]["active"] = False
    remember_active(name, False)
    journal.event("module.inactive", module=name)
    return describe(name)

# --- Capabilities and models ---

def _model_caps() -> dict:
    """{capability: {adapter names}} from what each listed model says it can do (a llama model with its projector sees): a capability one model lists belongs to its adapter, so the node never lists a model for work it then refuses to plan or run."""
    out = {}
    for m in models():
        for c in m.get("capabilities", []): out.setdefault(c, set()).add(m["adapter"])
    return out

def capabilities() -> dict:
    """{capability: [adapter names]}, for active adapters: what each adapter declares, and what any of its models lists. This is what a portal connection learns the node can do now."""
    out = {}
    for a in ADAPTERS.values():
        for c in [*a.capabilities, *a.spec.get("info", {}), *a.spec.get("actions", {})]: out.setdefault(c, []).append(a.name)
    for c, names in _model_caps().items(): out[c] = [*out.get(c, []), *sorted(n for n in names if n not in out.get(c, []))]
    return out

def could() -> dict:
    """{capability: [{"module", "state", "decide"}]} for what is not on offer yet: what this node could do if a manager asks, and what that would take."""
    on, out = capabilities(), {}
    for n, m in ALL.items():
        if m["active"]: continue
        st = state_of(n)
        for c in m["spec"].get("provides", []):
            if c not in on: out.setdefault(c, []).append({"module": n, "state": st, **({"decide": drivers.choose(m["spec"]) and drivers.judge(drivers.choose(m["spec"]))["decide"]} if st == "installable" else {})})
    return out

def models(capability: str = "", refresh: bool = False) -> list:
    """Every model every active adapter can serve, one list. Reads files only. Briefly cached: a listing is often asked for many times per page."""
    if refresh: _CACHE["st"] = 0
    if refresh or time.time() - _CACHE["t"] > 5: _CACHE.update(t=time.time(), models=[{"modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(m.get("mtime", 0))), "details": {"format": m.get("format", "")}, **m, "adapter": a.name} for a in ADAPTERS.values() for m in a.models()])
    return [m for m in _CACHE["models"] if not capability or capability in m.get("capabilities", [])]

def stale(): _CACHE.update(t=0, st=0)   # the next listing is read again: a setting that changes what a model can do (its capabilities, its projector) shows at once

def _import(name: str):
    if str(settings.HOME) not in sys.path: sys.path.insert(0, str(settings.HOME))
    return importlib.import_module(f"""modules.{ALL[name]["dir"].name}.module""")

def _standby_of(name: str) -> list:
    """What one installed, inactive module would serve: its table adapters' listings, and its module.py's standby() for an adapter it makes itself. Reads files only: nothing is set up or started."""
    m, opts = ALL[name], (drivers.state(name) or {}).get("options", {})
    out = []
    for key, spec in (settings.get(f"{name}.adapters", {}) or {}).items():
        if not isinstance(spec, dict) or not spec.get("enabled", True): continue
        a = types.SimpleNamespace(spec=spec, capabilities={k: v for k, v in spec.get("capabilities", {}).items() if drivers.when(v, opts)})
        a._listings = lambda a=a: WorkerAdapter._listings(a)
        out += [{**x, "adapter": key} for x in WorkerAdapter.models(a)]
    if (m["dir"] / "module.py").exists() and hasattr(mod := _import(name), "standby"): out += [{"adapter": name, **x} for x in mod.standby()]
    return [{**x, "standby": name} for x in out]

def standby(capability: str = "") -> list:
    """Models of the programs installed here but not active: offered so a manager can pin them or plan for them, each marked with the module that would have to be active ("standby"). A module whose listing fails is left out and said in the log."""
    if time.time() - _CACHE.get("st", 0) > 5:
        found = []
        for n in [n for n, m in ALL.items() if not m["active"] and m["spec"].get("provides") and _ready(n)]:
            try: found += _standby_of(n)
            except Exception as e: print(f"[MODULE] {n}: its models could not be listed while it is off: {type(e).__name__}: {e}", flush=True)
        _CACHE.update(st=time.time(), standby=found)
    return [m for m in _CACHE["standby"] if not capability or capability in m.get("capabilities", [])]

def waking(capability: str, model: str) -> str:
    """The inactive module that holds this model, when the node is to start such a module for work that names it (modules.activate_on_call); "" otherwise."""
    if not model or not settings.get("modules.activate_on_call", True): return ""
    tag = lambda n: n if ":" in n else f"{n}:latest"
    return next((m["standby"] for m in standby(capability) if tag(m["name"]) == tag(model)), "")

def resolve(capability: str, model: str = "", adapter: str = ""):
    """The adapter for one request: named outright; else the one holding this model; else node policy (defaults.<capability>); else the only or first one able."""
    listed = _model_caps().get(capability, set())
    able = [a for a in ADAPTERS.values() if capability in a.capabilities or a.name in listed]   # a model's own capabilities count: a llama model that sees is planned and run for vision like the adapter's declared ones
    if not able: return None
    if adapter: return next((a for a in able if a.name == adapter), None)
    if model:
        tag = lambda n: n if ":" in n else f"{n}:latest"
        hit = next((m for m in models(capability) if tag(m["name"]) == tag(model)), None) or next((m for m in models(capability, refresh=True) if tag(m["name"]) == tag(model)), None)
        if hit: return ADAPTERS[hit["adapter"]]
    own = [a for a in able if a.name != "remote"] or able   # with no model named, this machine's own programs before the one that passes work on to other machines (it needs a model naming where to send it)
    return next((a for a in able if a.name == settings.get(f"defaults.{capability}")), None) or (own[0] if not model or len(able) == 1 else None)