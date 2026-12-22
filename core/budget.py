"""core/budget.py - the node's memory as one account shared by every service, instead of each engine assuming it owns the machine.
A lease is what a running or starting service holds: its estimate until it is up, what it was measured to hold after that. fits() says whether a new load can go ahead and, if not, which idle services would have to go first.
node.json "resources": {"mode": "full" | "carve", "reserve_gb": kept for the OS, "carve_gb": kept for things this node does not control (the portal itself on the machine that hosts it, a desktop, other containers)}. Only "full" assumes everything else on the machine is Magpie's. All three are node settings a manager can set (core/plan.py CORE)."""
import fnmatch, os, time
from core import settings, hardware

FOCUS: dict = {}   # model or service name -> {"by", "since"}: a person's current main focus (a portal's Prepare), kept loaded and never made to give way until let go
LEASES: dict = {}   # service name -> {"ram_gb", "gpu_gb", "keep", "role_keep", "stay", "model", "measured", "why"}
JITTER_GB = 0.25   # OS MemAvailable naturally fluctuates by ~50-200 MB between need() and fits()

def reserve_gb() -> float:
    r = settings.get("resources", {}) or {}
    default_res = 1.0 if os.name == "nt" else 2.5
    return float(r.get("reserve_gb", default_res)) + (float(r.get("carve_gb", 4)) if r.get("mode") == "carve" else 0.0)

def kept(name: str, model: str = "") -> str:
    """Why a service stays loaded ("" when nothing asks it to): its model or service name matches scheduler.keep (globs), or its model is a member on this node of a pool set to keep its members loaded (pools.<name>.keep).
    A service that stays is never stopped to make room for other work, nor for being idle; it stops by hand, for an update, for work that runs alone, or to restart in a new configuration."""
    if (f := FOCUS.get(model or "") or FOCUS.get(name)): return f"""the focus of {f["by"]} (Prepare) until let go"""
    for p in settings.get("scheduler.keep", []) or []:
        if fnmatch.fnmatch(model or "", p) or fnmatch.fnmatch(name, p): return f"scheduler.keep {p}"
    return next((f"pool~{n} keeps its members loaded" for n, pl in (settings.get("pools", {}) or {}).items() if pl.get("keep") and any(not c.get("source") and c.get("model") == model and c.get("enabled", True) for c in pl.get("candidates", []))), "")

def lease(name: str, ram_gb: float, gpu_gb: float = 0.0, keep: bool = False, why: str = "", model: str = "", whole: bool = False):
    """whole: it was given everything this machine can free, and runs alone."""
    stay = kept(name, model)
    LEASES[name] = {
        "ram_gb": float(ram_gb), "gpu_gb": float(gpu_gb),
        "role_keep": bool(keep), "keep": bool(keep) or bool(stay),
        "stay": stay, "model": str(model or ""),
        "measured": False, "why": why, "whole": whole,
    }

def measured(name: str, ram_gb: float, gpu_gb: float = 0.0):
    if name in LEASES: LEASES[name].update(ram_gb=float(ram_gb), gpu_gb=float(gpu_gb), measured=True)

def release(name: str): LEASES.pop(name, None)

def focus(model: str, service: str, by: str, on: bool = True):
    """A model held as someone's main focus (on) or let go: a running service of it stays (not stopped for room or for being idle) while held.
    Releasing focus cleanly clears FOCUS and recomputes every lease's stay/keep without wiping role_keep (e.g. llama:decide)."""
    if on:
        key = model or service
        if key: FOCUS[key] = {"by": by or "someone", "since": time.time()}
        if service in LEASES:
            m = LEASES[service].get("model") or model
            if m and not LEASES[service].get("model"): LEASES[service]["model"] = m
            st = kept(service, m)
            LEASES[service].update(stay=st, keep=bool(st) or bool(LEASES[service].get("role_keep")))
        return
    # Release matching focus entries (empty model = release every focus entry)
    for k in [k for k, v in list(FOCUS.items()) if (not model or k == model) and (not by or v.get("by") == by)]:
        FOCUS.pop(k, None)
    for name, l in LEASES.items():
        m = l.get("model") or ""
        st = kept(name, m)
        l["stay"] = st
        l["keep"] = bool(st) or bool(l.get("role_keep"))

def free_gb() -> float:
    """What can be promised right now: memory the machine says is available, less the reserve, less what starting services are about to take (a measured lease is already inside the machine's own number)."""
    return hardware.mem_avail_gb() - reserve_gb() - sum(l["ram_gb"] for l in LEASES.values() if not l["measured"])

def held_by_others(name: str) -> tuple:
    """(ram, gpu) leased by every service but this one: what a planner must plan around."""
    others = [l for n, l in LEASES.items() if n != name and not l.get("whole")]   # one that was given the whole machine is gone before anything else starts
    return round(sum(l["ram_gb"] for l in others), 2), round(sum(l["gpu_gb"] for l in others), 2)

def alone(name: str, need: dict) -> bool:
    """Whether this service runs by itself, everything else stopped while it is up: its adapter says so (need["alone"], from that program's own settings), or its name matches one of scheduler.alone (globs)."""
    return bool(need.get("alone")) or any(fnmatch.fnmatch(name, p) for p in settings.get("scheduler.alone", []) or [])

def can_free(services: dict, name: str = "", alone: bool = False) -> float:
    """The most this service could be given: free now, plus what everything stoppable holds (everything, when it runs alone; never a program at work by itself, or a model would be planned into the memory of the very program that is waiting for it), plus what it holds or is about to take itself, minus JITTER_GB headroom. While a program that was given the whole machine runs, that is what there is for the next one."""
    if whole := next((l["ram_gb"] for n, l in LEASES.items() if l.get("whole") and n != name), 0.0): return whole
    return round(max(0.0, free_gb() + (LEASES.get(name) or {}).get("ram_gb", 0.0) + sum(LEASES.get(s.name, {}).get("ram_gb", 0.0) for s in services.values() if s.name != name and s.running() and (alone or not (LEASES.get(s.name, {}).get("keep") or s.own_work()))) - JITTER_GB), 2)

def fits(need_gb: float, services: dict, exclude: str = "", alone: bool = False) -> dict:
    """{"fits": bool, "evict": [idle service names to stop, oldest use first], "busy": [names that would also have to go but are working or starting]}. Credits `exclude`'s own lease (reloading frees its own RAM) and applies JITTER_GB tolerance so OS MemAvailable jitter never trips `short 0.05 GB`."""
    run = sorted((s for s in services.values() if s.name != exclude and s.running()), key=lambda s: (s.busy(), s.last_use))
    must = [s for s in run if alone or s.alone]
    evict, busy = [s.name for s in must if not s.busy() and s.status == "up"], [s.name for s in must if s.busy() or s.status != "up"]
    own_credit = (LEASES.get(exclude) or {}).get("ram_gb", 0.0) if exclude else 0.0
    short = need_gb - free_gb() - own_credit - sum((LEASES.get(s.name) or {}).get("ram_gb", 0.0) for s in must)
    if need_gb <= 0 or short <= JITTER_GB: return {"fits": not busy, "evict": evict, "busy": busy, "short_gb": 0}
    for s in (s for s in run if s not in must):
        l = LEASES.get(s.name) or {}
        if l.get("keep"): continue
        if short <= JITTER_GB: break
        (busy if s.busy() else evict).append(s.name)
        short -= l.get("ram_gb", 0.0)
    ok = short <= JITTER_GB
    return {"fits": ok and not busy, "evict": evict if ok else [], "busy": busy, "short_gb": 0 if ok else round(max(short, 0), 2)}

def view() -> dict:
    r = settings.get("resources", {}) or {}
    return {"mode": r.get("mode", "full"), "carve_gb": float(r.get("carve_gb", 4)) if r.get("mode") == "carve" else 0.0, "reserve_gb": reserve_gb(), "ram_total_gb": hardware.facts()["ram_gb"], "ram_avail_gb": round(hardware.mem_avail_gb(), 1), "free_to_promise_gb": round(free_gb(), 1), "focus": FOCUS, "leases": LEASES}
