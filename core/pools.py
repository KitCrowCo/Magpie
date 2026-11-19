"""core/pools.py - one standing name served by several machines (D-12 in claude/data/decisions.md, I-78 in claude/data/issues.md).
A pool is a node setting, written by the portal from its own pools: pools.<name> = {"candidates": [{"source": "" for this node or a remote source's name, "model": the name there, "slots": requests it takes at once (default 1), "enabled": true}], "class": "interactive" | "normal" | "background"}.
A program on this node names "pool~<name>" as its model (a knowledge server is given it through its group's standing name); each request is sent, as it arrives, to the candidate with the fewest requests here per slot, and carries the pool's class as its priority to wherever it runs (a remote candidate's node applies the same class rules to it).
Classes: interactive is priority 1, normal 0, background -1. The scheduler (core/jobs.py) runs a background request only while no other request waits for the same program, and only up to scheduler.background_share of that program's slots (0 pauses background work; what is running finishes)."""
from core import settings, jobs

CLASS_PRIORITY = {"interactive": 1, "normal": 0, "background": -1}

def _pools() -> dict: return settings.get("pools", {}) or {}
def routed(c: dict) -> str: return f"""{c["source"]}/{c["model"]}""" if c.get("source") else c["model"]
def _live(p: dict) -> list: return [c for c in p.get("candidates", []) if c.get("enabled", True) and c.get("model")]
def load(model: str) -> int: return sum(1 for j in jobs.JOBS.values() if j.model == model)   # requests here for that model, waiting or running

def pick(name: str) -> dict:
    """What "pool~<name>" stands for, for one request now: {"model": the candidate with the fewest requests per slot (ties: the first listed), "priority": the pool's class}."""
    p = _pools().get(name)
    if not p or not _live(p): raise KeyError(f"""no pool {name!r} with an enabled candidate on this node (pools: {", ".join(sorted(_pools())) or "none"}) - the portal writes pools to the node""")
    best = min((load(routed(c)) / max(1, int(c.get("slots") or 1)), i, routed(c)) for i, c in enumerate(_live(p)))
    return {"model": best[2], "priority": CLASS_PRIORITY.get(p.get("class", "normal"), 0)}

def capacity(name: str) -> int: return sum(max(1, int(c.get("slots") or 1)) for c in _live(_pools().get(name) or {}))

def advertised(name: str) -> int:
    """What a program is told it may send at once for this pool: every slot of every candidate, times pools_advertise (default 4), so the program always has work waiting here and the node decides how fast it drains."""
    return capacity(name) * int(settings.get("pools_advertise", 4) or 4)

def listed(models: list, capability: str = "") -> list:
    """Each pool as a model this node offers ("pool~<name>"), so any picker (a knowledge group's chat or embedding model, a role's binding) can choose it like a model: it can do what every enabled candidate can do, as the node lists them."""
    have, out = {m["name"]: m for m in models}, []
    for n, p in _pools().items():
        caps = set.intersection(*[set(have.get(routed(c), {}).get("capabilities", [])) for c in _live(p)]) if _live(p) else set()
        if caps and (not capability or capability in caps): out.append({"name": f"pool~{n}", "capabilities": sorted(caps), "size": max(have.get(routed(c), {}).get("size", 0) for c in _live(p)), "format": "pool", "adapter": "pool", "about": f"""{p.get("class", "normal")} work over {len(_live(p))} machine(s): {", ".join(routed(c) for c in _live(p))}"""})
    return out

def view() -> dict:
    """Each pool as it stands: its class, and per candidate its slots and the requests here for it now."""
    return {n: {"class": p.get("class", "normal"), "advertised": advertised(n), "candidates": [{"model": routed(c), "slots": max(1, int(c.get("slots") or 1)), "here": load(routed(c)), "enabled": c.get("enabled", True)} for c in p.get("candidates", [])]} for n, p in _pools().items()}
