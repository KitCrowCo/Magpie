"""core/pools.py - one standing name served by several machines (D-12 in claude/data/decisions.md, I-78 in claude/data/issues.md).
A pool is a node setting, written by the portal from its own pools (Corvid spread_view.py): pools.<name> = {"candidates": [{"source": "" for this node or a remote source's name, "model": the name there, "slots": requests it takes at once (absent: as many as that machine says it serves the model with, its listing's "slots"), "enabled": true}], "class": "interactive" | "normal" | "background", "tags": [...], "portal": the portal's version of the definition (so the portal sees which machines hold its current one)}.
A program on this node names "pool~<name>" as its model (a knowledge server is given it through its group's standing name). Its requests wait here, in one line per pool, and a member is given one only when it has a free place (PoolAdapter): a machine twice as fast comes back for work twice as often and so does twice the share, without anyone working the shares out. A request that fails on one member goes to another; only one that failed everywhere (pools.tries) is a failure to the program that sent it. Waiting programs take turns, so one knowledge group's flood does not hold up another's.
Each request goes to a member that can do what it asks (chat, embed, ...), and carries the pool's class as its priority to wherever it runs (a remote candidate's node applies the same class rules to it). So one pool may hold chat and embedding models together (an ingestion pool): a knowledge server given it for both gets each request answered by a member that does that.
A candidate of this node with its own "slots" asks that many requests at once of the model here: wanted() is what its program serves it with (llama: parallel slots), whatever the machine's general rule says.
Classes: interactive is priority 1, normal 0, background -1. The scheduler (core/jobs.py) runs a background request only while no other request waits for the same program, and only up to scheduler.background_share of that program's slots (0 pauses background work; what is running finishes)."""
import time, asyncio
from core import settings, jobs
from core.adapters import Adapter

CLASS_PRIORITY = {"interactive": 1, "normal": 0, "background": -1}

def _pools() -> dict: return settings.get("pools", {}) or {}
def _listing() -> dict:
    from core import modules   # here, not at the top: modules loads the adapters, which read pools
    return {m["name"]: m for m in modules.models()}
def routed(c: dict) -> str: return f"""{c["source"]}/{c["model"]}""" if c.get("source") else c["model"]
def _live(p: dict) -> list: return [c for c in p.get("candidates", []) if c.get("enabled", True) and c.get("model")]
def _caps(c: dict, have: dict) -> set: return set(have.get(routed(c), {}).get("capabilities", []))   # what a candidate can do as this node lists it now (a remote one once its source's list is read)
def _able(p: dict, capability: str, have: dict) -> list: return [c for c in _live(p) if not capability or capability in _caps(c, have)]
def _away(c: dict) -> bool:
    """A remote member whose machine did not answer when its list was last read: passed over until it answers again."""
    from core import modules
    return bool(c.get("source")) and "remote" in modules.ADAPTERS and bool((modules.ADAPTERS["remote"].status().get(c["source"]) or {}).get("error"))
def _priority(p: dict) -> int: return CLASS_PRIORITY.get(p.get("class", "normal"), 0)
def slots(c: dict, have: dict = None) -> int: return max(1, int(c.get("slots") or 0) or int((m := (have if have is not None else _listing()).get(routed(c), {})).get("slots_open") or m.get("slots") or 1))   # a candidate's own number, else what the machine serving it lists for that model (slots_open: those not held for a live conversation there)
def wanted(model: str) -> int: return max((int(c.get("slots") or 0) for p in _pools().values() for c in _live(p) if not c.get("source") and c["model"] == model), default=0)   # the requests at once a pool asks of a model of this node (0: none asked); its program serves that many (llama: parallel)
def background(model: str) -> bool: return any(p.get("class") == "background" and not c.get("source") and c["model"] == model for p in _pools().values() for c in _live(p))   # whether a background pool here lists this model of this node
def load(model: str) -> int: return sum(1 for j in jobs.JOBS.values() if j.model == model)   # requests here for that model, waiting or running

def _own(model: str) -> int: return sum(1 for j in jobs.JOBS.values() if j.model == model and "pool_of" in j.record)   # given to it by a pool here

def elsewhere(asker: str) -> dict:
    """What each model here has to do besides the asker's requests, live ones left out (they have places of their own or go first): {model: {"direct", "nodes"}}."""
    out = {}
    for j in jobs.JOBS.values():
        if j.priority > 0 or not j.model or (asker and j.record.get("from") == asker): continue
        at = out.setdefault(j.model, {"direct": 0, "nodes": 0})
        at["nodes" if j.record.get("from") else "direct"] += 1
    return out

def others(c: dict) -> dict:
    """What others have a member do now: {"direct", "nodes"}. For this node counted, for another as it last said (remote.state_s)."""
    from core import modules
    if c.get("source"): return ((modules.ADAPTERS["remote"].status().get(c["source"]) or {}).get("others") or {}).get(c["model"]) or {"direct": 0, "nodes": 0} if "remote" in modules.ADAPTERS else {"direct": 0, "nodes": 0}
    theirs = [j for j in jobs.JOBS.values() if j.model == c["model"] and "pool_of" not in j.record]
    return {"direct": sum(1 for j in theirs if not j.record.get("from")), "nodes": sum(1 for j in theirs if j.record.get("from"))}

def pick(name: str, capability: str = "") -> dict:
    """Where one request of capability would go now, for a plan or a question (the work itself is handed out by PoolAdapter): {"model": of the candidates that do it, the one where it would finish first (ties: the first listed), "priority": the pool's class}."""
    p, have = _pools().get(name), _listing()
    if not p or not _live(p): raise KeyError(f"""no pool {name!r} with an enabled candidate on this node (pools: {", ".join(sorted(_pools())) or "none"}) - the portal sends pools to the machines (Settings, Operations, Resource pools)""")
    if not (able := _able(p, capability, have)): raise KeyError(f"""pool {name!r} has no member that does {capability} as this node lists them now: {", ".join(f"{routed(c)} ({', '.join(sorted(_caps(c, have))) or 'not listed here yet'})" for c in _live(p))}""")
    able = [c for c in able if not failing(routed(c))] or able   # a member whose latest requests all failed sits out a while (pools.fail_rest_s), or its quick failures would draw the whole queue; with every member failing, all stay in
    took = {routed(c): took_s(routed(c), capability) for c in able}
    guess = min((t for t in took.values() if t), default=1.0)   # a member not measured yet is taken to be as quick as the quickest: it gets work, and so a measure
    best = min(((load(routed(c)) // slots(c, have) + 1) * (took[routed(c)] or guess), i, routed(c)) for i, c in enumerate(able))
    return {"model": best[2], "priority": _priority(p)}

def failing(model: str) -> str:
    """Why a member sits out now ("" when it does not): its last pools.fail_count finished requests all failed, the latest less than pools.fail_rest_s ago. After the rest it gets requests again, and one served brings it fully back."""
    n, rest = int(settings.get("pools.fail_count", 3)), float(settings.get("pools.fail_rest_s", 300))
    last = [d for d in reversed(jobs.DONE) if d["model"] == model and d["outcome"] != "cancelled"][:n]
    if len(last) < n or any(d["outcome"] == "served" for d in last) or time.time() - last[0]["ended"] > rest: return ""
    return f"""its last {n} requests failed (latest: {str(last[0].get("reason") or "")[:160]}); it rests until {int(rest - (time.time() - last[0]["ended"]))} s from now"""

def took_s(model: str, capability: str = "", last: int = 20) -> float:
    """How long a request of this kind took on this member lately (working time, the wait before it left out; mean of its last served ones), 0 when none has finished yet. A pool sends each request where it would finish first - its queue per slot times this - so a slower machine gets less of a flood instead of an equal share that holds everyone up."""
    t = [d["seconds"] - (d.get("wait_s") or 0) for d in reversed(jobs.DONE) if d["model"] == model and d["outcome"] == "served" and (not capability or d["kind"] == capability)][:last]
    return sum(t) / len(t) if t else 0.0

# --- Handing out work: a member is given a request when it has a free place ---

WAITING: dict = {}   # pool name -> [{"job", "fut", "tried"}], requests no member has a place for yet, in arrival order

def _origin(job) -> str: return str(job.record.get("asked_as") or job.key or "")   # who sent it (a knowledge group's standing name), so senders take turns

def _place(name: str, capability: str, tried: set) -> str:
    """The member to give one request to now, "" when none has a free place. Several nodes may hold pools over the same machines: what the others have there counts, and where they fill it this node still keeps one request in its line, so neither piles up work there nor waits for ever. Of those free, the one where it would be done first (how long it took lately, times the rounds before its turn); a member this request already failed on, one resting after failures and one whose machine is away are passed over while another remains."""
    p, have = _pools().get(name) or {}, _listing()
    able = _able(p, capability, have)
    if not able: raise KeyError(f"""pool {name!r} has no member that does {capability} as this node lists them now""")
    good = [c for c in able if not failing(routed(c)) and not _away(c)] or [c for c in able if not _away(c)] or able
    fresh = [c for c in good if routed(c) not in tried] or [c for c in able if routed(c) not in tried and not _away(c)] or good
    free = []
    for i, c in enumerate(fresh):
        m, n, o = routed(c), slots(c, have), others(c)
        all_ = load(m) + (o["direct"] + o["nodes"] if c.get("source") else 0)
        if all_ < n or (not _own(m) and o["nodes"] and o["direct"] < n): free.append((took_s(m, capability) * (all_ // n + 1), i, m))
    return min(free)[2] if free else ""

def feed(name: str):
    """Gives waiting requests to members with a free place: higher priority first, then the sender with the fewest running here, then the oldest."""
    line = WAITING.get(name) or []
    while line:
        running = {}
        for j in list(jobs.JOBS.values()):
            if (o := (getattr(j, "record", None) or {}).get("pool_of")) and o[0] == name: running[o[1]] = running.get(o[1], 0) + 1
        for w in sorted(line, key=lambda w: (-w["job"].priority, running.get(_origin(w["job"]), 0), w["job"].t0)):
            try: m = _place(name, w["job"].capability, w["tried"])
            except KeyError as e:
                line.remove(w)
                w["fut"].set_exception(RuntimeError(str(e.args[0])))
                break
            if m:
                line.remove(w)
                w["give"](m)
                break
        else: return

class PoolAdapter(Adapter):
    """Does the work of "pool~<name>": waits for a member with a free place, has it do the request, and answers with what it said."""
    def __init__(self): super().__init__("pool")
    def needs_service(self, job) -> bool: return False

    def _child(self, job, name: str, member: str, n: int):
        """The request as a job of its own on that member. Made at once, so the member's place counts as taken from this moment."""
        from core import modules
        a = modules.resolve(job.capability, member)
        if not a: raise RuntimeError(f"{member} is no longer offered here")
        c = jobs.Job(job.capability, a, {**job.body, "model": member}, rid=f"{job.id}.m{n}", model=member, session=job.session, priority=job.priority, key=job.key)
        c.record["pool_of"] = (name, _origin(job))
        return jobs.submit(c)

    async def _next(self, job, name: str, tried: set, n: int):
        fut, line = asyncio.get_running_loop().create_future(), WAITING.setdefault(name, [])
        def give(m):
            try: fut.set_result((m, self._child(job, name, m, n)))
            except Exception as e: fut.set_exception(e)
        w = {"job": job, "fut": fut, "tried": tried, "give": give}
        line.append(w)
        try:
            while not fut.done():
                feed(name)
                job.record["why_queued"] = f"""waiting for a free place in pool {name} ({len(line)} waiting, {sum(load(routed(c)) for c in _live(_pools().get(name) or {}))} running)"""
                await asyncio.wait([fut], timeout=2.0)   # looked at again: a member rested, came back or took more slots meanwhile
            return fut.result()
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled() and not fut.exception(): jobs.cancel(fut.result()[1].id)   # given a place in the same moment it was called off
            raise
        finally:
            if w in line: line.remove(w)

    async def run(self, job, service):
        name, tries, tried, said = job.model[len("pool~"):], max(1, int(settings.get("pools.tries", 4))), set(), []
        hold = job.body.get("stream") is False or job.priority < 0   # nobody watches it word by word: kept back until whole, so a member that breaks off half way costs nothing
        for n in range(tries):
            job.phase = "queued"
            m, c = await self._next(job, name, tried, n)
            job.phase, job.record["member"], kept, bad, given = "running", m, [], None, False
            job.record.pop("why_queued", None)
            try:
                while (ev := await c.out.get()) is not None:
                    if ev.get("type") == "error":
                        bad = ev
                        break
                    if hold and ev.get("type") != "progress": kept.append(ev)
                    else:
                        given = given or ev.get("type") in ("text", "thinking", "tool_calls", "result")
                        yield ev
            finally:
                if c.id in jobs.JOBS: jobs.cancel(c.id)
                asyncio.get_running_loop().call_soon(feed, name)   # its place is free again
            if not bad:
                for ev in kept: yield ev
                return
            tried.add(m)
            said.append(f"""{m}: {bad.get("message", "failed")}""")
            if given: break   # part of the answer is already with the caller: it cannot be started over elsewhere
            jobs.journal.event("pool.retry", pool=name, member=m, attempt=n + 1, error=str(bad.get("message", ""))[:300])
        raise RuntimeError(f"""pool {name}: no member finished this request. {" | ".join(said)}""")

ADAPTER = PoolAdapter()

def capacity(name: str, capability: str = "") -> int:
    have = _listing()
    return sum(slots(c, have) for c in _able(_pools().get(name) or {}, capability, have))

def advertised(name: str, capability: str = "") -> int:
    """What a program is told it may send at once for this pool (for one capability: chat for a knowledge server's model requests): every slot of every candidate that does it, times pools_advertise (default 2), so the program always has work waiting here and the node decides how fast it drains. Several knowledge groups each send this many: they wait in this node's line, not at the machines."""
    return capacity(name, capability) * int(settings.get("pools_advertise", 2) or 2)

def listed(models: list, capability: str = "") -> list:
    """Each pool as a model this node offers ("pool~<name>"), so any picker (a knowledge group's chat or embedding model, a role's binding) can choose it like a model: it can do what any enabled candidate can do, as the node lists them."""
    have, out = {m["name"]: m for m in models}, []
    for n, p in _pools().items():
        caps = set().union(*[_caps(c, have) for c in _live(p)]) if _live(p) else set()
        if caps and (not capability or capability in caps): out.append({"name": f"pool~{n}", "capabilities": sorted(caps), "size": max(have.get(routed(c), {}).get("size", 0) for c in _live(p)), "format": "pool", "adapter": "pool", "slots": sum(slots(c, have) for c in _live(p)), "tags": p.get("tags") or [], "about": f"""{p.get("class", "normal")} work over {len(_live(p))} member(s): {", ".join(routed(c) for c in _live(p))}"""})
    return out

def view() -> dict:
    """Each pool as it stands: its class, the portal's version of it, and per candidate what it does, its slots (and why not more, when its machine worked them out), how long a request has taken there lately, and the requests here for it now."""
    have = _listing()
    return {n: {"class": p.get("class", "normal"), "portal": p.get("portal", ""), "tags": p.get("tags") or [], "advertised": advertised(n, "chat") or advertised(n), "waiting": len(WAITING.get(n) or []), "candidates": [{"model": routed(c), "does": sorted(_caps(c, have)), "slots": slots(c, have), "auto": not c.get("slots"), "resting": failing(routed(c)) or ("its machine does not answer" if _away(c) else ""), "why": have.get(routed(c), {}).get("slots_why", ""), "running": have.get(routed(c), {}).get("running"), "took_s": round(took_s(routed(c), "chat") or took_s(routed(c)), 1), "here": load(routed(c)) - (0 if c.get("source") else others(c)["nodes"]), "others": others(c)["nodes"] + (others(c)["direct"] if c.get("source") else 0), "enabled": c.get("enabled", True)} for c in p.get("candidates", [])]} for n, p in _pools().items()}
