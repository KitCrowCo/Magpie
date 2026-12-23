"""core/api.py - the node's own interface. A portal sees capacity and ability; how each program underneath wants to be talked to stays here. Starts nothing unless asked to do work. Files are in core/files.py.
GET  /health, /node, /node/capabilities, /node/log, /budget, /models?capability=   POST /node/restart
POST /run/<capability>           any work. stream true/absent: NDJSON events (?shape=events: always, for every capability); ?background=1: answers a job id at once and the work goes on without its caller
GET  /info/<name>                POST /act/<name>   a program's status and controls, by what they are
POST /node/linktest {url, ticket, mb, from}, /node/linktest/ticket   GET /node/linktest/blob, PUT /node/linktest/sink (ticket only)   the path between two nodes
POST /plan                       what one capability and model would take here, and the ways to make it fit   GET /knobs?model=   every adjustable value, typed
GET  /assets/kinds, /assets/<kind>   PUT, DELETE /assets/<kind>/<name>   POST /assets/<kind>/<name>/rename   things a manager makes here, by kind (a knowledge group); what one is made of is listed with the kind
GET  /jobs, /jobs/<id>?wait=s    DELETE /jobs/<id> (a kept answer)   POST /jobs/<id>/cancel, /control/cancel, /control/kill   GET /control/status
GET  /services, /services/<name>/log   POST /services/<name>/<start|stop|kill|restart>
GET  /modules, /modules/<name>   POST /modules/<name>/<install|activate|deactivate>   DELETE /modules/<name>
GET  /policy                     PUT /policy, PATCH /settings, POST /policy/rollback
GET  /keys                       POST /keys, DELETE /keys/<id>
GET  /node/root                  POST /node/root {password, remove?}   how administrator steps get root; the root helper put in place or taken away   POST /node/link_fix {iface, how, password?}"""
import os, re, time, json, shutil, asyncio, signal, secrets
from pathlib import Path
import httpx
from core import settings, auth, hardware, budget, services, jobs, journal, modules, drivers, contract, plan, pools, tidy, lanes, root
from core.http import Router, Request, HTTPException, StreamingResponse, json_body, ndjson

router = Router()
STARTED = time.time()
HEARTBEAT_S = 15.0

# --- Rendering events ---

def _opt(body: dict, key: str, default=None):
    o = body.get("options") if isinstance(body.get("options"), dict) else {}
    return o.get(key, body.get(key, default))

ALIASES: dict = {}   # "<prefix>": fn(rest, capability) -> the model name it stands for now, for a request of that capability. A module registers one so a program it runs can name a model that is chosen elsewhere and may change while it runs (knowledge: "kimi~<group>~chat").

def unalias(body: dict, capability: str = "") -> dict:
    """The request with a standing name ("<prefix>~<rest>") replaced by what it names now; any other name unchanged. A name may stand for another standing name (a knowledge group's chat model can be a pool), followed up to 4 steps. An alias answers a model name, or {"model", "priority", ...}: fields set on the request (a pool's class as its priority)."""
    for _ in range(4):
        p, _, rest = str(body.get("model") or "").partition("~")
        if p == "pool" and rest: return {**body, "priority": pools.pick(rest, capability)["priority"]}   # the pool itself takes it (core/pools.py PoolAdapter), at its class
        if not (rest and p in ALIASES): return body
        v = ALIASES[p](rest, capability)
        body = {**body, **(v if isinstance(v, dict) else {"model": v})}
    raise HTTPException(status_code=400, detail=f"""model names stand for each other in a loop: {body.get("model")}""")

def make_job(request: Request, capability: str, body: dict, adapter: str = ""):
    """The job for one request; 404 with what would help when nothing here can do it. Nothing is started by this."""
    asked_as = str(body.get("model") or "")
    try: body = unalias(body, capability)
    except KeyError as e: raise HTTPException(status_code=404, detail=str(e.args[0]))
    model = str(body.get("model") or "")
    a = pools.ADAPTER if model.startswith("pool~") else modules.resolve(capability, model, adapter or str(body.get("adapter") or ""))
    if not a and (off := modules.waking(capability, model)):   # the model's program is installed but off: started for this work, and kept on (deactivate it to stop offering it)
        modules.activate(off)
        modules.remember_active(off)
        journal.event("module.woken", module=off, model=model, capability=capability)
        a = modules.resolve(capability, model, adapter or str(body.get("adapter") or ""))
    if not a:
        able = modules.capabilities().get(capability)
        raise HTTPException(status_code=404, detail=f"no model {model!r} for {capability} on this node (see /models)" if able else f"this node has nothing active that does {capability} (see /modules)")
    job = jobs.Job(capability, a, body, rid=request.headers.get("x-request-id", ""), model=model, session=str(_opt(body, "cache_session") or "default"), priority=int(_opt(body, "priority", 0) or 0), key=request.state.key.get("name", ""))
    if asked_as != model: job.record["asked_as"] = asked_as   # the standing name it was asked under: whose work it is
    if sender := request.headers.get("x-magpie-from", "")[:80]: job.record["from"] = sender   # another node passing work on: whose, so each can be told what the others have here (/api/ps)
    job.record["passive"] = request.headers.get("x-passive-learning", os.getenv("PASSIVE_LEARNING_DEFAULT", "false")).lower() == "true"
    return job

async def events(job, heartbeat: bool = True):
    """A job's events until it ends. A client that goes away cancels the job, unless it runs in the background. None marks a quiet heartbeat_s, so a renderer can keep a long wait's connection open."""
    try:
        while True:
            try: ev = await asyncio.wait_for(job.out.get(), HEARTBEAT_S) if heartbeat else await job.out.get()
            except asyncio.TimeoutError:
                yield {"type": "heartbeat", "phase": job.phase, **({"detail": job.record["why_queued"]} if job.phase == "queued" and job.record.get("why_queued") else {})}
                continue
            if ev is None: return
            yield ev
    finally:
        if job.id in jobs.JOBS and not job.background: jobs.cancel(job.id)

async def collect(job) -> dict:
    """A job's whole answer, for a caller that does not stream: a result as it is, or the text gathered."""
    text, thinking, calls, result, usage, reason, err = "", "", [], None, {}, "stop", None
    async for ev in events(job, heartbeat=False):
        t = ev.get("type")
        if t == "text": text += ev["text"]
        elif t == "thinking": thinking += ev["text"]
        elif t == "tool_calls": calls += ev["calls"]
        elif t == "result": result = ev["data"]
        elif t == "usage": usage.update({k: v for k, v in ev.items() if k != "type"})
        elif t == "done": reason = ev.get("reason", reason)
        elif t == "error": err = ev
    return {"text": text, "thinking": thinking, "tool_calls": calls, "result": result, "usage": usage, "reason": reason, "error": err}

def raise_error(job_err: dict):
    if job_err: raise HTTPException(status_code=int(job_err.get("status") or 500), detail=job_err.get("message", "failed"))

async def events_stream(job):
    """This node's own stream: its events as lines, the same for every capability and every program behind it."""
    yield json.dumps({"type": "job", "id": job.id}) + "\n"
    async for ev in events(job): yield json.dumps(ev) + "\n"

SHAPES = {"events": events_stream}   # how a stream may be asked for (?shape=); a module adds more

# --- Work ---

@router.get("/interface")
async def interface(request):
    """What a portal can rely on here, whichever programs are behind it."""
    return {"magpie": 2, "contract": contract.CONTRACT, "events": contract.EVENTS, "timings": contract.TIMINGS, "shapes": sorted(SHAPES), "uncontracted": sorted(c for c in modules.capabilities() if c not in contract.CONTRACT)}

@router.post("/run/{capability}", scope="infer")
async def run(request: Request, capability: str):
    """Any capability, one way in. Streaming capabilities answer lines as they come when the body has stream true or absent, in this node's events or the ?shape= asked for; the rest answer their result as JSON, with its timings. ?background=1 answers a job id at once: poll /jobs/<id>."""
    body, shape = await json_body(request), request.query_params.get("shape", "events")
    if shape not in SHAPES: raise HTTPException(status_code=400, detail=f"no shape {shape}: {sorted(SHAPES)}")
    if request.query_params.get("background"):
        if (known := _job_state(jobs.clean_id(request.headers.get("x-request-id", "")))): return {"job": known["id"], "phase": known["phase"], "existing": True}   # asked again under the same id (a caller picking its work up): the one job, not a second
        job = jobs.submit(make_job(request, capability, body))
        job.background = True
        jobs.spawn(_keep_answer(job))
        return {"job": job.id, "phase": job.phase}
    job = jobs.submit(make_job(request, capability, body))
    if (job.adapter.capabilities.get(capability, {}).get("streams") and body.get("stream", True)) or request.query_params.get("shape") == "events": return ndjson(SHAPES[shape](job))
    out = await collect(job)
    raise_error(out["error"])
    if out["result"] is not None: return {**out["result"], "timings": out["usage"]} if isinstance(out["result"], dict) else out["result"]
    return {"model": job.model, "job": job.id, "message": {"role": "assistant", "content": out["text"], **({"thinking": out["thinking"]} if out["thinking"] else {}), **({"tool_calls": out["tool_calls"]} if out["tool_calls"] else {})}, "done": True, "done_reason": out["reason"], "usage": out["usage"]}

@router.get("/jobs")
async def jobs_list(request: Request): return {"jobs": jobs.view(), "queued": [j.id for j in jobs.QUEUE], "recent": [{k: v for k, v in d.items() if k != "result"} for d in list(jobs.DONE)[-30:]], "counts": jobs.COUNTS}

# Work that goes on without its caller (?background=1): its whole answer is written to <state>/jobs/<id>.json as it ends, so it is there for whoever asks by id - after the caller, or this node, has restarted.
# The id is the caller's own (X-Request-Id), so a caller that lost track asks again under the same id and gets the same job. An answer stays until it is deleted, or for jobs.kept_days.

ANSWERS = settings.STATE / "jobs"

async def _keep_answer(job):
    out = await collect(job)
    ANSWERS.mkdir(parents=True, exist_ok=True)
    (ANSWERS / f"{job.id}.json").write_text(json.dumps({"id": job.id, "phase": "done", "capability": job.capability, "model": job.model, "outcome": job.outcome, "reason": job.reason, "ended": journal.now(), **out}, ensure_ascii=False))

def _job_state(job_id: str):
    """A job by id: running, kept on disk, or among the latest finished; None when unknown."""
    if not job_id: return None
    if job_id in jobs.JOBS: return jobs.JOBS[job_id].public()
    if (ANSWERS / f"{job_id}.json").exists(): return json.loads((ANSWERS / f"{job_id}.json").read_text())
    return next(({**d, "phase": "done"} for d in reversed(jobs.DONE) if d["id"] == job_id), None)

def sweep_answers():
    """At start: kept answers older than jobs.kept_days are removed."""
    for f in ANSWERS.glob("*.json"):
        if time.time() - f.stat().st_mtime > float(settings.get("jobs.kept_days", 7)) * 86400: f.unlink()

@router.get("/jobs/{job_id}")
async def job_get(request: Request, job_id: str):
    """?wait=<seconds>: answers when the job has ended, or after that long with where it is."""
    if job_id in jobs.JOBS and (wait := float(request.query_params.get("wait", 0))): await asyncio.wait([jobs.JOBS[job_id].task], timeout=wait)
    if job_id not in jobs.JOBS and not (ANSWERS / f"{job_id}.json").exists(): await asyncio.sleep(0.05)   # a job that has just ended: its answer is being written
    if not (d := _job_state(job_id)): raise HTTPException(status_code=404, detail=f"no job {job_id} (answers of work without a caller are kept until deleted; other finished jobs for the latest 200)")
    return d

@router.delete("/jobs/{job_id}", scope="infer")
async def job_forget(request: Request, job_id: str):
    (ANSWERS / f"{jobs.clean_id(job_id)}.json").unlink(missing_ok=True)
    return {"removed": job_id}

@router.post("/jobs/{job_id}/cancel", scope="infer")
async def job_cancel(request: Request, job_id: str): return {"cancelled": jobs.cancel(job_id)}

# --- Control channel: answers at once, whatever is running ---

def _brief_timings(t: dict) -> dict:
    return {k: t[k] for k in ("prompt_n", "cache_n", "read_tps", "gen_n", "tps", "wait_ms", "ttft_ms") if isinstance(t, dict) and t.get(k) is not None}

def control_status_doc() -> dict:
    recent = [{**{k: v for k, v in d.items() if k not in ("result", "timings")}, **({"timings": bt} if (bt := _brief_timings(d.get("timings") or {})) else {})} for d in list(jobs.DONE)[-20:]]
    return {"node": settings.NODE_ID, "uptime_s": round(time.time() - STARTED), "pools": pools.view(), "requests": jobs.view(), "queued": [j.id for j in jobs.QUEUE], "recent": recent, "counts": jobs.COUNTS, "services": services.view(), "engines": [{"name": s.name, "alive": s.running()} for s in services.REG.values()], "memory": {**hardware.now(), "ram_total_gb": hardware.facts()["ram_gb"]}, "budget": budget.view(), "sources": modules.ADAPTERS["remote"].status() if "remote" in modules.ADAPTERS else {}}   # sources: the servers this node passes work on to (an Ollama), with what each holds loaded

@router.get("/control/status")
async def control_status(request: Request): return control_status_doc()

@router.post("/control/cancel", scope="infer")
async def control_cancel(request: Request):
    rid = str((await json_body(request)).get("request_id") or "")
    if not rid: raise HTTPException(status_code=400, detail="request_id needed")
    ids = jobs.cancel(rid)
    print(f"""[CONTROL] cancel {rid}: {ids or "no such request"}""", flush=True)
    return {"cancelled": bool(ids), "ids": ids}

@router.post("/control/kill")
async def control_kill(request: Request):
    """scope requests (default): drops every job. service (with "service"): also kills that service. server: also kills every service at once, no state saved; the next job starts what it needs."""
    b = await json_body(request)
    return await jobs.kill(str(b.get("scope") or "requests"), str(b.get("service") or ""))

# --- Node ---

@router.get("/health", scope="open")
async def health(request: Request): return {"status": "ok"}


_MOD_SNAP: dict = {"t": 0.0, "val": None, "of": None}

def _modules_snapshot(force: bool = False) -> dict:
    """Caches modules.view()/capabilities()/could() for 30s, or until a module is turned on or off, installed or removed, so Windows driver/spec probes do not cause 6-10s ReadTimeouts on GET /modules or GET /node."""
    now, recs = time.time(), settings.STATE / "drivers"
    of = (tuple(m["active"] for m in modules.ALL.values()), tuple(sorted((f.name, f.stat().st_mtime_ns) for f in recs.glob("*.json"))) if recs.exists() else ())
    if not force and _MOD_SNAP["of"] == of and (now - _MOD_SNAP["t"]) < 30.0:
        return _MOD_SNAP["val"]
    snap = {"modules": modules.view(), "capabilities": modules.capabilities(), "could": modules.could()}
    _MOD_SNAP.update(t=now, val=snap, of=of)
    return snap

@router.get("/node")
async def node(request: Request):
    def _gather():
        ms = _modules_snapshot()
        return {"hardware": hardware.facts(), "now": hardware.now(), "net": hardware.net(), "locations": settings.locations(), "capabilities": ms["capabilities"], "could": ms["could"], "modules": ms["modules"]}
    slow = await asyncio.to_thread(_gather)
    return {"node": settings.NODE_ID, "magpie": 2, "uptime_s": round(time.time() - STARTED), "auth_open": auth.is_open(), **slow, "speed": json.loads(p.read_text()) if (p := settings.STATE / "speed.json").exists() else None, "budget": budget.view(), "services": services.view(), "jobs": jobs.view(), "queued": len(jobs.QUEUE), "counts": jobs.COUNTS, "policy_version": settings.manager_view()["version"], "journal": {"last_id": journal.J["id"], "epoch": journal.J["epoch"], "hook_errors": journal.HOOK_ERRORS}, "adapters": {a.name: a.status() for a in modules.ADAPTERS.values()}}

@router.get("/node/capabilities")
async def node_caps(request: Request): return await asyncio.to_thread(lambda: {k: _modules_snapshot()[k] for k in ("capabilities", "could")})

@router.get("/node/log")
async def node_log(request: Request):
    """The node's own output (magpie.log in the logs location), last n lines; each program it runs has its own under /services/<name>/log."""
    p = settings.location("logs") / "magpie.log"
    return {"log": str(p), "tail": p.read_text(errors="replace").splitlines()[-int(request.query_params.get("n", 200)):] if p.exists() else []}

def supervised() -> str:
    """What starts this process again when it exits: systemd (sets INVOCATION_ID), run.sh (sets MAGPIE_SUPERVISED), a container's restart policy; blank when it was started by hand."""
    return "systemd" if os.getenv("INVOCATION_ID") else "run.sh" if os.getenv("MAGPIE_SUPERVISED") else "container" if hardware.facts()["container"] else ""

@router.post("/node/restart")
async def node_restart(request: Request):
    """Shuts down as at any stop (running work ends, services stop) and is started again by what supervises it, with the current settings and modules. Refused when nothing would start it again."""
    by = supervised()
    if not by: raise HTTPException(status_code=409, detail="this node was started by hand: nothing would start it again - use ./run.sh or magpie.py autostart on")
    journal.event("node.restart", by=by)
    asyncio.get_running_loop().call_later(0.5, jobs.cancel_all)   # work under way answers its clients as cancelled, so no open answer holds the old process
    asyncio.get_running_loop().call_later(1.0, os.kill, os.getpid(), signal.SIGTERM)
    return {"restarting": True, "by": by}

@router.post("/node/speed")
async def node_speed(request: Request): return await asyncio.to_thread(hardware.speed, True, {"jobs": len(jobs.JOBS), "load1": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None, "threads": hardware.facts()["threads"]})   # what else ran while it measured: a test beside running models reads low

@router.get("/node/tidy", scope="admin")
async def node_tidy(request: Request): return await tidy.survey()   # what the machine could let go of, measured; nothing changes (core/tidy.py)

@router.post("/node/tidy/{item}")
async def node_tidy_act(request: Request, item: str):
    """One clean-up step a person chose: {"password": the machine's sudo password when the step needs one (used once, never kept), "keep_mb": for the journal}. Answers {"said", "survey"} (the survey again, after it)."""
    b = await json_body(request)
    try: said = await tidy.act(item, str(b.get("password") or ""), int(b.get("keep_mb") or 200))
    except ValueError as e: raise HTTPException(status_code=400, detail=str(e))
    journal.event("node.tidy", item=item, said=said)
    return {"said": said, "survey": await tidy.survey()}

@router.post("/node/lane")
async def node_lane(request: Request):
    """A direct link between two machines given (or relieved of) an address: {"iface", "address": "10.40.1.1/30", "remove": true to take it away, "password": the machine's sudo password (used once, never kept)}. Answers {"said", "net"} (the interfaces after it)."""
    b = await json_body(request)
    try: said = await (lanes.take if b.get("remove") else lanes.give)(str(b.get("iface") or ""), str(b.get("address") or ""), str(b.get("password") or ""))
    except ValueError as e: raise HTTPException(status_code=400, detail=str(e))
    journal.event("node.lane", iface=b.get("iface"), address=b.get("address"), remove=bool(b.get("remove")), said=said)
    return {"said": said, "net": hardware.net()}

@router.post("/node/link_fix")
async def node_link_fix(request: Request):
    """A wired link held below what both ends offer, fixed on this machine: {"iface", "how": autoneg | eee_off | profile_auto (core/lanes.FIXES), "password": the machine's sudo password when there is no root helper (used once, never kept)}. Answers {"said", "net"}."""
    b = await json_body(request)
    try: said = await lanes.fix(str(b.get("iface") or ""), str(b.get("how") or ""), str(b.get("password") or ""))
    except (ValueError, RuntimeError) as e: raise HTTPException(status_code=400, detail=str(e))
    journal.event("node.link_fix", iface=b.get("iface"), how=b.get("how"), said=said)
    return {"said": said, "net": hardware.net()}

# --- Administrator steps (core/root.py): how this node gets root, and the root helper the owner may install ---

@router.get("/node/root", scope="admin")
async def node_root(request: Request): return {**root.status(), "fixes": {k: {"label": v[0], "holds": v[1]} for k, v in lanes.FIXES.items()}}

@router.post("/node/root")
async def node_root_set(request: Request):
    """{"remove": true to take the helper away, else install it (again: with this Magpie's rules), "password": the machine's sudo password (used for these steps only, never kept)}. Answers {"said", "status"}."""
    b = await json_body(request)
    try: said = await (root.remove if b.get("remove") else root.install)(str(b.get("password") or ""))
    except (ValueError, RuntimeError) as e: raise HTTPException(status_code=400, detail=str(e))
    journal.event("node.root_helper", removed=bool(b.get("remove")), said=said[-3:])
    return {"said": said, "status": root.status()}

# --- Paths between nodes (a portal measures node to node without either node holding the other's key) ---

TICKETS: dict = {}   # ticket -> [expires (epoch s), uses left]: what lets one other node fetch from and send to the routes below, briefly
LINK_MB_MAX = 256

def _ticket(request: Request):
    t = TICKETS.get(request.query_params.get("ticket", ""))
    if not t or t[0] < time.time() or t[1] < 1: raise HTTPException(status_code=403, detail="no valid link-test ticket (one is made by POST /node/linktest/ticket, lasts 120 s and two uses)")
    t[1] -= 1

@router.post("/node/linktest/ticket")
async def linktest_ticket(request: Request):
    """A ticket another node uses to measure the path to this one: good for 120 seconds and two uses (one fetch, one send)."""
    for k in [k for k, v in TICKETS.items() if v[0] < time.time()]: TICKETS.pop(k)
    TICKETS[t := secrets.token_urlsafe(18)] = [time.time() + 120, 2]
    return {"ticket": t, "expires_s": 120}

@router.get("/node/linktest/blob", scope="open")
async def linktest_blob(request: Request):
    """mb megabytes of filler for the path test (at most LINK_MB_MAX), with a valid ticket."""
    _ticket(request)
    mb, chunk = min(int(request.query_params.get("mb", 32)), LINK_MB_MAX), bytes(range(256)) * 4096
    async def gen():
        for _ in range(mb): yield chunk
    return StreamingResponse(gen(), media_type="application/octet-stream")

@router.put("/node/linktest/sink", scope="open")
async def linktest_sink(request: Request):
    """Takes what is sent and keeps nothing: the far end of the path test, with a valid ticket. Stops reading past LINK_MB_MAX."""
    _ticket(request)
    n = 0
    async for b in request.stream():
        n += len(b)
        if n > LINK_MB_MAX << 20: raise HTTPException(status_code=413, detail=f"more than {LINK_MB_MAX} MB")
    return {"bytes": n}

@router.post("/node/linktest")
async def linktest(request: Request):
    """The path from this node to another, both ways: {"url": the other node, "ticket": one it made, "mb", "from": optional address of this node to send from (which lane, when it has more than one network)}. Answers from_mb_s (other to this), to_mb_s (this to other) and rtt_ms (the median round trip of 10 small requests, its open /health, on a connection already made: the delay alone, without the transfer)."""
    b = await json_body(request)
    url, mb, q = str(b["url"]).rstrip("/"), min(int(b.get("mb", 32)), LINK_MB_MAX), f"""ticket={b["ticket"]}"""
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=300.0, write=300.0, pool=10.0), trust_env=False, transport=httpx.AsyncHTTPTransport(local_address=b["from"]) if b.get("from") else None) as c:
        t0, n = time.perf_counter(), 0
        async with c.stream("GET", f"{url}/node/linktest/blob?{q}&mb={mb}") as r:
            if r.status_code != 200: raise HTTPException(status_code=502, detail=f"""the other node answered {r.status_code}: {(await r.aread()).decode(errors="replace")}""")
            async for chunk in r.aiter_bytes(): n += len(chunk)
        down = n / 1e6 / (time.perf_counter() - t0)
        data, t0 = bytes(range(256)) * (mb * 4096), time.perf_counter()
        r = await c.put(f"{url}/node/linktest/sink?{q}", content=data)
        if r.status_code != 200: raise HTTPException(status_code=502, detail=f"the other node answered {r.status_code} to the send: {r.text}")
        up = len(data) / 1e6 / (time.perf_counter() - t0)
        trips = []
        for _ in range(10):
            t0 = time.perf_counter()
            await c.get(f"{url}/health")
            trips.append((time.perf_counter() - t0) * 1000)
    return {"from_mb_s": round(down, 1), "to_mb_s": round(up, 1), "rtt_ms": round(sorted(trips)[len(trips) // 2], 2), "mb": mb, "from": b.get("from")}

@router.get("/budget")
async def budget_view(request: Request): return budget.view()

# --- Assets a manager makes here: one set of routes for every kind a module registers (a knowledge group today), so a portal needs no knowledge of the module ---

def _kind(kind: str) -> dict:
    if kind not in modules.ASSET_KINDS: raise HTTPException(status_code=404, detail=f"nothing active on this node manages assets of kind {kind!r} - kinds: {sorted(modules.ASSET_KINDS)}")
    return modules.ASSET_KINDS[kind]

@router.get("/assets/kinds")
async def asset_kinds(request: Request): return {"kinds": {k: {**{x: v[x] for x in ("label", "about", "fields", "module", "holds", "plain_names", "keep_case") if x in v}, **({"fields": v["fields_now"]()} if v.get("fields_now") else {}), "renames": "rename" in v} for k, v in modules.ASSET_KINDS.items()}}   # fields_now: a kind whose fields say, each time, what this node cannot act on yet ("unavailable")   # renames: the node can rename one in place (what it holds is kept)

@router.get("/assets/{kind}")
async def asset_list(request: Request, kind: str): return {"kind": kind, "assets": await _kind(kind)["list"](request)}

@router.put("/assets/{kind}/{name}")
async def asset_set(request: Request, kind: str, name: str):
    """Makes the asset or changes it; the body is the kind's fields (GET /assets/kinds)."""
    return await _kind(kind)["set"](request, name)

@router.delete("/assets/{kind}/{name}")
async def asset_remove(request: Request, kind: str, name: str):
    """?confirm=1 removes it; &data=1 also deletes what it holds."""
    return await _kind(kind)["remove"](request, name)

@router.post("/assets/{kind}/{name}/rename")
async def asset_rename(request: Request, kind: str, name: str):
    """{"to": new name}: the asset and what it holds under a new name, for kinds that can (GET /assets/kinds: "renames")."""
    if not (k := _kind(kind)).get("rename"): raise HTTPException(status_code=405, detail=f"{kind} cannot be renamed on this node: remove it and make it again under the new name")
    return await k["rename"](request, name)

@router.post("/plan", scope="read")
async def plan_make(request: Request):
    """{"capability", "model", "want": {...}, "adapter"}: what doing this would take here, what the node has, and the ways to make it fit (core/plan.py). Starts nothing and changes nothing."""
    b = await json_body(request)
    for a in list(modules.ADAPTERS.values()): await a.started()
    try: return await asyncio.to_thread(plan.make, str(b.get("capability") or "chat"), str(b.get("model") or ""), b.get("want") or {}, str(b.get("adapter") or ""))
    except LookupError as e: raise HTTPException(status_code=404, detail=str(e))

@router.get("/knobs")
async def knobs_view(request: Request):
    """Every adjustable value, typed (core/plan.py); ?model= gives one model's own. Set one with PATCH /settings {"path": <key>, "value"}; a null value puts it back on auto."""
    return {"knobs": plan.knobs(request.query_params.get("model", ""), request.query_params.get("capability", ""))}

# --- Models ---

@router.get("/models")
async def models_list(request): return await asyncio.to_thread(_models_doc, request.query_params.get("capability", ""), bool(request.query_params.get("refresh")), bool(request.query_params.get("active")))   # a listing walks the model folders (seconds on a slow or USB disk): in a thread, so work under way and other requests are answered meanwhile

def _models_doc(cap: str, refresh: bool, active: bool) -> dict:
    """Flat list under "models"; an adapter that keeps a richer listing of its own (the image worker's image and video lists) adds its keys, so one connection serves every picker."""
    extra = {}
    for a in modules.ADAPTERS.values():
        if hasattr(a, "listed"): extra.update(a.listed())
    return {**extra, "models": modules.models(cap, refresh=refresh) + pools.listed(modules.models(), cap) + ([] if active else modules.standby(cap))}   # ?active=1: only what is on offer now

# --- A model's files: where they are, removing, renaming - whatever program reads it ---

def _entries(name: str) -> list:
    """Every listing here (active programs and installed ones that are off) of a model of this name that says where its files are."""
    tag = lambda n: n if ":" in n else f"{n}:latest"
    return [m for m in modules.models() + modules.standby() if tag(m["name"]) == tag(name) and m.get("paths")]

def _abs(ref: dict) -> Path: return settings.location(ref["location"]) / ref["path"]
def _size(p: Path) -> int: return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size if p.exists() else 0

def _where(name: str) -> dict:
    if not (es := _entries(name)): raise HTTPException(status_code=404, detail=f"no program here lists a model {name!r} with its files (a model an outside server keeps is moved or removed by that server)")
    e = es[0]
    return {"name": e["name"], "program": e.get("adapter") or e.get("standby") or "", "files": [{**r, "size": _size(_abs(r)), "to": (e.get("copy_as") or [])[i] if i < len(e.get("copy_as") or []) else r} for i, r in enumerate(e["paths"])], "remove": e.get("remove") or e["paths"], "rename": e.get("rename") or {}, "unstore": e.get("unstore") or [], "also_listed_by": [x.get("adapter") or x.get("standby") for x in es[1:]]}

@router.get("/api/model/where")
async def model_where(request):
    """Where a model's files are, as the program that lists it says: {"name", "program", "files": [{"location", "path", "size", "to": where a copy goes on another machine (the same place and path, unless the program keeps it otherwise: an Ollama store blob becomes gguf_local/<name>.gguf)}], "remove": what removing it deletes, "rename": what renaming it renames}. Places are named by the most particular location (text_models, not models), so the same name means the same folder on every machine."""
    return _where(request.query_params.get("model", ""))

@router.post("/api/model/remove")
async def model_remove(request):
    """{"model", "confirm": true}: the model's files removed the way its program keeps them (a store's manifest and the blobs only it used); a folder emptied by it (gguf_local/<name>/) goes too, never a location itself. Answers what was removed and the bytes freed."""
    b = await json_body(request)
    if not b.get("confirm"): raise HTTPException(status_code=400, detail="destructive - send confirm=true")
    w = _where(str(b.get("model") or ""))
    gone, freed = await _remove_refs(w["remove"])
    journal.event("model.remove", model=w["name"], paths=gone, freed=freed)
    modules.models(refresh=True)
    return {"removed": gone, "freed_bytes": freed}

async def _remove_refs(refs: list) -> tuple:
    """Files or folders removed, each only inside its location, with folders it leaves empty; (what went, bytes freed)."""
    freed, gone = 0, []
    for r in refs:
        p, base = _abs(r).resolve(), settings.location(r["location"]).resolve()
        if p == base or not p.is_relative_to(base): raise HTTPException(status_code=400, detail=f"refusing to remove {r}: not inside its location")
        if not p.exists(): continue
        freed += _size(p)
        await asyncio.to_thread(shutil.rmtree, p) if p.is_dir() else p.unlink()
        gone.append(r)
        while (p := p.parent) != base and p.is_dir() and not any(p.iterdir()): p.rmdir()
    return gone, freed

@router.post("/api/model/unstore")
async def model_unstore(request):
    """{"model", "confirm": true}: a model a program keeps in a store of its own (an Ollama store) made plain files its program reads directly (gguf_local/<name>.gguf, a vision projector beside it): each file moved out, or copied where another model of the store still uses it; then its store entry removed as /api/model/remove does. Refused when a file is already where it would go. Ollama itself is not needed: what it kept beside the weights (its chat template, its parameters) is left behind, the file's own template is used."""
    b = await json_body(request)
    if not b.get("confirm"): raise HTTPException(status_code=400, detail="moves files - send confirm=true")
    name = str(b.get("model") or "")
    if not (e := next((x for x in _entries(name) if x.get("unstore")), None)): raise HTTPException(status_code=409, detail=f"{name} is not kept in a store here: its files are plain already")
    if taken := [u["to"] for u in e["unstore"] if _abs(u["to"]).exists()]: raise HTTPException(status_code=409, detail=f"already there: {taken} - rename or remove that first")
    for u in e["unstore"]:
        _abs(u["to"]).parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.move if u["from"] in e["remove"] else shutil.copy2, _abs(u["from"]), _abs(u["to"]))   # a blob only this model used moves (instant on one disk); a shared one is copied and stays for the others
    gone, freed = await _remove_refs(e["remove"])
    journal.event("model.unstore", model=e["name"], to=[u["to"] for u in e["unstore"]], removed=gone)
    modules.models(refresh=True)
    return {"model": e["name"], "now": [u["to"] for u in e["unstore"]], "removed": gone}

@router.post("/api/model/rename")
async def model_rename(request):
    """{"model", "to"}: the model is named "to" from now on, by renaming what its program reads it by - its file or folder in place (the extension kept), or an Ollama store's manifest moved to the new tag ("name" or "name:tag"). Refused when a model of that name is here already, or when its files cannot be renamed as one (a model split into several files)."""
    b = await json_body(request)
    to, w = str(b.get("to") or "").strip(), _where(str(b.get("model") or ""))
    if not re.fullmatch(r"[A-Za-z0-9._+-]+(:[A-Za-z0-9._+-]+)?", to) or len(to) > 160: raise HTTPException(status_code=400, detail="a model's new name: letters, digits, . _ + - (and one : for an Ollama tag), at most 160")
    if not (r := w["rename"]): raise HTTPException(status_code=409, detail=f"""{w["name"]} is split into several files: rename them together with a file manager, or join them first""")
    if _entries(to): raise HTTPException(status_code=409, detail=f"a model named {to} is here already: pick another name")
    p = _abs(r)
    if r["style"] == "ollama_tag": dst = settings.location(r["location"]) / "manifests" / "registry.ollama.ai" / "library" / to.split(":", 1)[0] / (to.split(":", 1)[1] if ":" in to else "latest")
    else: dst = p.with_name(to if p.is_dir() or ":" in to or to.endswith(p.suffix) else to + p.suffix)
    if dst.exists(): raise HTTPException(status_code=409, detail=f"{settings.where(dst)} exists already: pick another name")
    dst.parent.mkdir(parents=True, exist_ok=True)
    p.rename(dst)
    journal.event("model.rename", model=w["name"], to=to, path=settings.where(dst))
    modules.models(refresh=True)
    return {"renamed": w["name"], "to": to, "path": settings.where(dst)}

# --- A program's status and its own controls, by what they are rather than which program ---

def _holder(kind: str, name: str, adapter: str = "", model: str = ""):
    cands = [a for a in modules.ADAPTERS.values() if name in (a.spec.get(kind) or {})]
    if adapter: cands = [a for a in cands if a.name == adapter] or cands
    if model and len(cands) > 1:
        tag = lambda n: n if ":" in n else f"{n}:latest"
        hit = next((m for m in modules.models() if tag(m["name"]) == tag(model) and any(a.name == m.get("adapter") for a in cands)), None)
        if hit: cands = [a for a in cands if a.name == hit["adapter"]] or cands
    a = next((x for x in cands if getattr(x, "service", None) and x.service.ready()), cands[0] if cands else None)
    if not a: raise HTTPException(status_code=404, detail=f"nothing active here offers {name}")
    return a

@router.get("/info/{name}")
async def info(request, name: str):
    """Never starts anything. A dict answer also names the program that gave it ("_program"), so the portal can tie what it lists (voices) to that program's assets."""
    adapter = request.query_params.get("adapter") or request.query_params.get("program") or ""
    model = request.query_params.get("model") or request.query_params.get("model_path") or ""
    got = await (a := _holder("info", name, adapter=adapter, model=model)).info(name)
    return {**got, "_program": a.name} if isinstance(got, dict) else got

@router.post("/act/{name}", scope="infer")
async def act(request, name: str):
    params = {**request.query_params, **(await json_body(request))}
    adapter = str(params.get("adapter") or params.get("program") or "")
    model = str(params.get("model") or params.get("model_path") or "")
    a = _holder("actions", name, adapter=adapter, model=model)
    c = a.spec["actions"][name]
    if a.service.ready(): return (await a.service.client().request(c.get("method", "POST"), c["path"], params=params, timeout=600.0)).json()
    if not c.get("starts"): return {"status": "stopped"}
    out = await collect(jobs.submit(jobs.Job(f"_act:{name}", a, {"_query": params}, key=request.state.key.get("name", ""))))
    raise_error(out["error"])
    return out["result"]

# --- Services ---

@router.get("/services")
async def services_list(request): return {"services": services.view()}

@router.get("/services/{name}/log")
async def service_log(request, name: str):
    s = services.get(name)
    if not s: raise HTTPException(status_code=404, detail=f"no service {name}")
    return {"log": str(s.log), "tail": s.log.read_text(errors="replace").splitlines()[-int(request.query_params.get("n", 100)):] if s.log.exists() else []}

@router.post("/warm")
async def warm_for(request: Request):
    """{"capability", "model", "body"}: the program (and model) a request for that capability would use, brought up now through the scheduler and kept as any loaded work is: {"seconds", "how"}. The next request does not wait for the start."""
    b, t0 = await json_body(request), time.time()
    if not (a := modules.resolve(b["capability"], b.get("model") or "")): raise HTTPException(status_code=404, detail=f"""nothing active here does {b["capability"]} with {b.get("model") or "its default"}""")
    body = b.get("body") or {}
    job = jobs.submit(jobs.Job("warm", a, {**body, "model": b.get("model") or ""}, model=b.get("model") or "", session=body.get("cache_session") or "default"))
    while (ev := await job.out.get()) is not None:
        if ev.get("type") == "error": raise HTTPException(status_code=int(ev.get("status") or 500), detail=ev["message"])
    if (h := b.get("hold")) and job.service: budget.focus(b.get("model") or job.model, job.service.name, str(h.get("by") or "someone"))   # "hold": {"by"} - kept as that person's main focus until let go (POST /warm/let_go)
    return {"seconds": round(time.time() - t0, 2), "how": f"""{a.name} brought up by the node's scheduler{"; held as the main focus until let go" if b.get("hold") else ""}"""}

@router.post("/warm/let_go")
async def warm_let_go(request: Request):
    """{"model"} (or none: every focus): no longer held; it gives way and stops when idle as any loaded work does."""
    b = await json_body(request)
    for m in ([b["model"]] if b.get("model") else list(budget.FOCUS)): budget.focus(m, "", "", on=False)
    return {"held": list(budget.FOCUS)}

async def warm(name: str):
    """Up through the scheduler, so it is counted against the node's memory: an adapter's program, or a model's service."""
    a = modules.ADAPTERS.get(name) or getattr(services.get(name), "adapter", None) or modules.ADAPTERS.get(name.split(":")[0])
    if not a: raise HTTPException(status_code=400, detail=f"nothing on this node knows how to start {name}")
    model = name.split(":", 1)[1] if ":" in name and name.split(":")[0] in modules.ADAPTERS else ""
    job = jobs.submit(jobs.Job("warm", a, {"model": model}, model=model))
    while (ev := await job.out.get()) is not None:
        if ev.get("type") == "error": raise HTTPException(status_code=int(ev.get("status") or 500), detail=ev["message"])

@router.post("/services/{name}/{verb}")
async def service_verb(request, name: str, verb: str):
    """stop finishes running work first; kill waits for nothing. start and restart bring it up as work would, or from its own command."""
    s = services.get(name)
    if not s: raise HTTPException(status_code=404, detail=f"no service {name} - known: {sorted(services.REG)}")
    if verb == "kill": await s.kill("asked through /services")
    elif verb == "stop":
        s.closing = s.running()
        jobs.kick()
    elif verb in ("start", "restart"):
        if verb == "restart" and s.running(): await s.stop("asked through /services")
        if s.spec.get("cmd") and name not in modules.ADAPTERS:
            budget.lease(name, s.spec.get("ram_gb", 1.0), keep=bool(s.spec.get("keep")))
            await s.start()
            s.measure()
        elif name.startswith("llama:"): raise HTTPException(status_code=400, detail=f"{name} starts with its model: POST /run/<capability> or fleet warm")
        else: await warm(name)
    else: raise HTTPException(status_code=400, detail="verb must be start, stop, restart or kill")
    return s.info()

# --- Modules: what could run here, what it takes, and bringing it about from afar ---

@router.get("/modules")
async def modules_list(request): return await asyncio.to_thread(_modules_snapshot, bool(request.query_params.get("refresh")))

@router.get("/modules/{name}")
async def module_get(request, name: str):
    if name not in modules.ALL: raise HTTPException(status_code=404, detail=f"no module {name}")
    return modules.describe(name)

@router.post("/modules/{name}/activate")
async def module_activate(request, name: str):
    try: d = modules.activate(name)
    except ValueError as e: raise HTTPException(status_code=409, detail=str(e))
    modules.remember_active(name)
    return d

@router.post("/modules/{name}/deactivate")
async def module_deactivate(request, name: str): return await modules.deactivate(name)

@router.post("/modules/{name}/install")
async def module_install(request, name: str):
    """{"driver" (blank = the best that fits), "options", "activate" (default true), "system": {"allow", "password"} (this install may add system packages; the password goes to sudo and is not kept)}: progress lines as it goes. Each module's dependencies live in its own environment. Installing another driver replaces this module's and leaves the rest of the node alone."""
    if name not in modules.ALL: raise HTTPException(status_code=404, detail=f"no module {name}")
    b = await json_body(request)
    async def lines():
        ok = False
        for dep in modules.ALL[name]["spec"].get("needs", []):
            if not modules._ready(dep):
                async for p in drivers.install(dep, modules.ALL[dep]["spec"], system=b.get("system")): yield json.dumps(p) + "\n"
        async for p in drivers.install(name, modules.ALL[name]["spec"], str(b.get("driver") or ""), b.get("options"), b.get("system")):
            ok = ok or p.get("status") == "success"
            yield json.dumps(p) + "\n"
        if ok and b.get("activate", True) and not modules.ALL[name]["active"]:
            modules.activate(name)
            modules.remember_active(name)
            yield json.dumps({"status": "active", "capabilities": modules.ALL[name]["spec"].get("provides", [])}) + "\n"
    return ndjson(lines())

@router.delete("/modules/{name}")
async def module_remove(request, name: str):
    """Its driver record and environment. Models and results are not touched."""
    if not request.query_params.get("confirm"): raise HTTPException(status_code=400, detail="destructive - send ?confirm=1")
    await modules.deactivate(name)
    drivers.remove(name)
    return modules.describe(name)

# --- Policy: the rules a manager may change, and the versions kept of them ---

@router.get("/policy")
async def policy(request: Request): return {**settings.manager_view(), "effective": {k: settings.get(k) for k in ("scheduler", "resources", "defaults", "locations")}}

@router.put("/policy")
async def policy_set(request: Request):
    b = await json_body(request)
    try: v = settings.set_manager(b.get("rules") or {}, str(b.get("source") or request.state.key.get("name", "")))
    except ValueError as e: raise HTTPException(status_code=403, detail=str(e))
    journal.event("policy.set", version=v["version"], source=b.get("source"))
    modules.stale()
    jobs.kick()
    return v

@router.post("/policy/rollback")
async def policy_rollback(request: Request):
    try: v = settings.rollback((await json_body(request))["version"])
    except (ValueError, KeyError) as e: raise HTTPException(status_code=400, detail=str(e))
    modules.stale()
    return v

@router.route("/settings", ("PATCH",))
async def setting_set(request):
    """{"path": "colibri.ram_gb", "value": 20}: one value, with every other kept and the old version saved. A service using it picks it up at its next start, which the scheduler brings about when it is idle."""
    b = await json_body(request)
    try: v = settings.set_path(str(b["path"]), b.get("value"), str(b.get("source") or request.state.key.get("name", "")))
    except (ValueError, KeyError) as e: raise HTTPException(status_code=403, detail=str(e))
    journal.event("policy.set", version=v["version"], path=b["path"])
    modules.stale()
    jobs.kick()
    return {"path": b["path"], "value": settings.get(str(b["path"])), "version": v["version"]}

# --- Keys ---

@router.get("/keys")
async def keys_list(request: Request): return {"keys": auth.list_keys(), "open": auth.is_open()}

@router.post("/keys")
async def keys_new(request: Request):
    """The key itself appears in this one answer only."""
    b = await json_body(request)
    try: k = auth.new_key(str(b.get("name") or "unnamed"), str(b.get("scope") or "infer"))
    except ValueError as e: raise HTTPException(status_code=400, detail=str(e))
    return {"key": k, "scope": b.get("scope") or "infer"}

@router.delete("/keys/{key_id}")
async def keys_revoke(request: Request, key_id: str): return {"revoked": auth.revoke(key_id)}
