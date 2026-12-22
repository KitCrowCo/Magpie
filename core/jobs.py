"""core/jobs.py - every piece of work is a Job, whatever engine does it: the same queue, the same status, the same cancel, the same statistics.
A job runs in a task of its own and writes events to a queue the HTTP answer reads from. So a client going away, a cancel and a kill all work the same way, and none of them relies on the engine.
The scheduler holds requests here instead of in each engine's own queue. It prefers work for what is already loaded, so two models alternating on one node do not reload for every request; after scheduler.max_hold_s the oldest waiting job wins and what stands in its way finishes its running work and is stopped (nothing running is ever cut off, unless scheduler.drain_max_s says so). A job with priority above 0 does not wait for max_hold_s.
Events: {"type": "text"|"thinking", "text"} {"type": "tool_calls", "calls"} {"type": "progress", ...} {"type": "result", "data"} {"type": "usage", ...} {"type": "done", "reason"} {"type": "error", "message", "status"}."""
import re, math, time, uuid, asyncio, collections, traceback
from core import settings, budget, services, journal, contract, hardware

JOBS: dict = {}                            # id -> a job not yet finished
DONE = collections.deque(maxlen=200)       # the latest finished jobs, their results kept for background callers
COUNTS = {"served": 0, "cancelled": 0, "failed": 0}
QUEUE: list = []                           # jobs waiting for a slot, in arrival order
LISTENERS: list = []                       # fn(job), called as each job ends (modules/draft takes its samples here)
_KICK = asyncio.Event()
_TASKS: set = set()
_LOADING: dict = {}                        # service name -> the task loading it

def spawn(coro) -> asyncio.Task:
    t = asyncio.create_task(coro)
    _TASKS.add(t)
    t.add_done_callback(_TASKS.discard)
    return t

def kick(): _KICK.set()
def job_of(rid: str) -> str: return rid.split(".", 1)[0]   # the portal sends <job id>.<random>: the job is everything before the first dot

def clean_id(rid: str) -> str: return re.sub(r"[^A-Za-z0-9._:-]", "_", rid or "")[:96]

class Job:
    def __init__(self, capability: str, adapter, body: dict, rid: str = "", model: str = "", session: str = "default", priority: int = 0, key: str = ""):
        self.id = clean_id(rid) or uuid.uuid4().hex[:12]
        self.capability, self.adapter, self.body, self.model, self.session, self.priority, self.key = capability, adapter, body, model, session, int(priority), key
        self.phase, self.t0, self.t_grant, self.t_first, self.out, self.task, self.outcome, self.reason = "queued", time.time(), None, None, asyncio.Queue(), None, None, ""
        self.t_moved, self.stalled = time.time(), ""   # when it last gave anything (the stall check), and why it was ended as stalled
        self.out_n = 0
        self.pieces, self.timings, self.service, self.need, self.cancelled, self.result, self.record, self.granted, self.wait_load, self.background, self.holds_slot = 0, {}, None, None, False, None, {}, asyncio.Event(), None, False, False
        JOBS[self.id] = self

    def public(self) -> dict:
        now = time.time()
        wait_s = round(((self.t_grant or now) - self.t0), 1)
        read_s = round(((self.t_first or now) - self.t_grant), 1) if self.t_grant else 0.0
        write_s = round((now - self.t_first), 1) if self.t_first else 0.0
        live_read_tps = self.timings.get("read_tps")
        if not live_read_tps and self.t_first and self.t_grant and self.record.get("prompt_est"):
            live_read_tps = round(float(self.record["prompt_est"]) / max(self.t_first - self.t_grant, 0.05), 1)
        return {
            "id": self.id, "capability": self.capability, "kind": self.capability,
            "adapter": self.adapter.name, "model": self.model, "session": self.session,
            "phase": self.phase, "priority": self.priority,
            "age_s": round(now - self.t0, 1), "wait_s": wait_s, "read_s": read_s, "write_s": write_s,
            "service": self.service.name if self.service else None,
            "timings": self.timings, "progress": self.record.get("progress"),
            "out_n": self.out_n, "prompt_est": self.record.get("prompt_est"),
            "ctx": self.record.get("ctx"), "slot": getattr(self, "_assigned_slot", None) if self.holds_slot else None,
            **({"why_queued": self.record["why_queued"]} if self.phase == "queued" and self.record.get("why_queued") else {}),
            **({"live_read_tps": live_read_tps} if live_read_tps else {}),
            **({"live_tps": round(self.out_n / max(now - self.t_first, 0.001), 1)} if self.t_first and self.out_n else {}),
        }

# --- Running one job ---

def submit(job: Job) -> Job:
    """Starts the job's task; its events are read from job.out, ending with None."""
    if job.capability != "warm": journal.event("req.start", rid=job.id, job=job_of(job.id), api=job.capability, model=job.model, session=job.session, adapter=job.adapter.name)
    job.task = spawn(_run(job))
    return job

async def _run(job: Job):
    try:
        if job.adapter.needs_service(job):
            await job.adapter.started(job.record)
            job.need = job.adapter.need(job)
            QUEUE.append(job)
            kick()
            await job.granted.wait()
            if job.wait_load: raise job.wait_load   # the load this job waited for failed
            job.phase = "reading" if job.capability in ("chat", "generate", "vision", "decide", "embed") else "running"
            job.t_grant = time.time()
            job.record.pop("why_queued", None)
            job.service.last_use = time.time()
        else:
            job.phase = "reading" if job.capability in ("chat", "generate", "vision", "decide", "embed") else "running"
            job.t_grant = time.time()
        async for ev in job.adapter.run(job, job.service):
            if ev.get("type") != "progress" or ev != job.record.get("progress"): job.t_moved = time.time()   # a program that only repeats where it is has not moved
            if job.t_first is None and ev.get("type") in ("text", "thinking", "tool_calls", "result"):
                job.t_first = time.time()
                if ev.get("type") in ("text", "thinking", "tool_calls"): job.phase = "writing"
            if ev.get("type") in ("text", "thinking"): job.out_n += 1   # pieces streamed so far: about one token each from the model programs here, so a running job's speed can be seen before its own figures come at the end
            t = ev.get("type")
            if t == "usage":
                job.timings.update({k: v for k, v in ev.items() if k != "type"})
                continue   # given once, complete, just before done
            if t == "progress": job.record["progress"] = ev
            elif t == "result": job.result = ev["data"] = contract.conform(job.capability, job.adapter.capabilities.get(job.capability, {}), ev["data"], job.adapter.name)
            elif t in ("text", "thinking"): job.pieces += 1
            elif t == "done": await job.out.put({"type": "usage", **_timings(job)})
            await job.out.put(ev)
        job.outcome = "served"
    except asyncio.CancelledError:
        if job.stalled:   # ended by the stall check: a failure its caller can send again, not a cancel
            job.outcome, job.reason = "failed", job.stalled
            await job.out.put({"type": "error", "message": job.stalled, "status": 503})
        else:
            job.outcome, job.reason = "cancelled", job.reason or "cancelled"
            await job.out.put({"type": "done", "reason": "cancelled", "error": "cancelled through the control channel"})
    except Exception as e:
        job.outcome, job.reason = "failed", str(getattr(e, "detail", "") or f"{type(e).__name__}: {e}")
        await job.out.put({"type": "error", "message": job.reason, "status": getattr(e, "status_code", 500)})
    finally:
        if job in QUEUE: QUEUE.remove(job)
        if job.holds_slot:
            job.service.active -= 1
            job.service.last_use = time.time()
            job._assigned_slot = None
            job.adapter.on_job_end(job)
        try: _finish(job)
        finally:   # a fault in the record keeping must not leave a caller waiting
            await job.out.put(None)
            kick()

def _timings(job: Job) -> dict:
    """The same figures for every job, whatever its program reports: what it says when it says it, otherwise measured here."""
    t, now = job.timings, time.time()
    since = (job.t_first or now) * 1000
    t.setdefault("gen_n_source", "program" if t.get("gen_n") is not None else "counted")
    if t.get("prompt_ms") is None and job.t_first and job.t_grant: t["prompt_ms"] = round((job.t_first - job.t_grant) * 1000, 1)
    if t.get("gen_n") is None and job.pieces: t["gen_n"] = job.pieces
    if not t.get("gen_ms") and job.pieces: t["gen_ms"] = round(now * 1000 - since, 1)
    t.update(
        total_ms=round((now - job.t0) * 1000, 1),
        wait_ms=round(((job.t_grant or now) - job.t0) * 1000, 1),
        **({"ttft_ms": round((job.t_first - job.t0) * 1000, 1)} if job.t_first else {}),
        **({"read_tps": round(float(t["prompt_n"]) / (float(t["prompt_ms"]) / 1000.0), 1)} if t.get("prompt_n") and t.get("prompt_ms") and float(t["prompt_ms"]) > 0 else {}),
        **({"tps": round(float(t["gen_n"]) / (float(t["gen_ms"]) / 1000.0), 2)} if t.get("gen_n") and t.get("gen_ms") and float(t["gen_ms"]) > 0 else {}),
    )
    return t

def _finish(job: Job):
    JOBS.pop(job.id, None)
    COUNTS[job.outcome] += 1
    now = time.time()
    wait = round((job.t_grant or now) - job.t0, 3)
    t = job.timings
    if job.capability == "warm": pass
    elif job.adapter.journal_family == "llama": journal.event("req.end", rid=job.id, job=job_of(job.id), api=job.capability, model=job.model, session=job.session, outcome=job.outcome, seconds=round(now - job.t0, 3), wait_s=wait, adapter=job.adapter.name, **t)
    else: journal.event("engine.req", name=job.adapter.name, path=job.capability, method="POST", status={"served": 200, "cancelled": 499}.get(job.outcome, 500), seconds=round(now - (job.t_grant or job.t0), 3), wait_s=wait, rid=job.id, gen=True, model=job.model, session=job.session, outcome=job.outcome, **t)
    DONE.append({"id": job.id, "kind": job.capability, "adapter": job.adapter.name, "model": job.model, "outcome": job.outcome, "reason": job.reason, "seconds": round(now - job.t0, 1), "wait_s": wait, "ended": journal.now(), "result": job.result if job.background else None, "timings": t, "machine_wh": hardware.energy_wh(job.t_grant or job.t0, now)})   # machine_wh: the whole machine at the wall while it ran (shared with whatever else ran then); None without an outlet meter
    for fn in LISTENERS:
        try: fn(job)
        except Exception as e: journal.hook_error(e)

# --- Cancel and kill: independent of the engine ---

def cancel(prefix: str) -> list:
    """One job, or every job of one portal job (an id prefix up to the first dot)."""
    ids = [k for k in JOBS if k == prefix or k.startswith(prefix + ".")]
    for k in ids:
        j = JOBS[k]
        j.phase, j.cancelled = "cancelling", True
        if getattr(j, "adapter", None) and hasattr(j.adapter, "on_cancel"): j.adapter.on_cancel(j)
        if getattr(j, "task", None): j.task.cancel()
    return ids

async def kill(scope: str = "requests", service: str = "") -> dict:
    """requests: drops every job. service: also kills that one service. server: also kills every service, at once, no state saved - the next job starts what it needs again."""
    ids = cancel_all()
    targets = [services.get(service)] if scope == "service" and services.get(service) else services.running() if scope == "server" else []
    for s in targets: await s.kill(f"control channel, scope {scope}")
    print(f"[CONTROL] kill ({scope}): {len(ids)} job(s) dropped, killed {[s.name for s in targets]}", flush=True)
    kick()
    return {"cancelled": len(ids), "killed": [s.name for s in targets], "server_killed": bool(targets)}

def cancel_all() -> list: return [i for k in list(JOBS) for i in cancel(k)]
def busy() -> bool: return bool(JOBS)
def view() -> list: return [j.public() for j in list(JOBS.values()) if hasattr(j, "public")]

# --- Scheduler ---
# adapter.need(job) answers {"service": Service, "ram_gb", "gpu_gb", "keep", "label", "load": async fn(job) that brings the service up in the configuration this job needs}. A job can run when its service is ready, not closing, has a free slot, and its configuration fits (adapter.fits).

def _grant(job: Job):
    """Takes the slot at once, so the next job in the same pass sees it taken."""
    job.service = job.need["service"]
    job.service.active += 1
    job.holds_slot = True
    QUEUE.remove(job)
    job.granted.set()

def _fail_waiting(job: Job, e: Exception):
    job.wait_load, job.service = e, None
    QUEUE.remove(job)
    job.granted.set()

async def _load(job: Job, evict: list):
    """Stops what must go, then brings the job's service up. A failed load fails every job waiting for that service, with the reason."""
    s, need = job.need["service"], job.need
    try:
        for name in evict: await services.get(name).stop(f"""{need.get("label") or s.name} needs the memory""")
        if s.running() and not job.adapter.fits(s, job):
            s.why_again = job.adapter.misfit(s, job)
            await s.stop(f"""restarting with a new configuration{f" ({s.why_again})" if s.why_again else ""}""")
        budget.lease(s.name, need.get("ram_gb", 0.0), need.get("gpu_gb", 0.0), keep=need.get("keep", False), why=job.capability, model=str(need.get("label") or job.model or ""), whole=bool(need.get("whole")))
        job.phase = "loading"
        await need["load"](job)
        if not s.ready(): raise RuntimeError(f"""{s.name} did not come up: {s.status}""")
    except Exception as e:
        print(f"[SCHED] loading {s.name} failed: {type(e).__name__}: {e}", flush=True)
        budget.release(s.name)
        for w in [w for w in QUEUE if w.need["service"] is s]: _fail_waiting(w, e)
    finally:
        _LOADING.pop(s.name, None)
        kick()

def _admits(job: Job, s) -> bool:
    """Work classes (core/pools.py): a background job (priority below 0) runs only while nothing of another class waits for the same service, and only up to scheduler.background_share of its slots (rounded up while above 0; 0 pauses background work - what runs finishes). Other jobs are always admitted."""
    if job.priority >= 0: return True
    share = float(settings.get("scheduler.background_share", 1.0))
    if share <= 0 or any(w.priority >= 0 and w.need["service"] is s for w in QUEUE): return False
    return sum(1 for j in list(JOBS.values()) if getattr(j, "holds_slot", False) and getattr(j, "priority", 0) < 0 and getattr(j, "service", None) is s) < max(1, math.ceil(s.slots * min(1.0, share)))

def _make_way(s, job: Job):
    """A program doing only background work that can step aside and go on later (its adapter's spec: "gives_way", the path that has it do so) does so for other work at once, instead of being waited for."""
    on = [j for j in JOBS.values() if j.service is s and j.holds_slot]
    if job.priority < 0 or s.closing or not on or any(j.priority >= 0 for j in on) or not (way := (getattr(on[0].adapter, "spec", None) or {}).get("gives_way")): return
    s.closing = True
    journal.event("service.gives_way", name=s.name, to=job.id, capability=job.capability)
    on[0].adapter.post_later(way["path"])

def _tick():
    """Two passes. First, everything that can run on what is already up runs: that is what keeps two alternating models from reloading per request. Then the jobs left, oldest first, may load - recording exact `why_queued` whenever a job must wait."""
    # Reap any completed/stale tasks left in _LOADING so a finished task can never wedge the queue
    for k in [k for k, t in list(_LOADING.items()) if t is None or t.done()]:
        _LOADING.pop(k, None)
    hold, now = float(settings.get("scheduler.max_hold_s", 900)), time.time()
    for job in sorted(list(QUEUE), key=lambda j: (-int(getattr(j, "priority", 0) or 0), float(getattr(j, "t0", 0) or 0))):
        s = job.need["service"]
        if s.name in _LOADING:
            job.record["why_queued"] = f"loading/stopping {s.name}"
        elif not s.ready():
            job.record["why_queued"] = f"{s.name} is {s.status}"
        elif s.closing:
            job.record["why_queued"] = f"{s.name} closing (active={s.active})"
        elif s.active >= s.slots:
            job.record["why_queued"] = f"all {s.slots} slot(s) busy on {s.name}"
        elif not job.adapter.fits(s, job):
            job.record["why_queued"] = f"reconfiguring {s.name} (loaded config does not fit request)"
        elif not _admits(job, s):
            job.record["why_queued"] = f"background priority ({job.priority}) yielding/paused"
        else:
            slot_ok, slot_why = job.adapter.slot_admits(s, job, JOBS) if hasattr(job.adapter, "slot_admits") else (True, "")
            if not slot_ok:
                job.record["why_queued"] = slot_why or f"waiting for target slot on {s.name}"
                continue
            job.record.pop("why_queued", None)
            _grant(job)
    for job in list(QUEUE):
        s = job.need["service"]
        if s.name in _LOADING or (s.ready() and not s.closing and job.adapter.fits(s, job)): continue   # being loaded, or the right service with every slot working
        if job.priority < 0 and float(settings.get("scheduler.background_share", 1.0)) <= 0:
            job.record["why_queued"] = "background work paused (scheduler.background_share=0)"
            continue
        urgent = job.priority > 0 or (job.priority == 0 and now - job.t0 > hold)   # background work never makes other work stop, however long it waits
        if s.running() and s.active:                                                                    # the same service in another configuration, still working
            job.record["why_queued"] = f"waiting for {s.active} active job(s) on {s.name} to finish before reload"
            if urgent: s.closing = True
            continue
        if s.closing:
            job.record["why_queued"] = f"waiting for {s.name} to finish stopping"
            continue
        solo = budget.alone(s.name, job.need)
        if job.need.get("whole"): job.need["ram_gb"] = budget.can_free(services.REG, s.name, alone=True)   # what there is now, not when it was asked for
        b = budget.fits(job.need.get("ram_gb", 0.0) - (budget.LEASES.get(s.name, {}).get("ram_gb", 0.0) if s.running() else 0.0), services.REG, exclude=s.name, alone=solo)
        if b["busy"]:
            job.record["blocked"] = b
            job.record["why_queued"] = f"""waiting on busy {", ".join(b["busy"])} for memory"""
            for n in b["busy"]: _make_way(services.get(n), job)
            if urgent:
                for n in b["busy"]:
                    if services.get(n).active or job.priority > 0: services.get(n).closing = True   # one at work by itself (a knowledge server reading) makes way only for someone waiting for an answer: two of them would otherwise keep stopping each other half way
            continue
        if not b["fits"] and not b["evict"]:
            job.record["why_queued"] = f"""short {b["short_gb"]} GB RAM (wait_for_memory=on)"""
            if not settings.get("scheduler.wait_for_memory", False): _fail_waiting(job, RuntimeError(f"""not enough memory for {s.name}: short {b["short_gb"]} GB with everything stoppable stopped (see resources in node.json, and /budget)"""))
            continue
        job.record["why_queued"] = f"starting {s.name}"
        budget.lease(s.name, job.need.get("ram_gb", 0.0), job.need.get("gpu_gb", 0.0), keep=job.need.get("keep", False), why=job.capability, model=str(job.need.get("label") or job.model or ""), whole=bool(job.need.get("whole")))
        s.alone = solo
        _LOADING[s.name] = spawn(_load(job, b["evict"]))

def _close_idle():
    """A service asked to make way whose work has ended stops now; so does one past its idle_stop_s with nothing waiting for it. A process that died by itself is noticed here too."""
    for s in services.REG.values(): s.reap()
    for s in services.running():
        if s.name in _LOADING or s.active or (s.own_work() and not s.closing): continue
        idle = float(s.spec.get("idle_stop_s", 0))
        if s.closing: _LOADING[s.name] = spawn(_stop(s, "making way for waiting work"))
        elif idle and s.last_use and time.time() - s.last_use > idle and not any(j.need["service"] is s for j in QUEUE) and not (budget.LEASES.get(s.name) or {}).get("stay"): _LOADING[s.name] = spawn(_stop(s, f"idle for {idle:.0f} s"))   # one set to stay loaded (budget.kept) is not stopped for being idle

async def _stop(s, why: str):
    try: await s.stop(why)
    finally:
        _LOADING.pop(s.name, None)
        kick()

def _stalls():
    """A program whose running requests have all given nothing for scheduler.stall_s (a hung server: tokens stopped, the GPU stuck) is ended: its requests fail with the reason, so callers and pools send them again, and the next request starts it afresh."""
    if (lim := float(settings.get("scheduler.stall_s", 1200))) <= 0: return
    by = {}
    for j in list(JOBS.values()):
        sv, tk = getattr(j, "service", None), getattr(j, "task", None)
        if getattr(j, "phase", "") in ("running", "reading", "writing") and sv and tk:
            by.setdefault(sv.name, (sv, []))[1].append(j)
    for s, js in by.values():
        if s.name in _LOADING or (quiet := time.time() - max(max(getattr(j, "t_moved", 0), getattr(j, "t_grant", 0) or 0) for j in js)) <= lim: continue
        why = f"stalled: none of the {len(js)} request(s) running on {s.name} gave anything for {quiet:.0f} s (scheduler.stall_s {lim:.0f}); the program was ended so they can be sent again"
        journal.event("service.stalled", name=s.name, requests=len(js), quiet_s=round(quiet), limit_s=lim)
        for j in js:
            j.stalled = why
            j.task.cancel()
        _LOADING[s.name] = spawn(_stop(s, why))

async def scheduler():
    while True:
        _KICK.clear()
        try:
            _stalls()
            _close_idle()
            _tick()
        except Exception as e:
            print(f"[SCHED] loop error (recovered): {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
        try: await asyncio.wait_for(_KICK.wait(), 2.0)
        except asyncio.TimeoutError: pass
