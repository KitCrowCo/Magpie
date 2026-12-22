"""modules/lora_train/worker.py - trains an adapter (LoRA) for a text model this machine runs, on conversations the portal sends.
One training at a time. Each is a process of its own (trainer.py) that may take days: it keeps a checkpoint as it goes, can be told to step aside (POST /api/stop) and goes on from there when asked again for the same name (POST /api/train without examples).
What it makes is a new file in the machine's loras folder, <name>-v<number>.gguf, with a .json beside it saying what it was made from and how it did on examples it never saw. An earlier version is never written over.
Everything of a training in progress is in <data>/<name>/: job.json, examples.jsonl, state.json, log.txt, work/ (checkpoints) and what the trainer's library writes where it runs."""
import os, re, sys, json, time, shutil, signal, asyncio
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse

DATA, MODELS, LORAS, HERE = Path(os.environ["LORA_TRAIN_DATA"]), Path(os.environ["TEXT_MODELS"]), Path(os.environ["LORAS"]), Path(__file__).parent
KNOBS = ("rank", "alpha", "epochs", "rate", "batch", "max_tokens", "experts", "held_out", "keep_every_s")
STEP_ASIDE_S = 240   # how long a training told to stop may take to keep its checkpoint before it is ended without one
app = FastAPI()
RUN: dict = {"proc": None, "name": ""}

def _dir(name) -> Path:
    if not (n := re.sub(r"[^a-z0-9_-]", "", str(name or "").lower())): raise HTTPException(status_code=400, detail="name: letters, digits, _ and - (it becomes the adapter's file name)")
    return DATA / n

def _read(p: Path) -> dict: return json.loads(p.read_text()) if p.exists() else {}
def _write(p: Path, o: dict):
    p.with_suffix(".tmp").write_text(json.dumps(o, ensure_ascii=False))
    p.with_suffix(".tmp").replace(p)
def _running() -> bool: return bool(RUN["proc"]) and RUN["proc"].returncode is None

def _model(name: str) -> Path:
    """The model's file, by the name this machine lists it under (its file name, with or without folder). A model kept in Ollama's own store has no such file."""
    same = lambda x: re.sub(r":latest$|\.gguf$", "", str(x).strip().lower().replace("\\", "/").rsplit("/", 1)[-1])
    files = [f for root in (MODELS, Path(os.environ["MODELS_ROOT"]) / "gguf_local") for f in sorted(root.rglob("*.gguf")) if "mmproj" not in f.name.lower() and not {"loras", "cache", "_training"} & set(f.relative_to(root).parts[:-1])]
    if hit := next((f for f in files if same(name) == same(f.name)), None): return hit
    raise HTTPException(status_code=404, detail=f"""no GGUF file for {name!r} under {MODELS}: an adapter is trained on the model's own file (there: {", ".join(dict.fromkeys(f.stem for f in files)) or "none"})""")

def _next(name: str) -> Path:
    taken = [int(m[1]) for f in LORAS.glob(f"{name}-v*.gguf") if (m := re.search(r"-v(\d+)\.gguf$", f.name))]
    return LORAS / f"{name}-v{max(taken, default=0) + 1}.gguf"

@app.post("/api/train")
async def train(request: Request):
    """body: {name, model?, examples? (a list of {"messages": [...]} ending with the answer to learn from), rank?, alpha?, epochs?, rate?, batch?, max_tokens?, experts?, held_out?, keep_every_s?, anew? (true: an unfinished one of that name is given up)}. With examples a new training begins; without, the one of that name goes on. Streams its lines, the last one {"status": "done" | "paused" | "failed"}."""
    if _running(): raise HTTPException(status_code=409, detail=f"""already training {RUN["name"]}: one at a time on a machine""")
    b = await request.json()
    d = _dir(b.get("name"))
    if b.get("examples"):
        if (d / "work").exists() and _read(d / "state.json").get("status") != "done" and not b.get("anew"): raise HTTPException(status_code=409, detail=f"a training of {d.name} is not finished: let it go on, or begin anew")
        if (d / "work").exists(): shutil.rmtree(d / "work")   # checkpoints only: every finished adapter is in the loras folder
        model = _model(b.get("model"))
        (d / "work").mkdir(parents=True)
        LORAS.mkdir(parents=True, exist_ok=True)
        (d / "examples.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in b["examples"]), encoding="utf-8")
        _write(d / "job.json", {**{k: b[k] for k in KNOBS if b.get(k) not in (None, "")}, "model": str(model), "examples": str(d / "examples.jsonl"), "work": str(d / "work"), "to": str(_next(d.name))})
        _write(d / "state.json", {"name": d.name, "model": model.stem, "examples": len(b["examples"]), "began": time.time(), "worked_s": 0})
    elif not (d / "job.json").exists() or _read(d / "state.json").get("status") == "done": raise HTTPException(status_code=404, detail=f"nothing of {d.name} to go on with: send examples")
    st = {**_read(d / "state.json"), "status": "running", "said": "starting", "error": "", "since": time.time()}
    _write(d / "state.json", st)
    with open(d / "log.txt", "a") as log: RUN.update(name=d.name, proc=await asyncio.create_subprocess_exec(sys.executable, str(HERE / "trainer.py"), str(d / "job.json"), cwd=str(d), stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=log, limit=2 ** 20))
    q = asyncio.Queue()
    RUN["task"] = asyncio.create_task(_follow(d, st, RUN["proc"], q))   # goes on, and keeps the record, whether or not anyone listens
    async def lines():
        while (o := await q.get()) is not None: yield json.dumps(o, ensure_ascii=False) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson")

async def _follow(d: Path, st: dict, proc, q: asyncio.Queue):
    """Keeps the training's record from the lines of its process until that ends, and passes them on."""
    end, before = "", st.get("worked_s") or 0
    async for raw in proc.stdout:
        o = json.loads(raw)
        if "status" in o: st["said"] = o["status"]
        if "held_out" in o: st[o["when"]] = o["held_out"]
        if "paused" in o: end = "paused"
        if "error" in o: end, st["error"] = "failed", o["error"]
        if "result" in o: end, st["result"] = "done", o["result"]
        st.update({k: o[k] for k in ("step", "of", "loss", "left_s", "gpu", "trained", "held_out_n") if k in o}, worked_s=round(before + time.time() - st["since"]), moved=time.time())
        _write(d / "state.json", st)
        if "error" not in o: await q.put(o)
    rc = await proc.wait()
    if not end and RUN.pop("asked", ""): end = "paused"   # told to stop before it could write a line, or ended because it took too long over it: the last checkpoint stands
    if not end: end, st["error"] = "failed", f"""the trainer ended with code {rc}{" (killed: most likely out of memory)" if rc == -signal.SIGKILL else ""}; its log: {d / "log.txt"}"""
    RUN.pop("asked", "")
    if end == "done": _write(LORAS / (Path(st["result"]["lora"]).stem + ".json"), {**st["result"], "made": time.strftime("%Y-%m-%d %H:%M"), "worked_s": st["worked_s"]})
    st.update(status=end, since=0, worked_s=round(before + time.time() - st["since"]))
    _write(d / "state.json", st)
    await q.put({"status": end, **({"error": st["error"]} if st["error"] else {}), **({"result": st["result"]} if end == "done" else {})})
    await q.put(None)

async def _overdue(proc):
    await asyncio.sleep(STEP_ASIDE_S)
    if proc.returncode is None: proc.kill()

@app.post("/api/stop")
async def stop():
    """Tells the training to step aside: answers at once, and the training ends by itself, as paused, with a checkpoint."""
    if not _running(): return {"stopping": ""}
    if not RUN.get("asked"):
        RUN["asked"] = True
        RUN["proc"].terminate()
        RUN["guard"] = asyncio.create_task(_overdue(RUN["proc"]))
    return {"stopping": RUN["name"]}

@app.on_event("shutdown")
async def leave():
    """The program is being ended: what is training keeps its checkpoint first."""
    if _running():
        await stop()
        await RUN["task"]

@app.get("/health")
async def health(): return {"status": "ok", "working": _running()}

@app.get("/api/state")
async def state():
    """Every training kept here ({name, status, said, step, of, loss, left_s, before, after, error, result, ...}) and every adapter made ("made": what its .json says)."""
    return {"running": RUN["name"] if _running() else "", "trainings": [{**s, **({"status": "paused"} if s.get("status") == "running" and not (_running() and RUN["name"] == s["name"]) else {})} for f in sorted(DATA.glob("*/state.json")) if (s := _read(f))], "made": sorted((_read(f) for f in LORAS.glob("*-v*.json")), key=lambda x: str(x.get("made")), reverse=True)}
