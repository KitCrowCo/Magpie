"""modules/wake_train/worker.py - trains a wake word (an openWakeWord model) for any phrase on this machine and puts it beside the speech program's wake words, where Lyrebird can use it at once.
The training itself is an outside program, openwakeword-trainer (MIT): Piper makes thousands of synthetic speakers saying the phrase and near-misses, they are mixed with room and background sounds, and a small network is trained and exported to ONNX.
POST /api/train streams the trainer's progress as NDJSON lines until it ends. Magpie runs it as a background job, so this program counts as busy (and keeps its memory lease) for the whole run, and a portal that goes away does not stop it. Cancelling the job stops the training.
GET /api/train is the state of the latest run, kept on disk; POST /api/train/stop ends a run.
The trainer's downloads (about 15 GB: features of 2000 hours of negative audio, a Piper voice model, room and noise samples) and its work stay under WAKE_TRAIN_DATA, so the next phrase, or a run started again after a stop, does not fetch or make them again."""
import os, re, sys, json, time, shutil, signal, asyncio
from pathlib import Path
import yaml
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse

TRAINER, DATA, WAKE_DIR = Path(os.environ["WAKE_TRAINER"]), Path(os.environ["WAKE_TRAIN_DATA"]), Path(os.environ["WAKE_DIR"])
STATE = DATA / "state.json"
KEEP_LINES = 400   # the trainer's latest output lines kept in the state (the whole log is in log/<name>.log)
TUNABLE = {"n_samples": int, "n_samples_val": int, "steps": int, "layer_size": int, "tts_batch_size": int, "augmentation_rounds": int, "target_false_positives_per_hour": float}   # trainer settings a request may change; the rest stay as its example config has them

app = FastAPI()
RUN: dict = {"proc": None}

# --- State ---

def _state() -> dict: return json.loads(STATE.read_text()) if STATE.exists() else {"status": "idle"}
def _save(s: dict):
    STATE.with_suffix(".tmp").write_text(json.dumps(s))
    STATE.with_suffix(".tmp").replace(STATE)
def _running() -> bool: return bool(RUN["proc"]) and RUN["proc"].returncode is None

def _link():
    """The trainer writes data/, output/ and export/ beside itself: each points at a folder under WAKE_TRAIN_DATA, so the bulk is kept where the machine keeps its audio models, not inside Magpie's own state."""
    for n in ("data", "output", "export", "configs-run", "log"): (DATA / n).mkdir(parents=True, exist_ok=True)
    for n in ("data", "output", "export"):
        p = TRAINER / n
        if p.is_symlink() and p.resolve() == (DATA / n).resolve(): continue
        if p.exists() and not p.is_symlink(): raise HTTPException(status_code=409, detail=f"{p} is a real folder (an earlier run by hand?): move what it holds into {DATA / n} and remove it, so the trainer's data is kept in one place")
        if p.is_symlink(): p.unlink()
        p.symlink_to(DATA / n, target_is_directory=True)

def name_of(phrase: str) -> str: return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]", "_", phrase.lower())).strip("_")[:48] or "wake_word"   # the model's file name: the phrase in lower-case letters and digits ("Hey Tessa" -> hey_tessa)

def _config(b: dict) -> tuple:
    """The trainer's example config with this request's phrase, near-misses and tuned values, written for this run; (name, path)."""
    phrase = " ".join(str(b.get("phrase") or "").split())
    if not phrase: raise HTTPException(status_code=400, detail="phrase: the words to wake on (e.g. hey tessa)")
    cfg, name = yaml.safe_load((TRAINER / "configs" / "hey_echo.yaml").read_text()), re.sub(r"[^a-z0-9_]", "", str(b.get("name") or "")) or name_of(phrase)
    cfg.update(model_name=name, target_phrase=[phrase, *[x for x in (" ".join(str(a).split()) for a in b.get("also") or []) if x]], custom_negative_phrases=[x for x in (" ".join(str(n).split()) for n in b.get("negatives") or []) if x])
    cfg.update({k: t(b[k]) for k, t in TUNABLE.items() if b.get(k) not in (None, "")})
    (path := DATA / "configs-run" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return name, path

def defaults() -> dict:
    """What a run uses unless asked otherwise (the trainer's example config)."""
    cfg = yaml.safe_load((TRAINER / "configs" / "hey_echo.yaml").read_text())
    return {k: cfg.get(k) for k in TUNABLE}

def _place(name: str) -> list:
    """The trained model (and its weights file, when the export keeps them apart) copied into the speech program's wake word folder; the paths written."""
    WAKE_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for src in [(DATA / "export" / f"{name}.onnx"), (DATA / "export" / f"{name}.onnx.data")]:
        if src.exists(): out.append(str(shutil.copy2(src, WAKE_DIR / src.name)))
    if not out: raise RuntimeError(f"""the trainer finished but left no {name}.onnx in {DATA / "export"}""")
    return out

def _fresh(name: str):
    """Training again from the start for this name: its clips, features and model removed (the shared downloads stay)."""
    for p in [DATA / "output" / name, DATA / "output" / f"{name}.onnx", DATA / "output" / f"{name}.onnx.data", DATA / "export" / f"{name}.onnx", DATA / "export" / f"{name}.onnx.data"]:
        shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)

STEP = re.compile(r"\[(\d+)/(\d+)\]\s+([\w-]+)")

# --- Routes ---

@app.get("/health")
async def health(): return {"status": "ok", "training": _running(), "trainer": TRAINER.exists()}

@app.get("/api/train")
async def train_state(): return {**_state(), "running": _running(), "defaults": defaults(), "data": str(DATA), "wake_dir": str(WAKE_DIR)}

@app.post("/api/train/stop")
async def train_stop():
    if not _running(): return {"stopped": False, "status": _state().get("status")}
    os.killpg(RUN["proc"].pid, signal.SIGTERM)   # the trainer starts children of its own (clip making, training): its whole group ends
    try: await asyncio.wait_for(RUN["proc"].wait(), 30)
    except asyncio.TimeoutError: os.killpg(RUN["proc"].pid, signal.SIGKILL)
    return {"stopped": True}

@app.post("/api/train")
async def train(request: Request):
    """body: {phrase, also? (other phrasings that should wake it too), negatives? (near-misses that must not), name? (file name; default from the phrase), fresh? (start over for this name), and any of n_samples, n_samples_val, steps, layer_size, tts_batch_size, augmentation_rounds, target_false_positives_per_hour}."""
    if _running(): raise HTTPException(status_code=409, detail=f"""already training {_state().get("name")}: one at a time on a machine (POST /api/train/stop ends it)""")
    b = await request.json()
    _link()
    name, cfg = _config(b)
    if b.get("fresh"): _fresh(name)
    log = DATA / "log" / f"{name}.log"
    st = {"status": "running", "name": name, "phrase": b.get("phrase"), "config": str(cfg), "log": str(log), "started": time.time(), "ended": 0, "step": "", "step_n": 0, "steps_total": 0, "lines": [], "placed": [], "error": ""}
    _save(st)
    RUN["proc"] = await asyncio.create_subprocess_exec(sys.executable, "-u", str(TRAINER / "train_wakeword.py"), "--config", str(cfg), cwd=str(TRAINER), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    async def lines():
        last = 0.0
        try:
            with open(log, "a") as lf:
                async for raw in RUN["proc"].stdout:
                    line = raw.decode(errors="replace").rstrip()
                    lf.write(line + "\n")
                    st["lines"] = (st["lines"] + [line])[-KEEP_LINES:]
                    if m := STEP.search(line): st.update(step=m[3], step_n=int(m[1]), steps_total=int(m[2]))
                    if time.time() - last > 2.0: _save(st); last = time.time()
                    yield json.dumps({"status": st["step"] or "starting", "step": st["step_n"], "of": st["steps_total"], "line": line}) + "\n"
            rc = await RUN["proc"].wait()
            if rc == 0:
                st.update(status="done", placed=_place(name))
                yield json.dumps({"status": "done", "placed": st["placed"], "result": {"name": name, "placed": st["placed"]}}) + "\n"
            else:
                st.update(status="stopped" if rc in (-signal.SIGTERM, -signal.SIGKILL) else "failed", error=f"""the trainer ended with code {rc} at step {st["step"] or "(before the first step)"}: its last lines say why""")
                yield json.dumps({"status": st["status"], "error": st["error"]}) + "\n"
        except Exception as e:
            st.update(status="failed", error=str(e))
            raise
        finally:
            if _running():   # the job was cancelled (its caller asked to stop): the training stops with it
                os.killpg(RUN["proc"].pid, signal.SIGTERM)
                st.update(status="stopped")
            st["ended"] = time.time()
            _save(st)
    return StreamingResponse(lines(), media_type="application/x-ndjson")
