"""modules/voice_train/worker.py - makes a fast voice of one's own: a Piper voice fine-tuned on recordings of one speaker, exported beside the speech program's Piper voices, where Lyrebird lists it like any other voice.
The work is in three parts, each started from the portal and kept on disk between them:
1. Prepare: recordings dropped into <voice>/incoming/ (by hand, or sent with POST /api/add) are transcribed with a local Whisper model (word timings), cut into clips of at most CLIP_MAX_S at word gaps, resampled to the training rate and listed in <voice>/rows.json, each with its words and a "keep" mark to correct by hand. A recording already prepared is not read again until it changes.
2. Train: piper1-gpl (GPL-3.0) fine-tunes a base checkpoint (rhasspy/piper-checkpoints, medium quality) on the kept clips, for as many more epochs as asked; a run started again carries on from its latest checkpoint.
3. Export: the latest checkpoint to <lang>-<voice>-medium.onnx (+ .onnx.json) in the Piper voices folder; the export it replaces is kept as .previous. Possible while training goes on, to listen to how far it has come.
One prepare or training at a time on a machine; both stream their progress as NDJSON lines and run as background jobs (busy while they run, and a portal that goes away does not stop them)."""
import os, re, sys, json, time, base64, shutil, signal, asyncio
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse

DATA, VOICES_DIR, WHISPER_DIR, PIPER_SRC = Path(os.environ["VOICE_TRAIN_DATA"]), Path(os.environ["PIPER_VOICES_DIR"]), Path(os.environ["WHISPER_DIR"]), Path(os.environ["PIPER_SRC"])
STT_MODEL = os.getenv("VOICE_TRAIN_STT", "small")
RATE, CLIP_MAX_S, CLIP_MIN_S = 22050, float(os.getenv("VOICE_TRAIN_CLIP_MAX_S", "12")), float(os.getenv("VOICE_TRAIN_CLIP_MIN_S", "1.0"))   # medium-quality Piper voices are 22050 Hz; clips longer than CLIP_MAX_S train poorly and cost memory
BASES_REPO = "rhasspy/piper-checkpoints"
KEEP_LINES = 400
AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".webm", ".mkv", ".mp4"}

app = FastAPI()
RUN: dict = {"proc": None, "task": None, "kind": ""}

# --- Kept on disk ---

def _vdir(voice: str) -> Path:
    if not (v := re.sub(r"[^a-z0-9_]", "", str(voice or "").lower())): raise HTTPException(status_code=400, detail="voice: a name of letters, digits and _ (it becomes the voice's file name)")
    return DATA / v
def _rows(v: Path) -> list: return json.loads((v / "rows.json").read_text()) if (v / "rows.json").exists() else []
def _write(p: Path, obj):
    p.with_suffix(".tmp").write_text(json.dumps(obj))
    p.with_suffix(".tmp").replace(p)
def _state() -> dict: return json.loads((DATA / "state.json").read_text()) if (DATA / "state.json").exists() else {"status": "idle"}
def _save(s: dict): _write(DATA / "state.json", s)
def _running() -> bool: return bool(RUN["proc"] and RUN["proc"].returncode is None) or bool(RUN["task"] and not RUN["task"].done())
def _busy():
    if _running(): raise HTTPException(status_code=409, detail=f"""already {RUN["kind"] or "working"} ({_state().get("voice", "")}): one at a time on a machine (POST /api/stop ends it)""")

def _latest_ckpt(v: Path):
    """The newest checkpoint a training of this voice wrote, or None."""
    return max((v / "runs").rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, default=None) if (v / "runs").exists() else None
def _epoch(ckpt) -> int: return int(m[1]) if ckpt and (m := re.search(r"epoch=(\d+)", Path(ckpt).name)) else 0

def summary(v: Path) -> dict:
    rows = _rows(v)
    kept = [r for r in rows if r.get("keep")]
    ck = _latest_ckpt(v)
    waiting = [f.name for f in sorted((v / "incoming").glob("*")) if f.suffix.lower() in AUDIO and _done(v).get(f.name) != f.stat().st_mtime] if (v / "incoming").exists() else []
    return {"voice": v.name, "clips": len(rows), "kept": len(kept), "kept_min": round(sum(r["seconds"] for r in kept) / 60, 1), "unsure": sum(1 for r in rows if r.get("unsure") and r.get("keep")), "waiting": waiting, "incoming": str(v / "incoming"),
            "checkpoint": ck.name if ck else "", "epoch": _epoch(ck), "base": json.loads((v / "base.json").read_text()) if (v / "base.json").exists() else {}, "exported": sorted(p.name for p in VOICES_DIR.glob(f"*-{v.name}-medium.onnx"))}

def _done(v: Path) -> dict: return json.loads((v / "done.json").read_text()) if (v / "done.json").exists() else {}

# --- Prepare: recordings into clips with their words ---

def _whisper():
    from faster_whisper import WhisperModel
    local = WHISPER_DIR / STT_MODEL
    try: return WhisperModel(str(local) if (local / "model.bin").exists() else STT_MODEL, device="cpu", compute_type="int8", download_root=str(WHISPER_DIR), local_files_only=True, cpu_threads=os.cpu_count() or 4)
    except Exception as e: raise RuntimeError(f"the Whisper model {STT_MODEL!r} is not in {WHISPER_DIR} ({type(e).__name__}: {e}): install speech-to-text in this machine's speech program first (it fetches the model), or set this program's stt option to one that is there") from e

def _cuts(segs) -> list:
    """[(start, end, text, unsure)]: each recognised stretch cut at word gaps into clips of at most CLIP_MAX_S; shorter than CLIP_MIN_S dropped; unsure when the recogniser was (its average log-probability under -0.8)."""
    out = []
    for s in segs:
        words, unsure = [w for w in (s.words or []) if w.word.strip()], s.avg_logprob < -0.8
        while words:
            n = max(1, max((i + 1 for i in range(len(words)) if words[i].end - words[0].start <= CLIP_MAX_S), default=1))
            if n < len(words):   # too long: end at the widest gap inside the allowed length, past its middle
                gaps = [(words[i + 1].start - words[i].end, i + 1) for i in range(max(1, n // 2) - 1, n - 1)]
                n = max(gaps)[1] if gaps else n
            part, words = words[:n], words[n:]
            if part[-1].end - part[0].start >= CLIP_MIN_S: out.append((part[0].start, part[-1].end, "".join(w.word for w in part).strip(), unsure))
    return out

def _prepare(v: Path, lang: str, say) -> dict:
    """Every recording in incoming/ not prepared since it last changed: transcribed, cut, resampled, listed. Its earlier clips are replaced (their hand corrections with them)."""
    import librosa, soundfile as sf
    (v / "clips").mkdir(parents=True, exist_ok=True)
    done, rows, model, added = _done(v), _rows(v), None, 0
    todo = [f for f in sorted((v / "incoming").glob("*")) if f.suffix.lower() in AUDIO and done.get(f.name) != f.stat().st_mtime]
    for k, f in enumerate(todo, 1):
        say(f"[{k}/{len(todo)}] {f.name}: listening")
        model = model or _whisper()
        segs, info = model.transcribe(str(f), word_timestamps=True, vad_filter=True, language=lang or None)
        cuts = _cuts(list(segs))
        audio, _ = librosa.load(str(f), sr=RATE, mono=True)
        for old in [r for r in rows if r["src"] == f.name]: (v / "clips" / old["file"]).unlink(missing_ok=True)
        rows = [r for r in rows if r["src"] != f.name]
        stem = re.sub(r"[^A-Za-z0-9_-]", "_", f.stem)[:40]
        for n, (a, b, text, unsure) in enumerate(cuts, 1):
            name = f"{stem}-{n:04d}.wav"
            sf.write(str(v / "clips" / name), audio[max(0, int((a - 0.05) * RATE)):int((b + 0.1) * RATE)], RATE)
            rows.append({"id": name[:-4], "file": name, "src": f.name, "start": round(a, 2), "end": round(b, 2), "seconds": round(b - a + 0.15, 2), "text": text, "keep": True, "unsure": unsure, "lang": info.language})
        added += len(cuts)
        done[f.name] = f.stat().st_mtime
        _write(v / "rows.json", rows)
        _write(v / "done.json", done)
        say(f"[{k}/{len(todo)}] {f.name}: {len(cuts)} clip(s) ({info.language})")
    return {"recordings": len(todo), "clips_added": added, **summary(v)}

# --- Train and export ---

def bases() -> list:
    """The medium-quality base checkpoints on offer ([{path, lang, name}]), asked of Hugging Face once and kept (an empty list when it cannot be reached and nothing is kept)."""
    kept = DATA / "_bases" / "list.json"
    if kept.exists() and time.time() - kept.stat().st_mtime < 7 * 86400: return json.loads(kept.read_text())
    try:
        from huggingface_hub import list_repo_files
        out = sorted({str(Path(f).parent): {"path": str(Path(f).parent), "file": f, "lang": f.split("/")[1], "name": f.split("/")[2]} for f in list_repo_files(BASES_REPO, repo_type="dataset") if f.endswith(".ckpt") and "/medium/" in f}.values(), key=lambda b: b["path"])
    except Exception: return json.loads(kept.read_text()) if kept.exists() else []
    kept.parent.mkdir(parents=True, exist_ok=True)
    _write(kept, out)
    return out

def _base_ckpt(path: str) -> Path:
    from huggingface_hub import hf_hub_download
    b = next((b for b in bases() if b["path"] == path), None)
    if not b: raise HTTPException(status_code=400, detail=f"base {path!r} is not a medium-quality checkpoint in {BASES_REPO} (GET /api/bases lists them)")
    return Path(hf_hub_download(BASES_REPO, b["file"], repo_type="dataset", cache_dir=str(DATA / "_bases")))

def _csv(v: Path) -> int:
    rows = [r for r in _rows(v) if r.get("keep") and r["text"].strip()]
    (v / "metadata.csv").write_text("".join(f"""{r["file"]}|{" ".join(r["text"].replace("|", " ").split())}\n""" for r in rows))
    return len(rows)

STEP = re.compile(r"Epoch (\d+)")

@app.post("/api/train")
async def train(request: Request):
    """body: {voice, base? (a medium checkpoint folder, e.g. en/en_US/lessac/medium; asked only for the first run of a voice), espeak? (espeak-ng voice, default en-us), epochs? (how many more, default 1000), batch_size? (default 16)}. Carries on from the voice's latest checkpoint when it has one."""
    _busy()
    b = await request.json()
    v = _vdir(b.get("voice"))
    if (n := _csv(v)) < 20: raise HTTPException(status_code=400, detail=f"{n} kept clip(s) with words: prepare more recordings first (an hour or more of speech is a good aim)")
    base = json.loads((v / "base.json").read_text()) if (v / "base.json").exists() else {"path": b.get("base") or "en/en_US/lessac/medium", "espeak": b.get("espeak") or "en-us"}
    _write(v / "base.json", base)
    start = _latest_ckpt(v) or await asyncio.to_thread(_base_ckpt, base["path"])
    target = _epoch(start) + int(b.get("epochs") or 1000)
    (v / "runs").mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "piper.train", "fit", "--data.voice_name", v.name, "--data.csv_path", str(v / "metadata.csv"), "--data.audio_dir", str(v / "clips"), "--model.sample_rate", str(RATE), "--data.espeak_voice", base["espeak"], "--data.cache_dir", str(v / "cache"), "--data.config_path", str(v / "config.json"), "--data.batch_size", str(int(b.get("batch_size") or 16)), "--trainer.max_epochs", str(target), "--trainer.default_root_dir", str(v / "runs"), "--ckpt_path", str(start)]
    log = v / "train.log"
    st = {"status": "running", "kind": "training", "voice": v.name, "clips": n, "from": start.name, "epoch_from": _epoch(start), "epoch_to": target, "epoch": _epoch(start), "log": str(log), "started": time.time(), "ended": 0, "lines": [], "error": ""}
    _save(st)
    RUN.update(kind="training", proc=await asyncio.create_subprocess_exec(*cmd, cwd=str(PIPER_SRC), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"}))
    async def lines():
        last = 0.0
        try:
            with open(log, "a") as lf:
                async for raw in RUN["proc"].stdout:
                    for line in re.split(r"[\r\n]+", raw.decode(errors="replace")):   # a progress bar redraws with carriage returns
                        if not line.strip(): continue
                        lf.write(line + "\n")
                        if m := STEP.search(line): st["epoch"] = int(m[1])
                        st["lines"] = (st["lines"] + [line])[-KEEP_LINES:]
                    if time.time() - last > 5.0:
                        _save(st)
                        last = time.time()
                        yield json.dumps({"status": f"""epoch {st["epoch"]} of {target}""", "epoch": st["epoch"], "of": target}) + "\n"
            rc = await RUN["proc"].wait()
            st.update(status="done" if rc == 0 else "stopped" if rc in (-signal.SIGTERM, -signal.SIGKILL) else "failed", error="" if rc in (0, -signal.SIGTERM, -signal.SIGKILL) else f"the training ended with code {rc}: its last lines say why")
            yield json.dumps({"status": st["status"], **({"error": st["error"]} if st["error"] else {"result": summary(v)})}) + "\n"
        finally:
            if RUN["proc"].returncode is None: os.killpg(RUN["proc"].pid, signal.SIGTERM); st["status"] = "stopped"   # the job was cancelled: the training stops with it (its latest checkpoint stays)
            st["ended"] = time.time()
            _save(st)
    return StreamingResponse(lines(), media_type="application/x-ndjson")

@app.post("/api/prepare")
async def prepare(request: Request):
    """body: {voice, lang? (the recordings' language for the recogniser; empty: found per recording)}. Streams one line per recording."""
    _busy()
    b = await request.json()
    v = _vdir(b.get("voice"))
    (v / "incoming").mkdir(parents=True, exist_ok=True)
    q: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    st = {"status": "running", "kind": "preparing", "voice": v.name, "started": time.time(), "ended": 0, "lines": [], "error": ""}
    _save(st)
    def say(line: str):
        st["lines"] = (st["lines"] + [line])[-KEEP_LINES:]
        loop.call_soon_threadsafe(q.put_nowait, {"status": line})
    async def work():
        try:
            r = await asyncio.to_thread(_prepare, v, b.get("lang") or "", say)
            st.update(status="done")
            await q.put({"status": "done", "result": r})
        except Exception as e:
            st.update(status="failed", error=f"{type(e).__name__}: {e}")
            await q.put({"status": "failed", "error": st["error"]})
        finally:
            st["ended"] = time.time()
            _save(st)
            await q.put(None)
    RUN.update(kind="preparing", task=asyncio.create_task(work()))
    async def lines():
        while (ev := await q.get()) is not None: yield json.dumps(ev) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson")

@app.post("/api/export")
async def export(request: Request):
    """body: {voice}. The latest checkpoint as a Piper voice, <lang>-<voice>-medium.onnx in the Piper voices folder (the one it replaces kept as .previous): {"voice", "file", "epoch"}."""
    v = _vdir((await request.json()).get("voice"))
    if not (ck := _latest_ckpt(v)): raise HTTPException(status_code=409, detail="nothing trained yet: Train first (an export is possible as soon as the first checkpoint is written)")
    if not (v / "config.json").exists(): raise HTTPException(status_code=409, detail=f"""{v / "config.json"} is missing: the training writes it when it starts""")
    lang = (json.loads((v / "config.json").read_text()).get("language") or {}).get("code") or "en_US"
    name = f"{lang}-{v.name}-medium"
    out, tmp = VOICES_DIR / f"{name}.onnx", v / f"{name}.onnx"
    p = await asyncio.create_subprocess_exec(sys.executable, "-m", "piper.train.export_onnx", "--checkpoint", str(ck), "--output-file", str(tmp), cwd=str(PIPER_SRC), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    said = (await p.communicate())[0].decode(errors="replace")
    if p.returncode != 0: raise HTTPException(status_code=500, detail=f"the export ended with code {p.returncode}: {said[-1500:]}")
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    for f in (out, out.with_name(out.name + ".json")):
        if f.exists(): f.replace(f.with_name(f.name + ".previous"))
    shutil.move(str(tmp), out)
    shutil.copy2(v / "config.json", out.with_name(out.name + ".json"))
    return {"voice": name, "file": str(out), "epoch": _epoch(ck), "checkpoint": ck.name}

# --- Clips: add, look at, correct ---

@app.post("/api/add")
async def add(request: Request):
    """body: {voice, files: [{name, audio_b64}]}: recordings put into the voice's incoming/ (Prepare reads them)."""
    b = await request.json()
    inc = _vdir(b.get("voice")) / "incoming"
    inc.mkdir(parents=True, exist_ok=True)
    for f in b.get("files") or []: (inc / Path(f["name"]).name).write_bytes(base64.b64decode(f["audio_b64"]))
    return {"added": len(b.get("files") or []), "incoming": str(inc)}

@app.post("/api/rows")
async def rows(request: Request):
    """body: {voice, offset?, limit? (default 50), which? ("unsure" first by default; "all"; "dropped")}: {"rows", "total"}."""
    b = await request.json()
    rs = _rows(_vdir(b.get("voice")))
    which = b.get("which") or "unsure"
    rs = [r for r in rs if not r.get("keep")] if which == "dropped" else sorted(rs, key=lambda r: (not r.get("unsure"), r["id"])) if which == "unsure" else rs
    o, n = int(b.get("offset") or 0), int(b.get("limit") or 50)
    return {"rows": rs[o:o + n], "total": len(rs)}

@app.post("/api/edit")
async def edit(request: Request):
    """body: {voice, id, text?, keep?}: one clip's words corrected or its keep mark changed (a corrected clip is no longer marked unsure)."""
    b = await request.json()
    v = _vdir(b.get("voice"))
    rs = _rows(v)
    r = next((r for r in rs if r["id"] == b.get("id")), None)
    if not r: raise HTTPException(status_code=404, detail=f"""no clip {b.get("id")!r} in {v.name}""")
    if "text" in b: r.update(text=" ".join(str(b["text"]).split()), unsure=False)
    if "keep" in b: r["keep"] = bool(b["keep"])
    _write(v / "rows.json", rs)
    return r

@app.post("/api/clip")
async def clip(request: Request):
    """body: {voice, id}: one clip's sound, {"audio_b64", "format"}, to listen to while correcting."""
    b = await request.json()
    v = _vdir(b.get("voice"))
    r = next((r for r in _rows(v) if r["id"] == b.get("id")), None)
    if not r: raise HTTPException(status_code=404, detail=f"""no clip {b.get("id")!r} in {v.name}""")
    return {"audio_b64": base64.b64encode((v / "clips" / r["file"]).read_bytes()).decode(), "format": "wav", "text": r["text"]}

# --- State ---

@app.get("/health")
async def health(): return {"status": "ok", "working": _running()}

@app.get("/api/state")
async def state(): return {**_state(), "running": _running(), "voices": [summary(v) for v in sorted(DATA.iterdir()) if v.is_dir() and not v.name.startswith("_")] if DATA.exists() else [], "data": str(DATA), "voices_dir": str(VOICES_DIR)}

@app.get("/api/bases")
async def bases_list(): return {"bases": await asyncio.to_thread(bases)}

@app.post("/api/stop")
async def stop():
    if RUN["proc"] and RUN["proc"].returncode is None:
        os.killpg(RUN["proc"].pid, signal.SIGTERM)
        try: await asyncio.wait_for(RUN["proc"].wait(), 60)
        except asyncio.TimeoutError: os.killpg(RUN["proc"].pid, signal.SIGKILL)
        return {"stopped": "training"}
    if RUN["task"] and not RUN["task"].done(): return {"stopped": False, "note": "a prepare stops at the end of the recording it is on; it cannot be cut mid-recording"}
    return {"stopped": False, "status": _state().get("status")}
