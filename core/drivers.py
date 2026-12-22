"""core/drivers.py - one install does everything. A module does not name its dependencies; it lists drivers, each a way of running it, best first. This node finds the first driver its hardware allows and installs only what that driver needs, each in an environment of its own, so nothing one module needs can break another.
"Best" means: runs well here, with the fewest added dependencies. A program already on the machine is a driver that needs nothing. Open standards come first (Vulkan, CPU, Metal on a Mac); a driver for anything else is one more data block in a module.json, by whoever wants it.
A driver: {"name", "detect": {"bins", "files"} (present = usable as it is), "requires" (core/hardware.unmet: what no install can fix), "programs": [needed to build], "files": [headers and the like], "system": {manager: [packages that provide those]}, "options": {name: {"default", "hint", "choices"}} (no default = someone must decide before install), "install": [steps], "provides": {name: path}, "env", "credits": {"project", "url", "license"}}.
Steps: {"pip": [...], "index", "when"} into this module's venv; {"git", "ref", "to", "build": [argv...]}; {"release": "owner/repo", "asset": a pattern for the file's name, "ref" (a tag, or "latest": the newest release that has such a file), "to", "bin": a file that must be at its top after unpacking} (a project's published build, unpacked; the one before it kept as <to>.previous); {"run": argv, "cwd", "when"}; {"each": option, "run": argv}; {"copy": path, "to"}; {"line": text, "file"} (added once); {"fetch": url, "to", "when"}.
Placeholders: {src} {env} {python} {dir} {jobs} {cpu_level} {gfx} {node_port} {local_key} {opt:name} {loc:name} {bin:name} {link:name}. Changing the machine itself (system packages) needs the owner's yes: setup.allow_system in node.json, the --allow-system flag, running in a container or on Termux (where the machine is this node's), or an install asked by an admin key with "system": {"allow": true} - a portal admin manages the machines for their owner. Such an install may carry the machine's administrator (sudo) password, given to sudo on its standard input for that install and never kept or logged."""
import collections, functools, os, re, sys, json, time, shutil, asyncio, subprocess
from pathlib import Path
from core import settings, hardware, journal, services

def _rec(name: str) -> Path:
    d = settings.STATE / "drivers"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.json"

def state(name: str) -> dict:
    """What is installed for this module: {"driver", "options", "provides", "python", "t"}. The owner can say so outright, for something built by hand: "<module>": {"provides": {...}} in node.json."""
    given = settings.owner(f"{name}.provides")
    if given: return {"driver": "given", "options": {}, "provides": given, "python": settings.owner(f"{name}.python") or sys.executable}
    return json.loads(_rec(name).read_text()) if _rec(name).exists() else {}

def cpu_level() -> str:
    """The highest CPU level a build can target here."""
    f = hardware.facts()
    if f["arch"] not in ("x86_64", "AMD64"): return "native"
    return "x86-64-v4" if "avx512f" in f["cpu_features"] else "x86-64-v3" if "avx2" in f["cpu_features"] else "x86-64-v2"

def jobs_for_build() -> int: return max(1, min(hardware.facts()["threads"] or 1, int(hardware.facts()["ram_gb"] // 3)))   # a compile job can take 2-3 GB: more jobs than that runs a small node out of memory

def fill(value, module: str, drv: dict = None, opts: dict = None, item: str = None):
    """Placeholders in any string of a nested value, for this module's installed driver. {port} is left for the service to fill."""
    if isinstance(value, dict): return {k: fill(v, module, drv, opts, item) for k, v in value.items()}
    if isinstance(value, list): return [fill(v, module, drv, opts, item) for v in value]
    if not isinstance(value, str): return value
    st, env = state(module), settings.STATE / "envs" / module
    o = {**(st.get("options") or {}), **(opts or {})}
    prov = {**(st.get("provides") or {})}
    gfx = (hardware.facts().get("gfx") or [""])[0]
    plain = {"src": str(settings.STATE / "src"), "env": str(env), "python": st.get("python") or (str(env / "bin" / "python") if env.exists() else sys.executable), "dir": str(_mdir(module)), "jobs": str(jobs_for_build()), "cpu_level": cpu_level(), "gfx": gfx, "item": item or "", "node_port": str(settings.owner("bind.port", settings.PORT)), "local_key": _local_key()}
    def sub(m):
        kind, name = m.group(1), m.group(2)
        if kind is None: return plain.get(name, m.group(0))
        if kind == "opt": return str(o.get(name, m.group(0)))
        if kind == "loc": return str(settings.location(name))
        if kind == "link": return str(_link(name))
        if kind == "bin": return str(fill(prov.get(name, m.group(0)), module, drv, opts) if name in prov else m.group(0))
        return m.group(0)
    return re.sub(r"\{(?:(opt|loc|bin|link):)?(\w+)\}", sub, value)

def _local_key() -> str:
    from core import auth
    return auth.LOCAL_KEY

def _link(name: str) -> int:
    from modules.relay import module as relay
    return relay.LINKS[name]["local_port"]

def _mdir(module: str) -> Path:
    from core import modules
    return modules.ALL[module]["dir"] if module in modules.ALL else settings.HOME

# --- What fits this machine ---

@functools.lru_cache(maxsize=1)
def manager() -> str:
    """The system package manager here (looked for once: it is asked for with every driver of every module). pkg is Termux's."""
    if "com.termux" in os.environ.get("PREFIX", ""): return "pkg"
    return next((m for m in ("apt-get", "dnf", "pacman", "apk", "brew") if shutil.which(m)), "")

def system_allowed() -> bool: return bool(settings.owner("setup.allow_system")) or hardware.facts()["container"] or hardware.facts()["phone"]

def missing(d: dict) -> list: return [p for p in d.get("programs", []) if not shutil.which(p)] + [f for f in d.get("files", []) if not Path(f).exists()]

def detected(d: dict) -> bool:
    det = d.get("detect")
    return bool(det) and all(shutil.which(b) for b in det.get("bins", [])) and all(Path(f).exists() for f in det.get("files", []))

def judge(d: dict) -> dict:
    """One driver on this machine: usable, what blocks it, what could fix that. Hardware limits and missing programs are told apart, since only one of them an install can solve."""
    blocks = hardware.unmet(d.get("requires", {}))
    if d.get("detect") and not detected(d): blocks = [*blocks, {"block": "not present on this machine", "resolve": ""}]
    miss, pkgs = missing(d), (d.get("system") or {}).get(manager(), [])
    if miss and not pkgs: blocks = [*blocks, {"block": f"""needs {miss} and has no package list for {manager() or 'this system'}""", "resolve": f"install {miss} by hand"}]
    return {"driver": d["name"], "ok": not blocks and (not miss or system_allowed()), "blocks": blocks, "needs_system": {"missing": miss, "packages": pkgs, "manager": manager(), "allowed": system_allowed()} if miss else None, "decide": [k for k, v in d.get("options", {}).items() if "default" not in v], "options": d.get("options", {}), "credits": d.get("credits")}

def choose(spec: dict, wanted: str = "") -> dict:
    """The driver to use: the one asked for; else the first this machine allows as it stands; else the first it could allow, given the owner's yes for system packages."""
    ds = spec.get("drivers", [])
    if wanted: return next((d for d in ds if d["name"] == wanted), None)
    return next((d for d in ds if judge(d)["ok"]), None) or next((d for d in ds if not judge(d)["blocks"]), None)

def plan(name: str, spec: dict) -> dict:
    """What installing this module here would mean, without doing any of it: what a manager sees before deciding. better: drivers ahead of the pick that lack only system packages the owner has not allowed."""
    ds, pick = spec.get("drivers", []), choose(spec)
    ahead = ds[:ds.index(pick)] if pick else []
    return {"driver": pick["name"] if pick else None, "needs_install": bool(pick and "install" in pick), "decide": judge(pick)["decide"] if pick else [], "needs_system": judge(pick)["needs_system"] if pick else None, "options": pick.get("options", {}) if pick else {}, "better": [j for j in map(judge, ahead) if not j["blocks"]], "drivers": [judge(d) for d in ds], "recommended": not hardware.unmet(spec.get("recommend", {}))}

# --- Installing ---

def when(step: dict, opts: dict) -> bool:
    """A step's or capability's condition on the install options: {"opt", "has" (one of a comma list), "is", or "isnt"}."""
    w = step.get("when")
    if not w: return True
    v = str(opts.get(w["opt"], ""))
    return w["has"] in v.split(",") if "has" in w else v != str(w["isnt"]) if "isnt" in w else v == str(w.get("is"))

FAILURE = re.compile(r"(\berror:|\bError \d+\b|\bfatal( error)?:|undefined reference|No such file or directory|cannot find|CMake Error|ninja: build stopped|Killed signal|out of memory)", re.I)   # what a failing build step says about its cause

async def _update_tree(to: Path, ref: str):
    """Brings a kept source tree to the ref (master: the newest), so installing again builds current code. Changed tracked files are set aside as a git stash first (git stash list / pop in the tree brings them back)."""
    yield {"status": f"""bringing {to.name} to {ref or "the newest"} ({_commit(to)} now)"""}
    async for p in _run([*_git(to), "fetch", "--depth", "1", "origin", ref or "HEAD"], cwd=to): yield p
    if subprocess.run([*_git(to), "status", "--porcelain", "--untracked-files=no"], cwd=to, capture_output=True, text=True).stdout.strip():
        yield {"status": f"""{to.name} has changed files - kept aside as a git stash ("magpie update {time.strftime("%Y-%m-%d %H:%M")}"; git stash list in {to})"""}
        async for p in _run([*_git(to), "stash", "push", "-m", f"""magpie update {time.strftime("%Y-%m-%d %H:%M")}"""], cwd=to): yield p
    async for p in _run([*_git(to), "checkout", "--detach", "FETCH_HEAD"], cwd=to): yield p

def _git(to: Path) -> list: return ["git", "-c", f"safe.directory={to}", "-c", "core.fileMode=false"]   # a tree in Magpie's own state folder is trusted whoever owns its files (an earlier install as root or in a container), and file-mode changes from an owner or permission change are not counted as changes; the global git config of whoever runs Magpie is not needed

def _foreign(to: Path) -> str:
    """"uid N" when anything in the tree belongs to another user than this node's ("" when all is its own); stops at the first one found."""
    if os.name == "nt": return ""   # Windows files carry no owner uid; nothing to take back
    me = os.geteuid()
    for d, dirs, files in os.walk(to):
        for n in [d, *(os.path.join(d, x) for x in files)]:
            if (u := os.lstat(n).st_uid) != me: return f"uid {u}"
    return ""

def _commit(to: Path) -> str:
    """The source tree's commit and its date, as git tells it."""
    r = subprocess.run([*_git(to), "log", "-1", "--format=%h %cs"], cwd=to, capture_output=True, text=True)
    return r.stdout.strip() or f"unknown commit ({r.stderr.strip()[:80]})"

async def _run(argv: list, cwd=None, env: dict = None, stdin: str = None):
    """argv run with its output as progress lines; stdin (a password for sudo -S) is written once and closed, never shown."""
    proc = await asyncio.create_subprocess_exec(*map(str, argv), cwd=cwd, env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", **(env or {})}, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL)
    if stdin is not None:
        proc.stdin.write(stdin.encode() + b"\n")
        await proc.stdin.drain()
        proc.stdin.close()
    tail, said = collections.deque(maxlen=6), []    # said: the lines a compiler, linker or build tool marks as the failure (each in full, up to 30), so the cause is not lost behind a warning that merely contains the word "error"
    async for line in proc.stdout:
        s = line.decode(errors="replace").rstrip()
        if s.strip(): tail.append(s.strip())
        if len(said) < 30 and FAILURE.search(s): said.append(s.strip())
        if s.strip(): yield {"line": s}   # blank lines are not progress
    if await proc.wait(): raise RuntimeError(f"""exit {proc.returncode}: {" ".join(map(str, argv))} | {" | ".join([*said, *[x for x in tail if x not in said]])}""")

async def _system(d: dict, system: dict = None):
    """Brings in what the driver needs from the system, if anything is missing and the owner allows it (system_allowed, or this install's "allow" from an admin). As root through core/root.py: already root, the root helper, or sudo with the "password" given (used for this install only); without either, sudo must not need one (-n), and saying so is the error."""
    miss, system = missing(d), system or {}
    if not miss: return
    m, pkgs = manager(), (d.get("system") or {}).get(manager(), [])
    if not (system_allowed() or system.get("allow")): raise RuntimeError(f"""needs {miss}: {m} would install {" ".join(pkgs)}. Allow it for this install (the portal's install form: Let it install system packages, with the machine's administrator password if it asks for one), allow it always (setup.allow_system in node.json), or run {m} install {" ".join(pkgs)} on the machine yourself""")
    from core import root   # here, not at the top: root.py uses this module's _run
    pw, install = str(system.get("password") or ""), [m, *({"pacman": ["-S", "--noconfirm"], "apk": ["add"]}.get(m, ["install", "-y"] if m != "brew" else ["install"])), *pkgs]
    steps = ([[m, "update", "-q"]] if m == "apt-get" else []) + [install]
    try:
        for argv in steps:
            async for p in (_run(argv, env={"DEBIAN_FRONTEND": "noninteractive"}) if m in ("pkg", "brew") else root.run(argv, pw, {"DEBIAN_FRONTEND": "noninteractive"} if m == "apt-get" else None)): yield p   # Termux's pkg and Homebrew are the user's own: no administrator
    except root.NeedsRoot as e: raise RuntimeError(f"""installing {" ".join(pkgs)}: {e} (the install form's password is used for this install only, never kept)""")
    if still := missing(d): raise RuntimeError(f"still missing after installing {pkgs}: {still}")

async def _step(step: dict, name: str, d: dict, opts: dict, pw: str = ""):
    f = lambda v, item=None: fill(v, name, d, opts, item)
    env_dir = settings.STATE / "envs" / name
    if "pip" in step:
        if not env_dir.exists():
            yield {"status": f"making environment {env_dir.name}"}
            async for p in _run([sys.executable, "-m", "venv", env_dir]): yield p
        yield {"status": f"""pip: {" ".join(f(step["pip"]))}"""}
        async for p in _run([env_dir / "bin" / "pip", "install", "--no-cache-dir", *(["--index-url", f(step["index"])] if step.get("index") else []), *f(step["pip"])]): yield p
    if "git" in step:
        to = settings.STATE / "src" / step["to"]
        to.parent.mkdir(parents=True, exist_ok=True)
        if to.exists() and (other := _foreign(to)):   # files left by an install as another user (root, a container): git calls it dubious ownership and the build cannot write its own folders
            yield {"status": f"""{to.name} holds files owned by {other} (an earlier install as another user): taking them back for {os.geteuid()}:{os.getegid()}"""}
            from core import root   # here: root.py uses this module's _run
            try:
                async for p in root.run(["chown", "-R", f"{os.geteuid()}:{os.getegid()}", str(to)], pw): yield p
            except root.NeedsRoot as e: raise RuntimeError(f"""{to} has files owned by {other}: {e} (the install form's password is used for this install only)""")
        ref, src = f(step["ref"]) if step.get("ref") else "", f(step["git"])   # both filled from the install options ({opt:repo}): a placeholder never reaches git
        if to.exists():
            try:
                async for p in _update_tree(to, ref): yield p
            except RuntimeError as e:   # a tree git cannot bring forward (changes it will not set aside, a broken shallow history): kept under another name, never removed, and fetched again whole
                old = to.with_name(f"""{to.name}.before-{time.strftime("%Y%m%d-%H%M%S")}""")
                to.rename(old)
                yield {"status": f"""{to.name} could not be brought forward in place ({e}) - the old tree is kept as {old} (remove it yourself once the new build runs) and {to.name} is fetched again"""}
        if not to.exists():
            yield {"status": f"fetching {src}"}
            async for p in _run(["git", "clone", "--depth", "1", *(["--branch", ref] if ref and ref != "master" else []), src, to]): yield p
        yield {"status": f"""{to.name} at {_commit(to)}"""}
        for b in step.get("build", []):
            yield {"status": " ".join(map(str, f(b)))}
            async for p in _run(f(b), cwd=to, env={"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": str(to)}): yield p   # git run by the build itself (version stamps, fetched parts) trusts the tree as Magpie's own git calls do
    if "release" in step:
        from core import files
        to, (tag, url, fname) = settings.STATE / "src" / step["to"], await _release_asset(f(step["release"]), f(step["asset"]), f(step.get("ref") or "latest"))
        yield {"status": f"""{f(step["release"])} {tag}: {fname}"""}
        arc = settings.STATE / "src" / "_downloads" / fname
        async for p in files.pull_file(url, arc): yield p
        yield {"status": f"unpacking {fname}"}
        await asyncio.to_thread(_unpack, arc, to, tag)
        arc.unlink()
        if step.get("bin") and not (to / f(step["bin"])).exists(): raise RuntimeError(f"""{fname} unpacked, but {f(step["bin"])} is not at its top: found {[str(x.relative_to(to)) for x in to.rglob(Path(f(step["bin"])).name)] or "none"} - the driver's "bin" and "provides" need that path""")
    if "each" in step:
        for item in str(opts.get(step["each"], "")).replace(",", " ").split():
            async for p in _run(f(step["run"], item), cwd=f(step.get("cwd"))): yield p
    elif "run" in step:
        yield {"status": " ".join(map(str, f(step["run"])))}
        async for p in _run(f(step["run"]), cwd=f(step.get("cwd") or "{dir}")): yield p
    if "copy" in step:
        dst = Path(f(step["to"]))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f(step["copy"]), dst)
    if "line" in step:
        p = Path(f(step["file"]))
        if step["line"] not in p.read_text(): p.write_text(p.read_text().rstrip("\n") + "\n" + step["line"] + "\n")
    if "fetch" in step:
        from core import files
        yield {"status": f"""fetching {f(step["fetch"])}"""}
        async for p in files.pull_file(f(step["fetch"]), Path(f(step["to"]))): yield p

async def _release_asset(repo: str, pattern: str, ref: str) -> tuple:
    """(tag, download url, file name) of the release file whose name matches pattern: of the release tagged ref, or for "latest" the newest release (pre-releases included: some projects publish every build as one) that has such a file. Asks GitHub's public API, without an account."""
    import httpx
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0), follow_redirects=True) as c:
        r = await c.get(f"https://api.github.com/repos/{repo}/releases" + ("?per_page=30" if ref == "latest" else f"/tags/{ref}"), headers={"Accept": "application/vnd.github+json"})
    if r.status_code != 200: raise RuntimeError(f"""GitHub answered {r.status_code} for the releases of {repo}: {r.text[:200]}""")
    for rel in (r.json() if ref == "latest" else [r.json()]):
        if a := next((a for a in rel.get("assets", []) if re.search(pattern, a["name"])), None): return rel["tag_name"], a["browser_download_url"], a["name"]
    raise RuntimeError(f"""no release file of {repo} matching {pattern!r} ({"the latest 30 releases" if ref == "latest" else ref})""")

def _unpack(arc: Path, to: Path, tag: str):
    """arc (zip or tar) unpacked into to; a single top folder in it is taken as to itself. The tree it replaces is kept as <to>.previous (the one before that goes). to/.release names the tag."""
    import zipfile, tarfile
    new, prev = to.with_name(to.name + ".new"), to.with_name(to.name + ".previous")
    shutil.rmtree(new, ignore_errors=True)
    if zipfile.is_zipfile(arc):
        with zipfile.ZipFile(arc) as z: z.extractall(new)
    else:
        with tarfile.open(arc) as t: t.extractall(new, filter="data")
    if len(top := list(new.iterdir())) == 1 and top[0].is_dir(): _lift(top[0], new)
    (new / ".release").write_text(tag)
    if to.exists():
        shutil.rmtree(prev, ignore_errors=True)
        to.rename(prev)
    new.rename(to)

def _lift(inner: Path, outer: Path) -> Path:
    """outer's only folder inner made outer itself."""
    tmp = outer.with_name(outer.name + "-lift")
    inner.rename(tmp)
    outer.rmdir()
    tmp.rename(outer)
    return outer

async def install(name: str, spec: dict, wanted: str = "", options: dict = None, system: dict = None):
    """Installs a driver for this module and records it. Yields progress lines, ending with status success or error. Nothing is recorded until every step worked, so a failed install leaves the module as it was."""
    d = choose(spec, wanted)
    try:
        if not d: raise RuntimeError(f"""no driver for {name} fits this machine: {[(j["driver"], [b["block"] for b in j["blocks"]]) for j in map(judge, spec.get("drivers", []))]}""")
        j = judge(d)
        if j["blocks"]: raise RuntimeError(f"""driver {d["name"]}: {"; ".join(b["block"] for b in j["blocks"])}""")
        opts = {**{k: v["default"] for k, v in d.get("options", {}).items() if "default" in v}, **(options or {})}
        if und := [k for k in d.get("options", {}) if k not in opts]: raise RuntimeError(f"needs a decision before install: {und}")
        opts = {k: fill(v, name, d, {}) if isinstance(v, str) else v for k, v in opts.items()}
        yield {"status": f"""driver {d["name"]} for {name}""", "options": opts}
        async for p in _system(d, system): yield p
        for step in d.get("install", []):
            if when(step, opts):
                async for p in _step(step, name, d, opts, str((system or {}).get("password") or "")): yield p
        env_dir = settings.STATE / "envs" / name
        rec = {"driver": d["name"], "options": opts, "provides": fill(d.get("provides", {}), name, d, opts), "env": d.get("env", {}), "python": str(env_dir / "bin" / "python") if env_dir.exists() else sys.executable, "t": round(time.time()), "credits": d.get("credits"), "sources": {s["to"]: _commit(settings.STATE / "src" / s["to"]) if "git" in s else (settings.STATE / "src" / s["to"] / ".release").read_text() for s in d.get("install", []) if ("git" in s or "release" in s) and when(s, opts)}}
        _rec(name).write_text(json.dumps(rec, indent=1))
        hardware.facts(refresh=True)
        journal.event("module.install", module=name, driver=d["name"], ok=True, options=opts)
        if old := [s.name for s in services.running() if s.owner == name]: yield {"status": f"""still running the program as it was before: {", ".join(old)} - it starts the new build when it next starts (stop it under Programs running to have that now)"""}
        yield {"status": "success", "driver": d["name"], "done": True}
    except Exception as e:
        journal.event("module.install", module=name, ok=False, error=str(e))
        yield {"status": f"error: {e}", "done": True}

def adopt(name: str, spec: dict) -> bool:
    """A driver with nothing to install (a program already here, or nothing needed) is simply recorded."""
    d = choose(spec)
    if not d or d.get("install"): return False
    _rec(name).write_text(json.dumps({"driver": d["name"], "options": {}, "provides": d.get("provides", {}), "env": d.get("env", {}), "python": sys.executable, "t": round(time.time()), "credits": d.get("credits")}, indent=1))
    journal.event("module.install", module=name, driver=d["name"], ok=True, adopted=True)
    return True

def remove(name: str):
    """Takes away what an install added for this module alone: its record and environment. Source trees stay, as another driver may reuse them; models never go with it."""
    _rec(name).unlink(missing_ok=True)
    shutil.rmtree(settings.STATE / "envs" / name, ignore_errors=True)
