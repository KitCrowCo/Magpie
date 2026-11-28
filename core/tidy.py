"""core/tidy.py - what this machine has piled up that it could let go of (package caches, old kernels, journals, unused container images, caches, trees kept after a failed update), measured, each with the one step that frees it.
survey() only reads (sizes, counts, a dry run); act(id) does the one step it was asked for, never more, and answers what it said. Nothing here runs on its own: a manager (the portal's Machines view) shows the survey and a person presses each step, with the machine's administrator (sudo) password where a step needs it (given to sudo on its standard input, never kept or logged - core/drivers.py).
Each item is data in TIDY: what it measures and the step it takes. A step that cannot be undone says so in "undo"; a cache is something its program makes again. Folders a program may still read (model caches) are reported, never offered for removal here: Settings > Models manages models."""
import os, re, json, shutil, asyncio
from pathlib import Path
from core import settings, hardware, drivers

HOME = Path.home()

def _gb(n: float) -> float: return round(n / 1e9, 2)

async def _out(argv: list, timeout: float = 60.0) -> str:
    """A read-only command's output ("" when the program is missing, fails or takes longer than timeout)."""
    if not shutil.which(argv[0]): return ""
    try:
        p = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env={**os.environ, "LC_ALL": "C"})
        out, _ = await asyncio.wait_for(p.communicate(), timeout)
        return out.decode(errors="replace") if p.returncode == 0 else ""
    except (asyncio.TimeoutError, OSError): return ""

async def _du(*paths) -> float:
    """Bytes under the paths that exist (du -sb, so a large tree is not walked in Python)."""
    have = [str(p) for p in paths if Path(p).exists()]
    return float(sum(int(l.split()[0]) for l in (await _out(["du", "-sb", *have], 300)).splitlines() if l.split() and l.split()[0].isdigit())) if have else 0.0

def _kept_trees() -> list: return sorted((settings.STATE / "src").glob("*.before-*")) if (settings.STATE / "src").exists() else []   # program trees kept aside when an update could not bring them forward in place (core/drivers.py)

async def _m_kept(): return {"bytes": await _du(*_kept_trees()), "what": ", ".join(p.name for p in _kept_trees()) or "none"}
async def _m_apt(): return {"bytes": await _du(*Path("/var/cache/apt/archives").glob("*.deb")) if Path("/var/cache/apt/archives").exists() else 0.0, "what": f"""{len(list(Path("/var/cache/apt/archives").glob("*.deb"))) if Path("/var/cache/apt/archives").exists() else 0} downloaded package files"""}

async def _m_autoremove():
    gone = re.findall(r"^Remv (\S+)", await _out(["apt-get", "-s", "autoremove"]), re.M)
    return {"bytes": None, "what": f"""{len(gone)} package(s) nothing needs any more: {", ".join(gone)}""" if gone else "none", "count": len(gone)}

async def _m_journal():
    m = re.search(r"take up ([\d.]+)([KMGT])", await _out(["journalctl", "--disk-usage"]))
    return {"bytes": float(m[1]) * {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}[m[2]] if m else 0.0, "what": "the system journal (logs of every service)"}

async def _m_docker():
    rows = [json.loads(l) for l in (await _out(["docker", "system", "df", "--format", "{{json .}}"])).splitlines() if l.strip().startswith("{")]
    def back(r) -> float:
        m = re.match(r"([\d.]+)\s*([kMGT]?B)", r.get("Reclaimable", "") or "")
        return float(m[1]) * {"B": 1, "kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}[m[2]] if m else 0.0
    return {"bytes": sum(back(r) for r in rows if r.get("Type") in ("Images", "Build Cache")), "what": "; ".join(f"""{r.get("Type")}: {r.get("Reclaimable")} reclaimable""" for r in rows) or "docker not here (or not allowed for this user)"}

async def _m_dir(*parts) -> dict:
    p = HOME.joinpath(*parts)
    return {"bytes": await _du(p), "what": str(p)}

# id: {label, about, measure, step (argv; {keep_mb} filled from the request), sudo, undo (what undoing takes, "" = a cache made again), report_only}
TIDY = {
    "kept_trees": {"label": "Program trees kept after a failed update", "about": "Copies of a program's source (llama.cpp.before-...) set aside when an update could not bring it forward in place; the new tree runs without them.", "measure": _m_kept, "step": "remove_kept", "undo": "fetched and built again by the next update if ever wanted", "sudo": False},
    "apt_cache": {"label": "Downloaded package files", "about": "Packages apt downloaded to install; installed programs do not need them.", "measure": _m_apt, "step": ["apt-get", "clean"], "undo": "", "sudo": True},
    "autoremove": {"label": "Packages nothing needs any more (old kernels among them)", "about": "What apt itself lists as no longer needed by anything installed. Read the list first.", "measure": _m_autoremove, "step": ["apt-get", "-y", "autoremove"], "undo": "installing the packages again", "sudo": True},
    "journal": {"label": "System journal", "about": "Logs of every service on the machine, kept by systemd. The step keeps the newest part (200 MB unless Keep (MB) says otherwise).", "measure": _m_journal, "step": ["journalctl", "--vacuum-size={keep_mb}M"], "undo": "the removed log lines are gone", "sudo": True},
    "docker": {"label": "Unused container images and build cache", "about": "Images no container uses (dangling) and docker's build cache. Images of containers that exist, running or stopped, are kept.", "measure": _m_docker, "step": "docker_prune", "undo": "pulled or built again when next needed", "sudo": False},
    "pip_cache": {"label": "pip's download cache", "about": "Python packages pip downloaded; installed environments do not need them.", "measure": lambda: _m_dir(".cache", "pip"), "step": "remove_dir:.cache/pip", "undo": "", "sudo": False},
    "trash": {"label": "The desktop's trash", "about": "Files someone deleted on this machine's desktop and can still restore from the trash.", "measure": lambda: _m_dir(".local", "share", "Trash"), "step": "remove_dir:.local/share/Trash", "undo": "the files are gone for good", "sudo": False},
    "hf_cache": {"label": "Hugging Face cache", "about": "Files Hugging Face tools downloaded. Programs may still read models from here: shown so you know, never removed from this list (Settings > Models moves or removes models).", "measure": lambda: _m_dir(".cache", "huggingface"), "report_only": True},
}

async def survey() -> dict:
    """Every item measured at once: {"items": [{id, label, about, gb, what, sudo, undo, report_only}], "container": whether this node runs inside a container (then the machine's own clean-up is outside it)}."""
    got = await asyncio.gather(*(t["measure"]() for t in TIDY.values()))
    return {"container": hardware.facts()["container"], "items": [{"id": k, "label": t["label"], "about": t["about"], "gb": _gb(m["bytes"]) if m.get("bytes") is not None else None, "what": m["what"], "count": m.get("count"), "sudo": t.get("sudo", False), "undo": t.get("undo", ""), "report_only": t.get("report_only", False), "step": " ".join(t["step"]) if isinstance(t.get("step"), list) else t.get("step", "")} for (k, t), m in zip(TIDY.items(), got)]}

async def act(item: str, password: str = "", keep_mb: int = 200) -> str:
    """The one step of one item; answers what it did (its program's last lines). ValueError when the item is report-only, unknown, or needs a password that was not given."""
    t = TIDY.get(item)
    if not t or t.get("report_only"): raise ValueError(f"no step for {item!r} (steps: {', '.join(k for k, v in TIDY.items() if not v.get('report_only'))})")
    step, before = t["step"], (await t["measure"]())
    if step == "remove_kept":
        for p in _kept_trees(): await asyncio.to_thread(shutil.rmtree, p)
        return f"""removed {before["what"]} ({_gb(before["bytes"])} GB)"""
    if isinstance(step, str) and step.startswith("remove_dir:"):
        p = HOME / step.split(":", 1)[1]
        for c in (list(p.iterdir()) if p.exists() else []): await asyncio.to_thread(shutil.rmtree, c) if c.is_dir() and not c.is_symlink() else c.unlink()   # the folder itself stays, emptied
        return f"""emptied {p} ({_gb(before["bytes"] or 0)} GB)"""
    argv = [["docker", "image", "prune", "-f"], ["docker", "builder", "prune", "-f"]] if step == "docker_prune" else [[a.format(keep_mb=int(keep_mb)) for a in step]]
    sudo = [] if not t.get("sudo") or os.geteuid() == 0 else ["sudo", "-S", "-p", ""] if password else ["sudo", "-n"]
    said = []
    for a in argv:
        try:
            async for line in drivers._run([*sudo, *a], env={"DEBIAN_FRONTEND": "noninteractive"}, stdin=password if sudo and password else None): said.append(line.get("line", ""))
        except RuntimeError as e:
            if "password is required" in str(e) or "incorrect password" in str(e).lower() or "sorry, try again" in str(e).lower(): raise ValueError(f"""{t["label"]}: needs the machine's administrator (sudo) password{" - the one given was not accepted" if password else ""}""")
            raise ValueError(f"""{t["label"]}: {e}""")
    after = await t["measure"]()
    return f"""{t["label"]}: done{f" - {_gb(before['bytes'] - after['bytes'])} GB freed" if before.get("bytes") is not None and after.get("bytes") is not None else ""}. {" | ".join(l for l in said[-4:] if l.strip())}"""
